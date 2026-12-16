from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag_assistant import (
    REFUSAL_TEXT,
    is_explicit_abstention,
    normalize_generated_answer,
    render_prompt,
    run_pipeline,
    threshold_decision,
)
from app.retrieval import load_policy_corpus
from scripts.partD_rag_eval import (
    OOS_PATH,
    RESULTS_PATH,
    TASK4_HEADING,
    THRESHOLD_GRID,
    THRESHOLD_PATH,
    build_sweep,
    choose_threshold,
    upsert_task4,
)

REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
TASK1_HEADING = "## Task 1 - Prompt-engineered ticket triage"
TASK2_HEADING = "## Task 2 - Retrieval index"
TASK3_HEADING = "## Task 3 - Retrieval strategies and measurement"


class FakeLLM:
    def __init__(self, text="Within 5 to 7 working days.", raise_on_call=False):
        self.max_new_tokens = 128
        self._text = text
        self.raise_on_call = raise_on_call
        self.calls = []

    def generate_text(self, prompt, max_new_tokens=None):
        if self.raise_on_call:
            raise AssertionError("generator must not be called below threshold")
        self.calls.append({"prompt": prompt, "max_new_tokens": max_new_tokens})
        return SimpleNamespace(text=self._text, prompt_tokens=10, generated_tokens=5, elapsed_seconds=0.01)


def make_row(doc_id, similarity=None, rerank_rank=None, hybrid_rank=1, category="RF"):
    row = {
        "doc_id": doc_id,
        "document": f"{doc_id}: policy text for {doc_id}",
        "metadata": {"category": category},
        "hybrid_rank": hybrid_rank,
    }
    if similarity is not None:
        row["similarity"] = similarity
        row["distance"] = 1.0 - similarity
        row["dense_rank"] = hybrid_rank
    if rerank_rank is not None:
        row["rerank_rank"] = rerank_rank
        row["cross_encoder_score"] = 1.0 / rerank_rank
    return row


def check_oos_dataset():
    items = json.loads(OOS_PATH.read_text(encoding="utf-8"))
    assert len(items) == 8
    questions = [q["question"] for q in items]
    assert len(set(questions)) == 8
    assert sum(1 for q in items if q["domain_type"] == "near_domain") == 4
    assert sum(1 for q in items if q["domain_type"] == "far_domain") == 4
    for q in items:
        assert q["question"].strip()
        assert q["reason"].strip()
        assert q["domain_type"] in {"near_domain", "far_domain"}

    corpus_text = " ".join(d.text.lower() for d in load_policy_corpus())
    for term in ["london", "capital of france", "world cup", "sourdough", "boiling point"]:
        assert term not in corpus_text, f"corpus unexpectedly mentions {term!r}"
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text(encoding="utf-8"))
    golden_questions = {g["question"] for g in golden}
    assert not (set(questions) & golden_questions)


def check_dense_cosine_semantics():
    # similarity = 1 - distance for cosine Chroma rows, and the guard uses it.
    sim = 0.62
    row = make_row("ZPOL-RF-02", similarity=sim, rerank_rank=1)
    assert abs(row["similarity"] - (1.0 - row["distance"])) < 1e-12
    assert threshold_decision(row["similarity"], 0.60) == "pass"
    assert threshold_decision(row["similarity"], 0.63) == "refuse"


def check_threshold_boundaries():
    assert threshold_decision(0.30, 0.30) == "pass"      # equality passes
    assert threshold_decision(0.299999, 0.30) == "refuse"  # strictly below refuses
    assert threshold_decision(0.300001, 0.30) == "pass"
    assert threshold_decision(None, 0.30) == "refuse"


def check_lower_threshold_tiebreak():
    sweep = [
        {"threshold": 0.30, "combined_correct_rate": 0.8333333333333334, "golden_accepted": 16, "oos_refused": 4},
        {"threshold": 0.40, "combined_correct_rate": 0.8333333333333334, "golden_accepted": 12, "oos_refused": 8},
    ]
    chosen = choose_threshold(sweep)
    assert chosen["threshold"] == 0.30

    real = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    assert real["threshold"] in THRESHOLD_GRID
    best = choose_threshold(real["sweep"])
    assert abs(best["threshold"] - real["threshold"]) < 1e-12


def check_manual_sweep_metrics():
    golden_sims = [0.50, 0.40]
    oos_sims = [0.20, 0.45]
    sweep = build_sweep(golden_sims, oos_sims)
    by_t = {round(r["threshold"], 2): r for r in sweep}
    assert by_t[0.30]["golden_accepted"] == 2
    assert by_t[0.30]["oos_refused"] == 1
    assert abs(by_t[0.30]["combined_correct_rate"] - 0.75) < 1e-12
    assert abs(by_t[0.45]["golden_accepted_share"] - 0.5) < 1e-12
    assert by_t[0.45]["oos_refused"] == 1  # 0.45 equality is not below threshold
    assert by_t[0.25]["golden_accepted"] == 2 and by_t[0.25]["oos_refused"] == 1


def check_exact_refusal_text():
    assert REFUSAL_TEXT == "I don't have information about that. Please contact support."
    dense_below = [make_row("ZPOL-RF-02", similarity=0.10, rerank_rank=1)]
    llm = FakeLLM(raise_on_call=True)
    result = run_pipeline("q", dense_below, [], 0.25, llm)
    assert result["answer"] == REFUSAL_TEXT
    assert result["refused"] is True
    assert result["refused_reason"] == "threshold"
    assert result["generation_called"] is False
    assert result["sources"] == []
    assert llm.calls == []


def check_no_generator_below_threshold():
    dense_below = [make_row("ZPOL-RF-02", similarity=0.2499, rerank_rank=1)]
    llm = FakeLLM(raise_on_call=True)
    result = run_pipeline("q", dense_below, [], 0.25, llm)
    assert llm.calls == []
    assert result["similarity"] == 0.2499
    assert result["threshold_decision"] == "refuse"


def check_context_and_source_ids():
    dense = [make_row("ZPOL-RF-02", similarity=0.70, rerank_rank=1)]
    reranked = [
        make_row("ZPOL-RF-02", similarity=0.70, rerank_rank=1, hybrid_rank=1),
        make_row("ZPOL-PY-01", similarity=0.40, rerank_rank=2, hybrid_rank=2),
        make_row("ZPOL-RF-03", similarity=0.30, rerank_rank=3, hybrid_rank=3),
        make_row("ZPOL-GC-04", similarity=0.20, rerank_rank=4, hybrid_rank=4),
    ]
    llm = FakeLLM(text="Within 5 to 7 working days.")
    result = run_pipeline("How long until money comes back?", dense, [], 0.25, llm, reranked_rows=reranked)
    assert len(result["sources"]) == 3
    assert [s["doc_id"] for s in result["sources"]] == ["ZPOL-RF-02", "ZPOL-PY-01", "ZPOL-RF-03"]
    assert all(s["doc_id"] != "ZPOL-GC-04" for s in result["sources"])
    for s in result["sources"]:
        assert s["indexed_text"] == f"{s['doc_id']}: policy text for {s['doc_id']}"
    prompt = result["context"]
    assert "Answer only using the context below. If the answer is not in the context, say you do not know" in prompt
    assert "How long until money comes back?" in prompt
    for s in result["sources"]:
        assert s["indexed_text"] in prompt
    assert "ZPOL-GC-04" not in prompt
    assert llm.calls and llm.calls[0]["max_new_tokens"] == 128


def check_abstention_normalization():
    assert is_explicit_abstention("I do not know.")
    assert is_explicit_abstention("The context does not contain any information about that.")
    assert is_explicit_abstention("I cannot provide an answer based on the context.")
    assert is_explicit_abstention("")
    assert not is_explicit_abstention("Within 5 to 7 working days.")

    answer, abstained = normalize_generated_answer("I don't have access to information about that.")
    assert abstained is True and answer == REFUSAL_TEXT

    dense = [make_row("ZPOL-RF-02", similarity=0.70, rerank_rank=1)]
    rr = [make_row("ZPOL-RF-02", similarity=0.70, rerank_rank=1)]
    llm = FakeLLM(text="The provided context does not contain any information, so I cannot provide an answer.")
    result = run_pipeline("q", dense, [], 0.25, llm, reranked_rows=rr)
    assert result["generation_called"] is True
    assert result["refused"] is True
    assert result["refused_reason"] == "model_abstention"
    assert result["answer"] == REFUSAL_TEXT


def check_prompt_renderer():
    sources = [
        {"doc_id": "ZPOL-RF-02", "indexed_text": "ZPOL-RF-02: full refund within 5 to 7 days."},
        {"doc_id": "ZPOL-PY-01", "indexed_text": "ZPOL-PY-01: reversed within 3 working days."},
    ]
    prompt = render_prompt("When is my refund?", sources)
    assert "Answer only using the context below." in prompt
    assert "ZPOL-RF-02: full refund within 5 to 7 days." in prompt
    assert "ZPOL-PY-01: reversed within 3 working days." in prompt
    assert "When is my refund?" in prompt


def check_evaluation_persistence():
    records = [json.loads(line) for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 24
    ids = [r["question_id"] for r in records]
    assert len(set(ids)) == 24
    assert sum(1 for r in records if r["kind"] == "golden") == 16
    assert sum(1 for r in records if r["kind"] == "oos") == 8
    threshold = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"]
    for r in records:
        assert abs(float(r["threshold"]) - threshold) < 1e-12
        assert r["complete"] is True
        assert r["config"]["prompt_sha256"]
        assert r["generation_status"] in {"generated", "abstained", "threshold_refused"}
        if r["threshold_decision"] == "refuse":
            assert r["generation_called"] is False
            assert r["answer"] == REFUSAL_TEXT
            assert r["sources"] == []
        if r["kind"] == "golden":
            assert r["expected_doc_id"]
        if r["kind"] == "oos":
            assert r["domain_type"] in {"near_domain", "far_domain"}


def check_report_preservation_and_idempotency():
    text = REPORT_PATH.read_text(encoding="utf-8")
    headings = [TASK1_HEADING, TASK2_HEADING, TASK3_HEADING, TASK4_HEADING]
    for heading in headings:
        assert text.count(heading) == 1
    positions = [text.index(h) for h in headings]
    assert positions == sorted(positions)

    rest = text[text.index(TASK4_HEADING) + len(TASK4_HEADING):]
    next_idx = None
    for marker in ["\n## Task 5", "\n## Task 6", "\n## Task 7"]:
        idx = rest.find(marker)
        if idx != -1 and (next_idx is None or idx < next_idx):
            next_idx = idx
    section = (rest[:next_idx] if next_idx is not None else rest).rstrip() + "\n"
    section = TASK4_HEADING + section
    before = REPORT_PATH.read_text(encoding="utf-8")
    upsert_task4(REPORT_PATH, section)
    after = REPORT_PATH.read_text(encoding="utf-8")
    assert after == before, "Task 4 upsert must be idempotent"
    for heading in headings:
        assert after.count(heading) == 1


def main():
    check_oos_dataset()
    check_dense_cosine_semantics()
    check_threshold_boundaries()
    check_lower_threshold_tiebreak()
    check_manual_sweep_metrics()
    check_exact_refusal_text()
    check_no_generator_below_threshold()
    check_context_and_source_ids()
    check_abstention_normalization()
    check_prompt_renderer()
    check_evaluation_persistence()
    check_report_preservation_and_idempotency()
    print("rag assistant checks passed")


if __name__ == "__main__":
    main()
