from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag_assistant import (
    REFUSAL_TEXT,
    build_evidence_answer,
    parse_policy_selection,
    run_pipeline,
    run_pipeline_evidence,
)
from app.retrieval import load_policy_corpus


class FakeLLM:
    def __init__(self, text):
        self.max_new_tokens = 32
        self._text = text
        self.calls = []

    def generate_text(self, prompt, max_new_tokens=None):
        self.calls.append({"prompt": prompt, "max_new_tokens": max_new_tokens})
        return SimpleNamespace(text=self._text, prompt_tokens=10, generated_tokens=5, elapsed_seconds=0.01)


def make_row(doc_id, similarity=0.7, rerank_rank=1):
    return {
        "doc_id": doc_id,
        "document": f"{doc_id}: policy text for {doc_id}",
        "metadata": {"category": doc_id.split("-")[1]},
        "similarity": similarity,
        "distance": 1.0 - similarity,
        "dense_rank": rerank_rank,
        "rerank_rank": rerank_rank,
        "hybrid_rank": rerank_rank,
    }


def check_parse_policy_selection():
    allowed = {"ZPOL-RF-03", "ZPOL-RF-02"}
    assert parse_policy_selection('{"policy_id":"ZPOL-RF-03"}', allowed) == ("ZPOL-RF-03", "selected")
    assert parse_policy_selection('{"policy_id":"NONE"}', allowed) == (None, "abstained")
    assert parse_policy_selection('{"policy_id":"none"}', allowed) == (None, "abstained")
    assert parse_policy_selection('```json\n{"policy_id":"ZPOL-RF-02"}\n```', allowed) == ("ZPOL-RF-02", "selected")
    # invalid/malformed/out-of-context
    for bad in [
        "ZPOL-RF-03",
        '{"policy_id":"ZPOL-RF-99"}',
        '{"policy_id":"ZPOL-RF-03","extra":1}',
        '{"id":"ZPOL-RF-03"}',
        'not json',
        '',
        '{"policy_id": 3}',
        '["ZPOL-RF-03"]',
    ]:
        sel, status = parse_policy_selection(bad, allowed)
        assert sel is None and status == "invalid", bad


def check_evidence_answer_preserves_policy_text():
    docs = {d.doc_id: d.text for d in load_policy_corpus()}
    for doc_id in ["ZPOL-RF-03", "ZPOL-DL-01", "ZPOL-PY-02"]:
        ans = build_evidence_answer(doc_id, docs[doc_id])
        assert ans == f"According to {doc_id}: {docs[doc_id]}"
        # key facts preserved
        for token in {
            "ZPOL-RF-03": ["50 percent", "after preparation has started"],
            "ZPOL-DL-01": ["30 minutes", "INR 75"],
            "ZPOL-PY-02": ["INR 3,000"],
        }[doc_id]:
            assert token in ans


def check_evidence_pipeline_valid_abstain_invalid():
    dense = [make_row("ZPOL-RF-03", 0.7, 1)]
    reranked = [make_row("ZPOL-RF-03", 0.7, 1), make_row("ZPOL-RF-02", 0.6, 2), make_row("ZPOL-RP-07", 0.5, 3)]
    doc_text = {"ZPOL-RF-03": "An order cancelled after preparation has started receives a refund of at most 50 percent of the food value."}

    # valid selection -> deterministic policy-text answer
    llm = FakeLLM('{"policy_id":"ZPOL-RF-03"}')
    r = run_pipeline_evidence("q", dense, [], 0.25, llm, reranked_rows=reranked, doc_text_by_id=doc_text)
    assert r["refused"] is False
    assert r["selected_policy_id"] == "ZPOL-RF-03"
    assert r["selection_status"] == "selected"
    assert r["answer"] == "According to ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value."
    assert "50 percent" in r["answer"]

    # explicit abstention
    llm = FakeLLM('{"policy_id":"NONE"}')
    r = run_pipeline_evidence("q", dense, [], 0.25, llm, reranked_rows=reranked, doc_text_by_id=doc_text)
    assert r["refused"] is True and r["answer"] == REFUSAL_TEXT
    assert r["selection_status"] == "abstained"
    assert r["refused_reason"] == "model_abstention"

    # invalid / malformed
    for bad in ['{"policy_id":"ZPOL-XX-99"}', 'not json', '{"policy_id":"ZPOL-RF-03","x":1}']:
        llm = FakeLLM(bad)
        r = run_pipeline_evidence("q", dense, [], 0.25, llm, reranked_rows=reranked, doc_text_by_id=doc_text)
        assert r["refused"] is True and r["answer"] == REFUSAL_TEXT
        assert r["selection_status"] == "invalid"
        assert r["refused_reason"] == "invalid_selection"


def check_baseline_pipeline_preserved():
    # baseline still returns free-form answer and is unchanged in shape
    dense = [make_row("ZPOL-RF-02", 0.7, 1)]
    reranked = [make_row("ZPOL-RF-02", 0.7, 1)]
    llm = FakeLLM("Within 5 to 7 working days.")
    r = run_pipeline("q", dense, [], 0.25, llm, reranked_rows=reranked)
    assert r["mode"] == "baseline"
    assert r["answer"] == "Within 5 to 7 working days."
    assert r["refused"] is False
    assert r["generation_called"] is True


def check_threshold_refusal_no_generation_evidence():
    dense = [make_row("ZPOL-RF-02", 0.1, 1)]
    class Boom:
        max_new_tokens = 32
        def generate_text(self, *a, **k):
            raise AssertionError("must not be called")
    r = run_pipeline_evidence("q", dense, [], 0.25, Boom(), reranked_rows=[make_row("ZPOL-RF-02",0.1,1)])
    assert r["answer"] == REFUSAL_TEXT
    assert r["generation_called"] is False
    assert r["refused_reason"] == "threshold"


def main():
    check_parse_policy_selection()
    check_evidence_answer_preserves_policy_text()
    check_evidence_pipeline_valid_abstain_invalid()
    check_baseline_pipeline_preserved()
    check_threshold_refusal_no_generation_evidence()
    print("rag grounding refinement checks passed")


if __name__ == "__main__":
    main()
