from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag_assistant import (
    CONTEXT_TOP_K,
    DEFAULT_MAX_NEW_TOKENS,
    PROMPT_PATH,
    REFUSAL_TEXT,
    THRESHOLD_PATH,
    load_prompt_template,
    run_pipeline,
    threshold_decision,
)
from app.retrieval import (
    CHROMA_PATH,
    COLLECTION_NAME,
    RETRIEVE_TOP_K,
    dense_search,
    load_policy_corpus,
    open_collection,
)

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"
RETRIEVAL_RESULTS_PATH = ROOT / "experiments" / "partD_retrieval_results.json"
RESULTS_PATH = ROOT / "experiments" / "partD_rag_results.jsonl"
REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
TASK4_HEADING = "## Task 4 - Grounded answers and similarity-threshold guardrail"
THRESHOLD_GRID = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
LLM_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_sweep(golden_sims: list[float], oos_sims: list[float]) -> list[dict[str, Any]]:
    rows = []
    n_golden = len(golden_sims)
    n_oos = len(oos_sims)
    total = n_golden + n_oos
    for t in THRESHOLD_GRID:
        golden_accepted = sum(1 for s in golden_sims if s >= t)
        oos_refused = sum(1 for s in oos_sims if s < t)
        combined = (golden_accepted + oos_refused) / total
        rows.append({
            "threshold": t,
            "golden_accepted": golden_accepted,
            "golden_accepted_share": golden_accepted / n_golden,
            "oos_refused": oos_refused,
            "oos_refused_share": oos_refused / n_oos,
            "combined_correct_rate": combined,
        })
    return rows


def choose_threshold(sweep: list[dict[str, Any]]) -> dict[str, Any]:
    # Highest combined rate; exact ties resolved by the lower threshold.
    best = max(sweep, key=lambda r: (r["combined_correct_rate"], -r["threshold"]))
    return best


def golden_top_similarities(retrieval_results: dict[str, Any]) -> list[float]:
    sims = []
    for q in retrieval_results["questions"]:
        rows = q["retrievers"]["dense"]["rows"]
        if not rows:
            raise ValueError("missing dense rows in retrieval results")
        sims.append(max(float(r["similarity"]) for r in rows))
    return sims


def reconstruct_golden(q: dict[str, Any], doc_map) -> tuple[list, list, list]:
    dense_rows = []
    for r in q["retrievers"]["dense"]["rows"]:
        d = doc_map[r["doc_id"]]
        dense_rows.append({
            "doc_id": d.doc_id,
            "document": d.indexed_text,
            "metadata": {"category": d.category},
            "distance": 1.0 - float(r["similarity"]),
            "similarity": float(r["similarity"]),
            "dense_rank": r["dense_rank"],
        })
    bm25_rows = []
    for r in q["retrievers"]["bm25"]["rows"]:
        d = doc_map[r["doc_id"]]
        bm25_rows.append({
            "doc_id": d.doc_id,
            "document": d.indexed_text,
            "metadata": {"category": d.category},
            "bm25_score": float(r["bm25_score"]),
            "bm25_rank": r["bm25_rank"],
        })
    reranked_rows = []
    for r in q["retrievers"]["cross_encoder"]["rows"]:
        d = doc_map[r["doc_id"]]
        reranked_rows.append({
            "doc_id": d.doc_id,
            "document": d.indexed_text,
            "metadata": {"category": d.category},
            "cross_encoder_score": r.get("cross_encoder_score"),
            "rerank_rank": r.get("rerank_rank"),
            "hybrid_rank": r.get("hybrid_rank"),
        })
    reranked_rows.sort(key=lambda r: r["rerank_rank"])
    return dense_rows, bm25_rows, reranked_rows


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        out[rec["question_id"]] = rec
    return out


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def detect_grounding_failures(golden_records: list[dict[str, Any]], docs=None) -> list[dict[str, Any]]:
    """Deterministic grounding checks over accepted golden answers (no model inference).

    Flags accepted answers whose expected policy was not retrieved into the top-3
    context, and detects the specific ZPOL-RF-03 contradiction where the answer
    promises a full refund even though that policy caps the refund at 50 percent.
    """
    if docs is None:
        docs = load_policy_corpus()
    doc_map = {d.doc_id: d for d in docs}
    failures = []
    for r in golden_records:
        if r.get("threshold_decision") != "pass":
            continue
        expected = r.get("expected_doc_id")
        source_ids = [s["doc_id"] for s in r.get("sources", [])]
        reasons = []
        if expected and expected not in source_ids:
            reasons.append("expected policy absent from the top-3 sources")
        policy = doc_map.get(expected)
        answer = (r.get("answer") or "").lower()
        if policy is not None:
            policy_text = policy.text.lower()
            if "at most 50 percent" in policy_text and "full refund" in answer:
                reasons.append("answer claims a full refund although the expected policy caps the refund at 50 percent of the food value")
            if expected == "ZPOL-DL-01" and "inr 75" in policy_text:
                denied = ("not receive any delay credit" in answer) or ("will not qualify" in answer) or ("no delay credit" in answer)
                if denied:
                    reasons.append("answer denies the INR 75 delay credit although the expected policy grants it when delivery exceeds 30 minutes")
        if reasons:
            failures.append({"question_id": r.get("question_id"), "record": r, "reasons": reasons})
    return failures


def render_task4(summary: dict[str, Any]) -> str:
    sweep = summary["sweep"]
    sel = summary["selected"]
    golden = summary["golden_records"]
    oos = summary["oos_records"]
    cfg = summary["config"]
    lines: list[str] = []
    lines.append(TASK4_HEADING)
    lines.append("")

    lines.append("### Grounded prompt design")
    lines.append("")
    lines.append("- File: `prompts/rag_answer.txt` (SHA-256 `" + cfg["prompt_sha256"] + "`).")
    lines.append("- Role: policy assistant.")
    lines.append("- Exact instruction: \"Answer only using the context below. If the answer is not in the context, say you do not know\".")
    lines.append("- Placeholders: `{context}` receives the top-3 reranked indexed policy strings (`<doc_id>: <text>`), `{question}` receives the user question.")
    lines.append("- Extra grounding rule: use only facts in the context and do not invent policy numbers, durations, fees, eligibility rules or exceptions.")
    lines.append("- Generation: existing Qwen2.5-0.5B-Instruct CPU backend, deterministic greedy decoding (`do_sample=False`), `max_new_tokens=128`.")
    lines.append("- Retrieval for accepted questions: dense MiniLM top-10 fused with BM25 top-10 via RRF (k=60), reranked by `cross-encoder/ms-marco-MiniLM-L6-v2`, then the top 3 become context.")
    lines.append("")

    lines.append("### Out-of-scope dataset")
    lines.append("")
    lines.append(f"- File: `data/oos_questions.json` (SHA-256 `{cfg['oos_sha256']}`), exactly 8 unique questions: 4 near-domain and 4 far-domain.")
    lines.append("- Every policy in `data/help_center.json` was inspected; none of these questions is answerable from the corpus.")
    lines.append("")
    lines.append("| # | Question | Type | Why the corpus cannot answer |")
    lines.append("| ---: | --- | --- | --- |")
    for i, q in enumerate(summary["oos_items"], start=1):
        lines.append(f"| {i} | {q['question']} | {q['domain_type']} | {q['reason']} |")
    lines.append("")

    lines.append("### Similarity-threshold sweep")
    lines.append("")
    lines.append("- Similarity is the top dense cosine value `1 - distance` from the cosine Chroma collection; RRF and cross-encoder scores are not used for thresholding.")
    lines.append("- Refuse when similarity is strictly below the threshold; equality passes.")
    lines.append("")
    lines.append("| Threshold | Golden accepted | Golden share | OOS refused | OOS share | Combined correct rate |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in sweep:
        lines.append(f"| {row['threshold']:.2f} | {row['golden_accepted']}/16 | {row['golden_accepted_share']:.4f} | {row['oos_refused']}/8 | {row['oos_refused_share']:.4f} | {row['combined_correct_rate']:.4f} |")
    lines.append("")
    lines.append(f"- Selected threshold: **{sel['threshold']:.2f}** with combined correct-behaviour rate **{sel['combined_correct_rate']:.4f}** (golden accepted {sel['golden_accepted']}/16, OOS refused {sel['oos_refused']}/8).")
    ties = [r["threshold"] for r in sweep if abs(r["combined_correct_rate"] - sel["combined_correct_rate"]) < 1e-12]
    if len(ties) > 1:
        lines.append(f"- Tie evidence: thresholds {', '.join(f'{t:.2f}' for t in ties)} share the highest combined rate; the lower threshold {sel['threshold']:.2f} was chosen as required.")
    else:
        lines.append(f"- Tie evidence: no tie at the maximum combined rate, so {sel['threshold']:.2f} is the unique winner.")
    lines.append("- Saved to `models/rag_threshold.json` as `{\"threshold\": " + f"{sel['threshold']:.2f}" + "}` for serving and later tasks.")
    lines.append("")
    lines.append("Golden top dense similarities (highest first): " + ", ".join(f"{s:.4f}" for s in sorted(summary["golden_sims"], reverse=True)) + ".")
    lines.append("")
    lines.append("OOS top dense similarities (highest first): " + ", ".join(f"{s:.4f}" for s in sorted(summary["oos_sims"], reverse=True)) + ".")
    lines.append("")

    lines.append("### Why a high or low threshold is harmful")
    lines.append("")
    lines.append("- Too high: genuine policy questions whose best passage scores below the cut-off are refused, so the assistant becomes unhelpful and the golden acceptance share collapses.")
    lines.append("- Too low: unrelated far-domain questions clear the cut-off, the generator is invoked on irrelevant context, and the assistant is more likely to answer unsupported questions or hallucinate.")
    lines.append("")

    lines.append("### Actual behaviour at the selected threshold")
    lines.append("")
    gen_calls = sum(1 for r in summary["all_records"] if r["generation_called"])
    lines.append(f"- 24 questions evaluated once: {len(golden)} golden and {len(oos)} OOS. Generator calls: **{gen_calls}** (threshold-refused questions never reach the generator).")
    accepted_golden = [r for r in golden if r["threshold_decision"] == "pass"]
    refused_golden = [r for r in golden if r["threshold_decision"] == "refuse"]
    refused_oos = [r for r in oos if r["threshold_decision"] == "refuse"]
    lines.append(f"- Golden: {len(accepted_golden)} accepted, {len(refused_golden)} threshold-refused; OOS: {len(refused_oos)} refused.")
    lines.append("")
    lines.append("Representative accepted answers (expected policy present and no grounding failure):")
    lines.append("")
    grounding_failures = detect_grounding_failures(golden)
    failed_ids = {f["question_id"] for f in grounding_failures}
    correct_ctx = [
        r for r in accepted_golden
        if any(s["doc_id"] == r.get("expected_doc_id") for s in r["sources"]) and r["question_id"] not in failed_ids
    ]
    shown = 0
    for r in (correct_ctx or accepted_golden):
        if shown >= 3:
            break
        lines.append(f"- **{r['question']}** (sim {r['similarity']:.4f}, expected `{r.get('expected_doc_id')}`) -> {r['answer']}")
        lines.append(f"  - Sources: {', '.join(s['doc_id'] for s in r['sources'])}")
        shown += 1
    if shown == 0:
        lines.append("- None (no golden question cleared the threshold).")
    lines.append("")
    lines.append("Exact threshold refusals (verbatim):")
    lines.append("")
    for r in (refused_golden + refused_oos)[:3]:
        lines.append(f"- **{r['question']}** (sim {r['similarity'] if r['similarity'] is not None else 'n/a'}) -> \"{r['answer']}\"")
    if not (refused_golden + refused_oos):
        lines.append("- None.")
    lines.append("")
    lines.append("Observed grounding failures and inappropriate acceptances:")
    lines.append("")
    accepted_oos = [r for r in oos if r["threshold_decision"] == "pass"]
    if grounding_failures:
        for failure in grounding_failures:
            r = failure["record"]
            source_ids = ", ".join(s["doc_id"] for s in r["sources"])
            lines.append(f"- Grounding failure on golden **{r['question']}** (expected `{r.get('expected_doc_id')}`, sources {source_ids}): {'; '.join(failure['reasons'])}. Model output: \"{r['answer'][:260]}\"")
    if accepted_oos:
        for r in accepted_oos:
            status = "model abstained and was normalized" if r["refused_reason"] == "model_abstention" else "generated an answer instead of refusing"
            lines.append(f"- Inappropriate acceptance at threshold {r['threshold']:.2f}: near-domain OOS **{r['question']}** (sim {r['similarity']:.4f}) {status}: \"{r['answer'][:200]}\"")
    if not grounding_failures and not accepted_oos:
        lines.append("- None observed.")
    lines.append("")

    lines.append("### Observed grounding behaviour and limitations")
    lines.append("")
    threshold_refusals = [r for r in summary["all_records"] if r["refused_reason"] == "threshold"]
    abstentions = [r for r in summary["all_records"] if r["refused_reason"] == "model_abstention"]
    lines.append(f"- Threshold refusals: {len(threshold_refusals)}; model abstentions normalized to the exact refusal text: {len(abstentions)}.")
    lines.append("- Even with the expected policy in context, the generator can misapply it: for the 40-minute delay question the DL-01 policy grants an INR 75 credit for exceeding 30 minutes, but the answer wrongly denied it. Acceptance is not answer correctness.")
    lines.append("- The sweep measures only acceptance/refusal behaviour, not factual correctness of generated answers; an accepted answer can still be wrong.")
    lines.append("- The threshold is selected and evaluated on the same 16 golden and 8 OOS questions, so the reported combined rate is optimistic and not an unbiased estimate; a held-out set would be needed to validate it.")
    lines.append("- The corpus is small (18 short policies), so dense cosine values are not calibrated; the chosen threshold should be re-checked if the policy corpus changes.")
    if abstentions:
        lines.append(f"- Explicit model abstentions were observed (e.g., {abstentions[0]['question']!r}); they are distinguished from threshold refusals in the results JSONL.")
    lines.append("")

    lines.append("### Persisted artefacts and reproduction")
    lines.append("")
    lines.append(f"- Results: `experiments/partD_rag_results.jsonl` (24 resume-safe records; config hashes below).")
    lines.append(f"- Threshold: `models/rag_threshold.json`.")
    lines.append(f"- Config: embed `{cfg['embed_model']}` rev `{cfg['embed_revision']}`; cross-encoder `{cfg['cross_encoder_model']}` rev `{cfg['cross_encoder_revision']}`; LLM `{cfg['llm_model_id']}`; RRF k=60; context top-{CONTEXT_TOP_K}; max_new_tokens={DEFAULT_MAX_NEW_TOKENS}.")
    lines.append(f"- Hashes: retrieval results `{cfg['retrieval_results_sha256']}`, golden `{cfg['golden_sha256']}`, prompt `{cfg['prompt_sha256']}`.")
    lines.append("")
    lines.append("```powershell")
    lines.append(r".\.venv\Scripts\python.exe scripts/partD_rag_eval.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def upsert_task4(report_path: Path, section: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    if TASK4_HEADING in text:
        start = text.index(TASK4_HEADING)
        rest = text[start + len(TASK4_HEADING):]
        next_idx = None
        for marker in ["\n## Task 5", "\n## Task 6", "\n## Task 7"]:
            idx = rest.find(marker)
            if idx != -1 and (next_idx is None or idx < next_idx):
                next_idx = idx
        if next_idx is None:
            new = text[:start].rstrip() + "\n\n" + section.rstrip() + "\n"
        else:
            new = text[:start].rstrip() + "\n\n" + section.rstrip() + "\n\n" + rest[next_idx:].lstrip("\n")
        report_path.write_text(new, encoding="utf-8")
    else:
        report_path.write_text(text.rstrip() + "\n\n" + section.rstrip() + "\n", encoding="utf-8")


def verify_report(report_path: Path) -> None:
    text = report_path.read_text(encoding="utf-8")
    headings = [
        "## Task 1 - Prompt-engineered ticket triage",
        "## Task 2 - Retrieval index",
        "## Task 3 - Retrieval strategies and measurement",
        TASK4_HEADING,
    ]
    for heading in headings:
        if text.count(heading) != 1:
            raise ValueError(f"heading must appear exactly once: {heading}")
    positions = [text.index(h) for h in headings]
    if positions != sorted(positions):
        raise ValueError("task headings out of order")
    for marker in ["### Grounded prompt design", "### Out-of-scope dataset", "### Similarity-threshold sweep", "### Actual behaviour at the selected threshold"]:
        if marker not in text:
            raise ValueError(f"report missing: {marker}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="recompute every record even if a valid stored one exists")
    parser.add_argument("--render-only", action="store_true", help="rebuild the report from saved thresholds/results without any model inference")
    args = parser.parse_args()

    golden_items = load_json(GOLDEN_PATH)
    oos_items = load_json(OOS_PATH)

    if args.render_only:
        retrieval_results = load_json(RETRIEVAL_RESULTS_PATH)
        threshold_payload = load_json(THRESHOLD_PATH)
        stored = load_jsonl(RESULTS_PATH)
        order = [f"golden_{i:02d}" for i in range(1, 17)] + [f"oos_{i:02d}" for i in range(1, 9)]
        records = [stored[rid] for rid in order if rid in stored]
        if len(records) != 24:
            raise ValueError(f"expected 24 stored records for render-only, got {len(records)}")
        golden_records = [r for r in records if r["kind"] == "golden"]
        oos_records = [r for r in records if r["kind"] == "oos"]
        summary = {
            "sweep": threshold_payload["sweep"],
            "selected": threshold_payload["selected"],
            "golden_sims": golden_top_similarities(retrieval_results),
            "oos_sims": [float(r["similarity"]) for r in oos_records],
            "config": threshold_payload["config"],
            "oos_items": oos_items,
            "golden_records": golden_records,
            "oos_records": oos_records,
            "all_records": records,
        }
        section = render_task4(summary)
        upsert_task4(REPORT_PATH, section)
        verify_report(REPORT_PATH)
        print("render_only=1 records=24 report_verification=PASSED")
        return

    assert len(golden_items) == 16, f"expected 16 golden questions, got {len(golden_items)}"
    assert len(oos_items) == 8, f"expected 8 OOS questions, got {len(oos_items)}"
    assert len({q["question"] for q in oos_items}) == 8, "OOS questions must be unique"
    assert sum(1 for q in oos_items if q["domain_type"] == "near_domain") == 4
    assert sum(1 for q in oos_items if q["domain_type"] == "far_domain") == 4

    docs = load_policy_corpus()
    doc_map = {d.doc_id: d for d in docs}
    retrieval_results = load_json(RETRIEVAL_RESULTS_PATH)
    collection = open_collection(CHROMA_PATH, COLLECTION_NAME)
    prompt_template = load_prompt_template()

    golden_sims = golden_top_similarities(retrieval_results)
    oos_sims = []
    for q in oos_items:
        rows = dense_search(q["question"], collection, top_k=RETRIEVE_TOP_K)
        oos_sims.append(max(float(r["similarity"]) for r in rows))

    sweep = build_sweep(golden_sims, oos_sims)
    selected = choose_threshold(sweep)
    threshold = float(selected["threshold"])

    retrieval_cfg = retrieval_results["config"]
    config = {
        "embed_model": retrieval_cfg["embed_model"],
        "embed_revision": retrieval_cfg["embed_revision"],
        "collection": retrieval_cfg["collection"],
        "cross_encoder_model": retrieval_cfg["cross_encoder_model"],
        "cross_encoder_revision": retrieval_cfg["cross_encoder_revision"],
        "llm_model_id": LLM_MODEL_ID,
        "prompt_sha256": sha256_file(PROMPT_PATH),
        "golden_sha256": sha256_file(GOLDEN_PATH),
        "oos_sha256": sha256_file(OOS_PATH),
        "retrieval_results_sha256": sha256_file(RETRIEVAL_RESULTS_PATH),
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "context_top_k": CONTEXT_TOP_K,
    }

    threshold_payload = {
        "threshold": threshold,
        "grid": THRESHOLD_GRID,
        "selection_rule": "highest combined correct-behaviour rate; exact ties resolved by the lower threshold",
        "selected": selected,
        "sweep": sweep,
        "golden_sims": golden_sims,
        "oos_sims": oos_sims,
        "config": config,
        "refusal_text": REFUSAL_TEXT,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_PATH.write_text(json.dumps(threshold_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    existing = load_jsonl(RESULTS_PATH)
    llm = None

    def get_llm():
        nonlocal llm
        if llm is None:
            from app.local_llm import LocalLLM
            llm = LocalLLM(max_new_tokens=DEFAULT_MAX_NEW_TOKENS)
        return llm

    bm25_cache = None

    def get_bm25():
        nonlocal bm25_cache
        if bm25_cache is None:
            from app.retrieval import build_bm25_index
            bm25_cache = build_bm25_index(docs)
        return bm25_cache

    records: list[dict[str, Any]] = []
    golden_records: list[dict[str, Any]] = []
    oos_records: list[dict[str, Any]] = []

    for idx, item in enumerate(golden_items, start=1):
        rid = f"golden_{idx:02d}"
        prior = existing.get(rid)
        reusable = (
            prior is not None
            and not args.force
            and prior.get("complete") is True
            and abs(float(prior.get("threshold", -1)) - threshold) < 1e-12
            and prior.get("config", {}).get("prompt_sha256") == config["prompt_sha256"]
        )
        if reusable:
            rec = prior
        else:
            retrieval_q = retrieval_results["questions"][idx - 1]
            if retrieval_q["question"] != item["question"]:
                raise ValueError(f"golden order mismatch at index {idx}: {retrieval_q['question']!r} vs {item['question']!r}")
            dense_rows, bm25_rows, reranked_rows = reconstruct_golden(retrieval_q, doc_map)
            top_sim = max(float(r["similarity"]) for r in dense_rows)
            needs_llm = threshold_decision(top_sim, threshold) == "pass"
            result = run_pipeline(
                item["question"],
                dense_rows,
                bm25_rows,
                threshold,
                get_llm() if needs_llm else None,
                reranked_rows=reranked_rows,
            )
            rec = {
                "question_id": rid,
                "kind": "golden",
                "question": item["question"],
                "expected_doc_id": item["expected_doc_id"],
                "domain_type": None,
                "config": config,
                "retrieval_reused": True,
                "complete": True,
                **{k: v for k, v in result.items() if k != "question"},
            }
        records.append(rec)
        golden_records.append(rec)

    for idx, item in enumerate(oos_items, start=1):
        rid = f"oos_{idx:02d}"
        prior = existing.get(rid)
        reusable = (
            prior is not None
            and not args.force
            and prior.get("complete") is True
            and abs(float(prior.get("threshold", -1)) - threshold) < 1e-12
            and prior.get("config", {}).get("prompt_sha256") == config["prompt_sha256"]
        )
        if reusable:
            rec = prior
        else:
            dense_rows = dense_search(item["question"], collection, top_k=RETRIEVE_TOP_K)
            top_sim = max(float(r["similarity"]) for r in dense_rows)
            if threshold_decision(top_sim, threshold) == "refuse":
                from app.rag_assistant import _refusal_result
                result = _refusal_result(item["question"], top_sim, threshold, "refuse", "threshold", generation_called=False)
            else:
                from app.retrieval import bm25_search
                bm25_rows = bm25_search(item["question"], get_bm25(), docs, top_k=RETRIEVE_TOP_K)
                result = run_pipeline(item["question"], dense_rows, bm25_rows, threshold, get_llm())
            rec = {
                "question_id": rid,
                "kind": "oos",
                "question": item["question"],
                "expected_doc_id": None,
                "domain_type": item["domain_type"],
                "reason": item["reason"],
                "config": config,
                "retrieval_reused": False,
                "complete": True,
                **{k: v for k, v in result.items() if k != "question"},
            }
        records.append(rec)
        oos_records.append(rec)

    write_jsonl(RESULTS_PATH, records)

    summary = {
        "sweep": sweep,
        "selected": selected,
        "golden_sims": golden_sims,
        "oos_sims": oos_sims,
        "config": config,
        "oos_items": oos_items,
        "golden_records": golden_records,
        "oos_records": oos_records,
        "all_records": records,
    }
    section = render_task4(summary)
    upsert_task4(REPORT_PATH, section)
    verify_report(REPORT_PATH)

    print(f"golden={len(golden_items)} oos={len(oos_items)}")
    print(f"prompt_sha256={config['prompt_sha256']}")
    for row in sweep:
        print(f"t={row['threshold']:.2f} golden_accepted={row['golden_accepted']}/16 oos_refused={row['oos_refused']}/8 combined={row['combined_correct_rate']:.4f}")
    print(f"selected_threshold={threshold:.2f} combined={selected['combined_correct_rate']:.4f}")
    gen_calls = sum(1 for r in records if r["generation_called"])
    print(f"generator_calls={gen_calls}")
    for kind, recs in (("golden", golden_records), ("oos", oos_records)):
        acc = sum(1 for r in recs if r["threshold_decision"] == "pass")
        ref = sum(1 for r in recs if r["threshold_decision"] == "refuse")
        abst = sum(1 for r in recs if r["refused_reason"] == "model_abstention")
        print(f"{kind}: accepted={acc} refused={ref} abstained={abst}")
    print(f"results={RESULTS_PATH}")
    print(f"threshold_file={THRESHOLD_PATH}")
    print("report_verification=PASSED")


if __name__ == "__main__":
    main()
