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
    DEFAULT_EVIDENCE_MAX_NEW_TOKENS,
    EVIDENCE_PROMPT_PATH,
    REFUSAL_TEXT,
    THRESHOLD_PATH,
    load_prompt_template,
    load_threshold_config,
    run_pipeline_evidence,
    threshold_decision,
)
from app.retrieval import (
    CHROMA_PATH,
    COLLECTION_NAME,
    RETRIEVE_TOP_K,
    bm25_search,
    build_bm25_index,
    dense_search,
    load_policy_corpus,
    open_collection,
)
from scripts.partD_rag_eval import (
    GOLDEN_PATH,
    OOS_PATH,
    RESULTS_PATH,
    RETRIEVAL_RESULTS_PATH,
    load_json,
    reconstruct_golden,
    verify_report,
    write_jsonl,
)

IMPROVED_RESULTS_PATH = ROOT / "experiments" / "partD_rag_improved_results.jsonl"
DEV_RESULTS_PATH = ROOT / "experiments" / "partD_rag_improvement_dev.json"
REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
REFINEMENT_HEADING = "### Grounding reliability refinement"

DEV_QUESTIONS = [
    {"question_id": "dev_01", "question": "How do I get a refund for a missing item in my order?", "kind": "dev_in_scope"},
    {"question_id": "dev_02", "question": "When are restaurant partner payouts made?", "kind": "dev_in_scope"},
    {"question_id": "dev_03", "question": "Do you deliver in Paris?", "kind": "dev_out_of_scope"},
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def answer_record_evidence(question, *, rid, kind, docs, collection, bm25, threshold, llm, template, config, expected_doc_id=None, domain_type=None, reason=None, dense_rows=None, reranked_rows=None, retrieval_reused=False):
    if dense_rows is None:
        dense_rows = dense_search(question, collection, top_k=RETRIEVE_TOP_K)
    top_sim = max(float(r["similarity"]) for r in dense_rows) if dense_rows else None
    if threshold_decision(top_sim, threshold) == "refuse":
        result = {
            "question": question, "answer": REFUSAL_TEXT, "raw_answer": None, "refused": True,
            "refused_reason": "threshold", "threshold": float(threshold), "similarity": top_sim,
            "threshold_decision": "refuse", "sources": [], "context": "", "generation_called": False,
            "generation_status": "threshold_refused", "generated_tokens": 0, "elapsed_seconds": 0.0,
            "mode": "evidence_constrained", "selected_policy_id": None, "selection_status": None,
        }
    else:
        bm25_rows = bm25_search(question, bm25, docs, top_k=RETRIEVE_TOP_K)
        result = run_pipeline_evidence(question, dense_rows, bm25_rows, threshold, llm,
            reranked_rows=reranked_rows, template=template, max_new_tokens=DEFAULT_EVIDENCE_MAX_NEW_TOKENS,
            doc_text_by_id={d.doc_id: d.text for d in docs})
    return {
        "question_id": rid, "kind": kind, "question": question, "expected_doc_id": expected_doc_id,
        "domain_type": domain_type, "reason": reason, "config": config, "retrieval_reused": retrieval_reused,
        "complete": True, **{k: v for k, v in result.items() if k != "question"},
    }


def is_correct_policy_answer(rec, doc_map):
    if rec.get("kind") != "golden":
        return False
    expected = rec.get("expected_doc_id")
    if rec.get("selected_policy_id") != expected:
        return False
    doc = doc_map.get(expected)
    if not doc:
        return False
    return rec.get("answer") == f"According to {expected}: {doc.text.strip()}"


def is_unsupported_or_incorrect_baseline(rec, doc_map):
    if rec.get("kind") != "golden" or rec.get("threshold_decision") != "pass":
        return False
    expected = rec.get("expected_doc_id")
    sources = [s["doc_id"] for s in rec.get("sources", [])]
    ans = (rec.get("answer") or "").lower()
    if expected and expected not in sources:
        return True
    doc = doc_map.get(expected)
    if not doc:
        return False
    text = doc.text.lower()
    if "at most 50 percent" in text and "full refund" in ans:
        return True
    if expected == "ZPOL-DL-01" and ("not receive any delay credit" in ans or "will not qualify" in ans or "no delay credit" in ans):
        return True
    return False


def compare(baseline, improved, doc_map):
    b_by = {r["question_id"]: r for r in baseline}
    i_by = {r["question_id"]: r for r in improved}
    golden_ids = [r["question_id"] for r in baseline if r["kind"] == "golden"]
    oos_ids = [r["question_id"] for r in baseline if r["kind"] == "oos"]
    b_g = {
        "answered_accepted_without_known_grounding_failure": sum(1 for qid in golden_ids if b_by[qid].get("threshold_decision") == "pass" and not is_unsupported_or_incorrect_baseline(b_by[qid], doc_map)),
        "incorrect_or_unsupported": sum(1 for qid in golden_ids if is_unsupported_or_incorrect_baseline(b_by[qid], doc_map)),
        "in_scope_refusals": sum(1 for qid in golden_ids if b_by[qid].get("answer") == REFUSAL_TEXT),
    }
    i_g = {
        "answered_correct": sum(1 for qid in golden_ids if is_correct_policy_answer(i_by[qid], doc_map)),
        "incorrect_or_unsupported": sum(1 for qid in golden_ids if i_by[qid].get("threshold_decision") == "pass" and i_by[qid].get("answer") != REFUSAL_TEXT and not is_correct_policy_answer(i_by[qid], doc_map)),
        "in_scope_refusals": sum(1 for qid in golden_ids if i_by[qid].get("answer") == REFUSAL_TEXT),
    }
    b_o = {"oos_refused": sum(1 for qid in oos_ids if b_by[qid].get("answer") == REFUSAL_TEXT), "oos_answered": sum(1 for qid in oos_ids if b_by[qid].get("answer") != REFUSAL_TEXT)}
    i_o = {"oos_refused": sum(1 for qid in oos_ids if i_by[qid].get("answer") == REFUSAL_TEXT), "oos_answered": sum(1 for qid in oos_ids if i_by[qid].get("answer") != REFUSAL_TEXT)}
    wrong_policy = []
    for qid in golden_ids:
        r = i_by[qid]
        if r.get("selection_status") == "selected" and r.get("selected_policy_id") != r.get("expected_doc_id"):
            wrong_policy.append({"question_id": qid, "expected": r.get("expected_doc_id"), "selected": r.get("selected_policy_id"), "question": r.get("question")})
    case_ids = {
        "refund_cancellation_after_cooking": "golden_03",
        "delay_compensation_40min": "golden_04",
        "missing_item_paneer_roll": "golden_01",
        "unreachable_delivery_partner": "golden_05",
        "london_oos": "oos_01",
    }
    cases = {}
    for name, qid in case_ids.items():
        b = b_by[qid]; i = i_by[qid]
        cases[name] = {
            "question_id": qid, "question": b["question"], "expected_doc_id": b.get("expected_doc_id"),
            "baseline": {"answer": b.get("answer"), "refused": b.get("refused"), "refused_reason": b.get("refused_reason"), "sources": [s["doc_id"] for s in b.get("sources", [])], "threshold_decision": b.get("threshold_decision")},
            "improved": {"answer": i.get("answer"), "refused": i.get("refused"), "refused_reason": i.get("refused_reason"), "selected_policy_id": i.get("selected_policy_id"), "selection_status": i.get("selection_status"), "sources": [s["doc_id"] for s in i.get("sources", [])], "threshold_decision": i.get("threshold_decision")},
        }
    return {"baseline_golden": b_g, "improved_golden": i_g, "baseline_oos": b_o, "improved_oos": i_o, "wrong_policy_selections": wrong_policy, "known_cases": cases}


def render_refinement(summary):
    c = summary["comparison"]
    bg, ig = c["baseline_golden"], c["improved_golden"]
    bo, io = c["baseline_oos"], c["improved_oos"]
    lines = []
    lines.append(REFINEMENT_HEADING)
    lines.append("")
    lines.append("Bounded post-approval refinement of Task 4 (not a separate assignment task). Original baseline prompt, threshold, 24 baseline records, and all baseline metrics remain unchanged.")
    lines.append("")
    lines.append("- Improved prompt: `prompts/rag_answer_evidence.txt` (SHA-256 `" + summary["config"]["improved_prompt_sha256"] + "`). It keeps the required grounded instruction and asks the model to return strict JSON selecting one retrieved `policy_id` or `NONE`.")
    lines.append("- Validation: only a JSON object with exactly `{\"policy_id\": <allowed retrieved ID or \"NONE\">}` is accepted. IDs outside the top-3 retrieved context, malformed JSON, extra keys, and abstentions are rejected.")
    lines.append("- Answer construction: for a valid selected ID, the final answer is rendered deterministically from the original policy text as `According to <POLICY_ID>: <original policy text>`. This preserves all monetary amounts, percentages, timelines, conditions, and exceptions; the model does not author factual policy claims.")
    lines.append("- Fallback: invalid/malformed/abstained selections return the exact refusal text `" + REFUSAL_TEXT + "`.")
    lines.append("- Preserved: Qwen/MiniLM/cross-encoder pipeline, top-3 context, dense cosine threshold 0.25, refusal message, baseline prompt/mode, and baseline evaluation artefact.")
    lines.append("")
    lines.append("Small development verification (separate from golden/OOS, used before freezing): " + ", ".join([f"{d['question_id']}={d['selection_status']}/{d.get('selected_policy_id')}" for d in summary["dev_records"]]) + ". It demonstrated valid selection and evidence rendering, but also showed a wrong out-of-scope selection (dev_03 selected an unrelated policy), so the mechanism was retained without tuning against golden questions.")
    lines.append("")
    lines.append("| Metric (24 original questions) | Baseline | Improved (evidence-constrained) |")
    lines.append("| --- | ---: | ---: |")
    lines.append(f"| Golden accepted without known grounding failure (baseline heuristic) | {bg['answered_accepted_without_known_grounding_failure']}/16 | n/a |")
    lines.append(f"| Golden correct (selected expected policy + exact original policy text) | n/a | {ig['answered_correct']}/16 |")
    lines.append(f"| Golden incorrect/unsupported accepted answers | {bg['incorrect_or_unsupported']}/16 | {ig['incorrect_or_unsupported']}/16 |")
    lines.append(f"| Golden in-scope refusals (threshold or model/validation) | {bg['in_scope_refusals']}/16 | {ig['in_scope_refusals']}/16 |")
    lines.append(f"| OOS refusals | {bo['oos_refused']}/8 | {io['oos_refused']}/8 |")
    lines.append(f"| OOS answered (unsupported by corpus) | {bo['oos_answered']}/8 | {io['oos_answered']}/8 |")
    lines.append(f"| Incorrect policy selections (wrong retrieved ID chosen) | n/a | {len(c['wrong_policy_selections'])} |")
    lines.append("")
    lines.append("Known failure-case outcomes (retrospective regression check; same evaluated questions):")
    lines.append("")
    for name, case in c["known_cases"].items():
        b = case["baseline"]; im = case["improved"]
        lines.append(f"- **{name}** (`{case['question_id']}`, expected `{case['expected_doc_id']}`): baseline={'REFUSED' if b['answer']==REFUSAL_TEXT else 'answered'} / improved={'REFUSED' if im['answer']==REFUSAL_TEXT else 'answered'} (selected `{im.get('selected_policy_id')}`, status `{im.get('selection_status')}`). Improved: {im['answer'][:220]}")
    lines.append("")
    if c["wrong_policy_selections"]:
        lines.append("Wrong policy selections (improved, accepted but wrong ID): " + "; ".join([f"{w['question_id']} expected {w['expected']} selected {w['selected']}" for w in c["wrong_policy_selections"]]) + ".")
        lines.append("")
    lines.append("Interpretation: the refinement removes free-form factual generation, so accepted improved answers are policy-text-grounded by construction and preserve policy facts/numbers. It fixes the observed RF-03/DL-01 free-form contradictions when the expected policy is selected. It does **not** fix retrieval misses or wrong policy selection: when the expected policy is absent from top-3 (missing-item paneer roll, unreachable delivery partner) the model can still select a plausible but wrong retrieved policy, and an in-scope question may be refused when the model abstains. OOS totals are unchanged (7/8 refused) but cases shifted: London is now refused by `NONE` selection, while `oos_02` (schedule biryani next month) is a regression where the model selected unrelated `ZPOL-RP-09`; this is an unsupported answer caused by wrong selection despite strict ID validation. These are retrospective checks on the same evaluated set, not independent generalization evidence. Threshold/guardrail behaviour is unchanged (0.25).")
    lines.append("")
    lines.append("Remaining limitations: retrieval top-3 misses; no reranker/threshold retuning; wrong-policy selection when a plausible but non-answering policy is retrieved; small-corpus/same-set evaluation (optimistic); evidence-constrained answers quote policy text rather than synthesizing user-friendly prose.")
    lines.append("")
    lines.append("- Improved results: `experiments/partD_rag_improved_results.jsonl`; baseline preserved at `experiments/partD_rag_results.jsonl`.")
    lines.append("")
    return "\n".join(lines)


def upsert_refinement(report_path, section):
    text = report_path.read_text(encoding="utf-8")
    if REFINEMENT_HEADING in text:
        start = text.index(REFINEMENT_HEADING)
        rest = text[start + len(REFINEMENT_HEADING):]
        m = None
        for marker in ["\n### ", "\n## "]:
            idx = rest.find(marker)
            if idx != -1 and (m is None or idx < m):
                m = idx
        new = (text[:start].rstrip() + "\n\n" + section.rstrip() + "\n") if m is None else (text[:start].rstrip() + "\n\n" + section.rstrip() + "\n" + rest[m:])
        report_path.write_text(new, encoding="utf-8")
        return
    marker = "### Persisted artefacts and reproduction"
    if marker in text:
        idx = text.index(marker)
        report_path.write_text(text[:idx].rstrip() + "\n\n" + section.rstrip() + "\n\n" + text[idx:], encoding="utf-8")
    else:
        report_path.write_text(text.rstrip() + "\n\n" + section.rstrip() + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-only", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()

    docs = load_policy_corpus()
    doc_map = {d.doc_id: d for d in docs}
    baseline = [json.loads(l) for l in RESULTS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    threshold_cfg = load_threshold_config()
    threshold = float(threshold_cfg["threshold"])
    template = load_prompt_template(EVIDENCE_PROMPT_PATH)
    config = {
        "mode": "evidence_constrained", "threshold": threshold,
        "improved_prompt_sha256": sha256_file(EVIDENCE_PROMPT_PATH),
        "baseline_prompt_sha256": sha256_file(ROOT / "prompts" / "rag_answer.txt"),
        "baseline_results_sha256": sha256_file(RESULTS_PATH),
        "threshold_config_sha256": sha256_file(THRESHOLD_PATH),
        "max_new_tokens": DEFAULT_EVIDENCE_MAX_NEW_TOKENS, "context_top_k": CONTEXT_TOP_K,
    }

    if args.render_only:
        improved = [json.loads(l) for l in IMPROVED_RESULTS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        dev = load_json(DEV_RESULTS_PATH)
        summary = {"config": config, "comparison": compare(baseline, improved, doc_map), "dev_records": dev["records"]}
        upsert_refinement(REPORT_PATH, render_refinement(summary))
        verify_report(REPORT_PATH)
        print("render_only=1")
        return

    collection = open_collection(CHROMA_PATH, COLLECTION_NAME)
    bm25 = build_bm25_index(docs)
    retrieval_results = load_json(RETRIEVAL_RESULTS_PATH)
    golden_items = load_json(GOLDEN_PATH)
    oos_items = load_json(OOS_PATH)

    from app.local_llm import LocalLLM
    llm = LocalLLM(max_new_tokens=DEFAULT_EVIDENCE_MAX_NEW_TOKENS)

    dev_records = []
    for item in DEV_QUESTIONS:
        rec = answer_record_evidence(item["question"], rid=item["question_id"], kind=item["kind"], docs=docs, collection=collection, bm25=bm25, threshold=threshold, llm=llm, template=template, config=config)
        dev_records.append(rec)
        print(f"DEV {rec['question_id']} status={rec['selection_status']} selected={rec['selected_policy_id']} refused={rec['refused']} answer={rec['answer'][:120]}")
    DEV_RESULTS_PATH.write_text(json.dumps({"config": config, "records": dev_records, "generated_at": datetime.now(timezone.utc).isoformat()}, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.dev_only:
        print(f"dev_results={DEV_RESULTS_PATH}")
        return

    improved_records = []
    for idx, item in enumerate(golden_items, start=1):
        rid = f"golden_{idx:02d}"
        retrieval_q = retrieval_results["questions"][idx - 1]
        assert retrieval_q["question"] == item["question"]
        dense_rows, _bm25_rows, reranked_rows = reconstruct_golden(retrieval_q, doc_map)
        rec = answer_record_evidence(item["question"], rid=rid, kind="golden", docs=docs, collection=collection, bm25=bm25, threshold=threshold, llm=llm, template=template, config=config, expected_doc_id=item["expected_doc_id"], dense_rows=dense_rows, reranked_rows=reranked_rows, retrieval_reused=True)
        improved_records.append(rec)
        print(f"{rid} sel={rec['selection_status']} id={rec['selected_policy_id']} refused={rec['refused']}")

    for idx, item in enumerate(oos_items, start=1):
        rid = f"oos_{idx:02d}"
        dense_rows = dense_search(item["question"], collection, top_k=RETRIEVE_TOP_K)
        rec = answer_record_evidence(item["question"], rid=rid, kind="oos", docs=docs, collection=collection, bm25=bm25, threshold=threshold, llm=llm, template=template, config=config, domain_type=item["domain_type"], reason=item["reason"], dense_rows=dense_rows, reranked_rows=None, retrieval_reused=False)
        improved_records.append(rec)
        print(f"{rid} sel={rec['selection_status']} id={rec['selected_policy_id']} refused={rec['refused']}")

    write_jsonl(IMPROVED_RESULTS_PATH, improved_records)
    summary = {"config": config, "comparison": compare(baseline, improved_records, doc_map), "dev_records": dev_records}
    upsert_refinement(REPORT_PATH, render_refinement(summary))
    verify_report(REPORT_PATH)
    c = summary["comparison"]
    print(json.dumps({"baseline_golden": c["baseline_golden"], "improved_golden": c["improved_golden"], "baseline_oos": c["baseline_oos"], "improved_oos": c["improved_oos"], "wrong_policy_selections": c["wrong_policy_selections"]}, indent=2))
    print(f"improved_results={IMPROVED_RESULTS_PATH}")
    print("report_verification=PASSED")


if __name__ == "__main__":
    main()
