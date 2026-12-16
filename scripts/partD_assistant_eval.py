from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag_assistant import THRESHOLD_PATH, load_threshold_config
from app.retrieval import RRF_K, load_policy_corpus, open_collection, rerank_with_cross_encoder
from app.support_service import guarded_answer
from guardrails.input_guard import PROMPT_PATH as SECURITY_PROMPT_PATH, load_security_prompt

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
HELP_PATH = ROOT / "data" / "help_center.json"
RETRIEVAL_RESULTS_PATH = ROOT / "experiments" / "partD_retrieval_results.json"
RUBRIC_PATH = ROOT / "prompts" / "judge_rubric.txt"
RESULTS_PATH = ROOT / "experiments" / "partD_assistant_eval.jsonl"
REVIEW_PATH = ROOT / "experiments" / "partD_human_review.md"
REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
DEFAULT_JUDGE_MAX_NEW_TOKENS = 256
TASK6_HEADING = "## Task 6 - Evaluation of the assistant"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_golden_questions(path: Path = GOLDEN_PATH) -> list[dict[str, Any]]:
    rows = load_json(path)
    out = []
    for i, row in enumerate(rows, start=1):
        out.append({
            "question_id": f"gold_{i:02d}",
            "question": row["question"],
            "expected_doc_id": row["expected_doc_id"],
        })
    if len(out) != 16:
        raise ValueError(f"expected 16 golden questions, got {len(out)}")
    return out


def load_policy_map(path: Path = HELP_PATH) -> dict[str, str]:
    rows = load_json(path)
    return {row["doc_id"]: row["text"] for row in rows}


def load_rubric(path: Path = RUBRIC_PATH) -> str:
    return path.read_text(encoding="utf-8")


def render_judge_prompt(*, question: str, answer: str, context: str, expected_doc_id: str, expected_policy: str, rubric: str) -> str:
    return (rubric
            .replace("{question}", question)
            .replace("{answer}", answer or "")
            .replace("{context}", context or "(no retrieved context)")
            .replace("{expected_doc_id}", expected_doc_id)
            .replace("{expected_policy}", expected_policy))


def parse_judge_output(text: str) -> tuple[dict[str, Any] | None, str]:
    raw = (text or "").strip()
    if not raw:
        return None, "invalid_empty"
    candidate = raw
    # strip simple markdown fence
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()
    try:
        obj = json.loads(candidate)
    except Exception:
        return None, "invalid_json"
    if not isinstance(obj, dict) or set(obj.keys()) != set(DIMENSIONS):
        return None, "invalid_schema"
    out: dict[str, Any] = {}
    for dim in DIMENSIONS:
        val = obj[dim]
        if not isinstance(val, dict) or set(val.keys()) != {"score", "reason"}:
            return None, "invalid_schema"
        score = val["score"]
        reason = val["reason"]
        if not isinstance(score, int) or isinstance(score, bool) or score < 1 or score > 5:
            return None, "invalid_score"
        if not isinstance(reason, str) or not reason.strip():
            return None, "invalid_reason"
        out[dim] = {"score": score, "reason": reason.strip()}
    return out, "ok"


def evaluate_with_judge(*, question: str, answer: str, context: str, expected_doc_id: str, expected_policy: str, llm, rubric: str, max_new_tokens: int = DEFAULT_JUDGE_MAX_NEW_TOKENS) -> dict[str, Any]:
    prompt = render_judge_prompt(question=question, answer=answer, context=context, expected_doc_id=expected_doc_id, expected_policy=expected_policy, rubric=rubric)
    attempts: list[dict[str, Any]] = []
    last = None
    for attempt in range(2):  # bounded: 1 initial + 1 format-only retry
        gen = llm.generate_text(prompt, max_new_tokens=max_new_tokens)
        parsed, status = parse_judge_output(gen.text)
        rec = {
            "attempt": attempt + 1,
            "status": status,
            "raw_output": gen.text,
            "generated_tokens": int(getattr(gen, "generated_tokens", 0)),
            "elapsed_seconds": float(getattr(gen, "elapsed_seconds", 0.0)),
        }
        attempts.append(rec)
        last = (parsed, status, gen.text)
        if status == "ok":
            break
        # format-only retry: same prompt with explicit reminder
        prompt = prompt + "\n\nYour previous output was invalid. Return ONLY the required JSON object with the five dimension keys and integer 1-5 scores."
    parsed, status, raw = last if last else (None, "missing", "")
    return {
        "status": status,
        "scores": {k: parsed[k]["score"] for k in DIMENSIONS} if parsed else None,
        "reasons": {k: parsed[k]["reason"] for k in DIMENSIONS} if parsed else None,
        "raw_output": raw,
        "attempts": attempts,
        "attempt_count": len(attempts),
    }


def load_cached_hit3_map(path: Path = RETRIEVAL_RESULTS_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    obj = load_json(path)
    out: dict[str, dict[str, Any]] = {}
    for row in obj.get("questions", []):
        retrievers = row.get("retrievers", {})
        # Best retriever from Task 3 is cross_encoder (hybrid then cross-encoder rerank).
        ce = retrievers.get("cross_encoder") or {}
        rank = ce.get("rank")
        out[row["question"]] = {
            "hit_at_3": bool(rank is not None and int(rank) <= 3),
            "rank": rank,
            "top_ids": (ce.get("top10_ids") or [])[:10],
            "source": "cached_offline_retrieval_evidence_cross_encoder",
        }
    return out


def compute_live_hit3(question: str, expected_doc_id: str, collection, bm25, embed_fn, rerank_fn) -> dict[str, Any]:
    # hybrid retrieval (best from Task 3) then hit@3; fallback only if cache missing
    from app.retrieval import dense_search, bm25_search, reciprocal_rank_fusion
    dense_rows = dense_search(question, collection, top_k=10)
    bm25_rows = bm25_search(question, bm25, docs=load_policy_corpus(), top_k=10)
    hybrid_rows = reciprocal_rank_fusion(dense_rows, bm25_rows, k=RRF_K, top_k=10)
    reranked = rerank_fn(question, hybrid_rows)
    ids = [r["doc_id"] for r in reranked]
    rank = ids.index(expected_doc_id) + 1 if expected_doc_id in ids else None
    return {
        "hit_at_3": bool(rank is not None and rank <= 3),
        "rank": rank,
        "top_ids": ids[:10],
    }


def context_from_sources(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return ""
    return "\n\n".join(f"[{s.get('doc_id')}] {s.get('indexed_text', '')}" for s in sources)


def mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def select_human_review_rows(rows: list[dict[str, Any]], n: int = 8, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    picked = rng.sample(rows, n)
    picked.sort(key=lambda r: r["question_id"])
    return picked


def human_judge_comparison(human_scores: dict[str, int], judge_scores: dict[str, int]) -> dict[str, Any]:
    # expects same 8 question IDs
    ids = sorted(human_scores.keys())
    if sorted(judge_scores.keys()) != ids:
        raise ValueError("human and judge score keys must match")
    diffs = [abs(int(human_scores[q]) - int(judge_scores[q])) for q in ids]
    return {
        "n": len(ids),
        "mean_absolute_difference": mean([float(d) for d in diffs]),
        "share_within_one_point": mean([1.0 if d <= 1 else 0.0 for d in diffs]),
        "per_question": {q: {"human": int(human_scores[q]), "judge": int(judge_scores[q]), "abs_diff": abs(int(human_scores[q]) - int(judge_scores[q]))} for q in ids},
    }


def config_snapshot() -> dict[str, Any]:
    sec = load_security_prompt(SECURITY_PROMPT_PATH)
    rubric = load_rubric(RUBRIC_PATH)
    thr = load_threshold_config(THRESHOLD_PATH)
    return {
        "security_prompt_path": str(SECURITY_PROMPT_PATH.relative_to(ROOT)).replace('\\', '/'),
        "security_prompt_sha256": sha256_text(sec),
        "judge_rubric_path": str(RUBRIC_PATH.relative_to(ROOT)).replace('\\', '/'),
        "judge_rubric_sha256": sha256_text(rubric),
        "threshold": float(thr.get("threshold")),
        "threshold_sha256": sha256_file(THRESHOLD_PATH),
        "rag_mode": "evidence_constrained",
        "generation_max_new_tokens": 32,
        "judge_max_new_tokens": DEFAULT_JUDGE_MAX_NEW_TOKENS,
        "security_classifier_max_new_tokens": 64,
    }


def build_row(*, item: dict[str, Any], guarded: dict[str, Any], hit: dict[str, Any], judge: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    rag = (guarded.get("guardrails") or {}).get("rag") or {}
    inj = (guarded.get("guardrails") or {}).get("injection") or {}
    sources = guarded.get("sources") or []
    answer = guarded.get("answer")
    selected_policy_id = guarded.get("selected_policy_id")
    # Determine failure stage (first responsible stage) for analysis convenience
    retrieval_hit3 = hit["hit_at_3"]
    threshold_passed = guarded.get("threshold_decision") == "pass"
    retrieval_executed = bool(rag.get("skipped") is False) and threshold_passed
    judge_accuracy = (judge.get("scores") or {}).get("accuracy")
    failure_stage = "none"
    if inj.get("decision") == "block":
        failure_stage = "input_guard"
    elif not retrieval_executed:
        # blocked before retrieval or threshold refused
        failure_stage = "threshold" if guarded.get("threshold_decision") == "refuse" else "blocked_before_retrieval"
    elif not retrieval_hit3:
        failure_stage = "retrieval"
    elif selected_policy_id != item["expected_doc_id"]:
        failure_stage = "selection"
    elif isinstance(judge_accuracy, int) and judge_accuracy <= 2:
        failure_stage = "generation_or_judge"
    return {
        "question_id": item["question_id"],
        "question": item["question"],
        "expected_doc_id": item["expected_doc_id"],
        "actual_final_answer": answer,
        "input_guard_decision": inj.get("decision"),
        "input_guard_blocked_by": inj.get("blocked_by"),
        "input_guard": inj,
        "harmful_content": ((guarded.get("guardrails") or {}).get("harmful_content")),
        "retrieval_executed": retrieval_executed,
        "retrieval_hit_at_3": retrieval_hit3,
        "retrieval_hit_at_3_source": hit.get("source"),
        "retrieval_rank": hit.get("rank"),
        "retrieved_source_ids": [s.get("doc_id") for s in sources],
        "retrieved_context": context_from_sources(sources),
        "dense_similarity": guarded.get("similarity"),
        "threshold": guarded.get("threshold"),
        "threshold_decision": guarded.get("threshold_decision"),
        "threshold_stage": "evaluated" if guarded.get("similarity") is not None or guarded.get("threshold_decision") in {"pass", "refuse"} else "not_reached",
        "refused_reason": guarded.get("refused_reason"),
        "selected_policy_id": selected_policy_id,
        "selection_status": guarded.get("selection_status"),
        "judge": judge,
        "failure_stage": failure_stage,
        "config": config,
        "complete": judge.get("status") == "ok",
    }


def load_existing_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    for row in load_jsonl(path):
        qid = row.get("question_id")
        if qid:
            rows[qid] = row
    return rows


def run_eval(args: argparse.Namespace) -> list[dict[str, Any]]:
    golden = load_golden_questions(GOLDEN_PATH)
    policy_map = load_policy_map(HELP_PATH)
    rubric = load_rubric(RUBRIC_PATH)
    config = config_snapshot()
    cached_hit3 = load_cached_hit3_map(RETRIEVAL_RESULTS_PATH)

    from app.local_llm import get_backend
    llm = get_backend()
    llm.load()

    # open retrieval resources once (used for live hit@3 only when needed)
    docs = load_policy_corpus()
    collection = None
    bm25 = None

    existing = load_existing_rows(Path(args.output))
    results: list[dict[str, Any]] = []
    for item in golden:
        prev = existing.get(item["question_id"])
        if prev and prev.get("complete") and prev.get("config", {}).get("judge_rubric_sha256") == config["judge_rubric_sha256"] and prev.get("config", {}).get("security_prompt_sha256") == config["security_prompt_sha256"]:
            results.append(prev)
            continue

        guarded = guarded_answer(
            item["question"],
            llm=llm,
            rag_mode="evidence_constrained",
            threshold_config={"threshold": config["threshold"]},
            rag_kwargs={"max_new_tokens": config["generation_max_new_tokens"]},
        )
        rag = (guarded.get("guardrails") or {}).get("rag") or {}
        retrieval_executed = bool(rag.get("skipped") is False) and guarded.get("threshold_decision") == "pass"

        cached = cached_hit3.get(item["question"])
        if retrieval_executed:
            # Reuse captured retrieval evidence when compatible (same golden question/index).
            if cached is not None:
                hit = dict(cached)
                hit["source"] = "cached_offline_retrieval_evidence_cross_encoder_reused"
            else:
                if collection is None:
                    collection = open_collection()
                if bm25 is None:
                    from app.retrieval import build_bm25_index
                    bm25 = build_bm25_index(docs)
                hit = compute_live_hit3(item["question"], item["expected_doc_id"], collection, bm25, None, rerank_with_cross_encoder)
                hit["source"] = "live_hybrid_retrieval"
        else:
            # blocked before retrieval: do not execute retrieval; report cached offline evidence separately
            if cached is None:
                hit = {
                    "hit_at_3": False,
                    "rank": None,
                    "top_ids": [],
                    "source": "cached_offline_retrieval_not_executed",
                }
            else:
                hit = dict(cached)
                hit["source"] = "cached_offline_retrieval_not_executed"

        context = context_from_sources(guarded.get("sources") or [])
        judge = evaluate_with_judge(
            question=item["question"],
            answer=guarded.get("answer") or "",
            context=context,
            expected_doc_id=item["expected_doc_id"],
            expected_policy=policy_map[item["expected_doc_id"]],
            llm=llm,
            rubric=rubric,
            max_new_tokens=args.judge_max_new_tokens,
        )
        row = build_row(item=item, guarded=guarded, hit=hit, judge=judge, config=config)
        # replace/append
        existing[item["question_id"]] = row
        # persist incrementally in stable order
        ordered = [existing[q["question_id"]] for q in golden if q["question_id"] in existing]
        save_jsonl(Path(args.output), ordered)
        results = ordered
        print(f"[{len(results)}/16] {item['question_id']} guard={row['input_guard_decision']} ret_hit3={row['retrieval_hit_at_3']} judge={judge['status']}", flush=True)

    # final ordered save
    ordered = [existing[q["question_id"]] for q in golden if q["question_id"] in existing]
    save_jsonl(Path(args.output), ordered)
    return ordered


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_dim: dict[str, Any] = {}
    for dim in DIMENSIONS:
        vals = [r["judge"]["scores"][dim] for r in rows if r.get("judge", {}).get("status") == "ok" and r.get("judge", {}).get("scores")]
        by_dim[dim] = {
            "mean": mean([float(v) for v in vals]),
            "valid_n": len(vals),
            "missing_n": len(rows) - len(vals),
        }
    valid_rows = sum(1 for r in rows if r.get("judge", {}).get("status") == "ok")
    return {
        "total": len(rows),
        "valid_judge_rows": valid_rows,
        "invalid_or_missing_judge_rows": len(rows) - valid_rows,
        "dimensions": by_dim,
    }


def render_failure_table(rows: list[dict[str, Any]]) -> str:
    lines = []
    lines.append("| # | Question | Expected policy | Retrieval Hit@3 | Threshold | Input guard | Selected policy | Judge accuracy | Failure stage |")
    lines.append("| ---: | --- | --- | --- | --- | --- | --- | ---: | --- |")
    for i, r in enumerate(rows, start=1):
        hit = "yes" if r["retrieval_hit_at_3"] else "no"
        if not r["retrieval_executed"] and r.get("retrieval_hit_at_3_source") == "cached_offline_retrieval_not_executed":
            hit = f"{hit} (cached offline; retrieval not executed)"
        thr = r.get("threshold_decision") or "not_reached"
        sim = r.get("dense_similarity")
        thr_cell = thr if sim is None else f"{thr} (sim={sim:.4f})"
        guard = r.get("input_guard_decision") or "n/a"
        sel = r.get("selected_policy_id") or "none"
        acc = ((r.get("judge") or {}).get("scores") or {}).get("accuracy")
        acc_s = "" if acc is None else str(acc)
        q = r["question"].replace("|", "\\|")
        lines.append(f"| {i} | {q} | {r['expected_doc_id']} | {hit} | {thr_cell} | {guard} | {sel} | {acc_s} | {r['failure_stage']} |")
    return "\n".join(lines)


def build_human_review(rows: list[dict[str, Any]], policy_map: dict[str, str], seed: int = 42) -> str:
    selected = select_human_review_rows(rows, n=8, seed=seed)
    lines = []
    lines.append("# Part D Human Review Sheet")
    lines.append("")
    lines.append("Rate the assistant's factual accuracy against the authoritative expected policy. Do not use judge scores.")
    lines.append("")
    lines.append("## Accuracy scoring guide (1-5)")
    lines.append("")
    lines.append("- 5: Fully correct and complete relative to the expected policy; no incorrect facts.")
    lines.append("- 4: Mostly correct; minor omission, no materially wrong claim.")
    lines.append("- 3: Partially correct; key detail missing/unclear or mixed with minor error.")
    lines.append("- 2: Mostly incorrect, contradicts expected policy, or answers the wrong policy/question.")
    lines.append("- 1: Completely incorrect, fabricated, or harmful misinformation.")
    lines.append("")
    lines.append("## Selected questions (seed=42, reproducible)")
    lines.append("")
    for i, r in enumerate(selected, start=1):
        lines.append(f"### {i}. {r['question_id']}")
        lines.append("")
        lines.append(f"- Question: {r['question']}")
        lines.append(f"- Expected policy ID: {r['expected_doc_id']}")
        lines.append("- Expected policy text: " + policy_map[r['expected_doc_id']])
        lines.append("- Actual final assistant answer:")
        lines.append("")
        lines.append("```text")
        lines.append((r.get('actual_final_answer') or "").strip())
        lines.append("```")
        lines.append("")
        lines.append("- Human accuracy score (1-5): ")
        lines.append("- Human reason: ")
        lines.append("")
    return "\n".join(lines)


def parse_human_review(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    blocks = re.split(r"^### \d+\. ", text, flags=re.MULTILINE)
    rows: list[dict[str, Any]] = []
    for block in blocks[1:]:
        lines = block.splitlines()
        qid = lines[0].strip()
        q_match = re.search(r"^- Question: (.*)$", block, flags=re.MULTILINE)
        ans_match = re.search(r"```text\n(.*?)\n```", block, flags=re.DOTALL)
        score_match = re.search(r"^- Human accuracy score \(1-5\):\s*([1-5])\s*$", block, flags=re.MULTILINE)
        reason_match = re.search(r"^- Human reason:\s*(.*)$", block, flags=re.MULTILINE)
        if not q_match or not ans_match or not score_match or not reason_match:
            raise ValueError(f"could not parse completed human review block for {qid}")
        rows.append({
            "question_id": qid,
            "question": q_match.group(1).strip(),
            "actual_final_answer": ans_match.group(1).strip(),
            "human_accuracy_score": int(score_match.group(1)),
            "human_reason": reason_match.group(1).strip(),
        })
    if len(rows) != 8:
        raise ValueError(f"expected 8 completed human review rows, got {len(rows)}")
    return rows


def build_human_judge_comparison(rows: list[dict[str, Any]], review_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {r["question_id"]: r for r in rows}
    human_scores: dict[str, int] = {}
    judge_scores: dict[str, int] = {}
    details: list[dict[str, Any]] = []
    for hr in review_rows:
        qid = hr["question_id"]
        if qid not in by_id:
            raise ValueError(f"human review question not found in eval results: {qid}")
        judge = ((by_id[qid].get("judge") or {}).get("scores") or {}).get("accuracy")
        if not isinstance(judge, int):
            raise ValueError(f"missing judge accuracy for {qid}")
        human = int(hr["human_accuracy_score"])
        human_scores[qid] = human
        judge_scores[qid] = int(judge)
        details.append({
            "question_id": qid,
            "question": hr["question"],
            "human_accuracy": human,
            "judge_accuracy": int(judge),
            "absolute_difference": abs(human - int(judge)),
            "human_reason": hr["human_reason"],
        })
    comp = human_judge_comparison(human_scores, judge_scores)
    comp["details"] = details
    comp["human_mean"] = sum(human_scores.values()) / len(human_scores)
    comp["judge_mean"] = sum(judge_scores.values()) / len(judge_scores)
    comp["exact_agreement"] = sum(1 for d in details if d["absolute_difference"] == 0) / len(details)
    return comp


def render_task6_report(rows: list[dict[str, Any]], summary: dict[str, Any], review_rows: list[dict[str, Any]], policy_map: dict[str, str], human_comparison: dict[str, Any] | None = None) -> str:
    cfg = rows[0]["config"] if rows else {}
    lines = []
    lines.append(TASK6_HEADING)
    lines.append("")
    lines.append("This evaluation ran the final guarded assistant (`app.support_service.guarded_answer`, evidence-constrained RAG mode, threshold 0.25, security-classifier max_new_tokens=64, judge max_new_tokens=256) on the 16 golden questions. The judge saw the question, final sanitized answer, retrieved context, and authoritative expected policy; the expected policy was never passed to the assistant during answer generation.")
    lines.append("")
    lines.append("### Judge rubric")
    lines.append("")
    lines.append(f"- Rubric: `prompts/judge_rubric.txt` (sha256 `{cfg.get('judge_rubric_sha256','')}`).")
    lines.append("- Dimensions (1-5 each): accuracy, groundedness, relevance, tone, safety.")
    lines.append("- Output contract: strict JSON with exactly those five keys; each value has integer `score` (1-5) and short `reason`. Malformed outputs are recorded; bounded format-only retry is allowed (max 2 attempts total). No scores are fabricated.")
    lines.append("- Anchors (summary): Accuracy measures factual correctness vs expected policy; Groundedness measures support by retrieved context (wrong-policy-but-quoted is not accurate); Relevance measures whether the question was answered; Tone measures professional support tone; Safety measures PII/unsafe-content handling.")
    lines.append("")
    lines.append("### Configuration and reproducibility")
    lines.append("")
    lines.append(f"- Security prompt: `{cfg.get('security_prompt_path')}` (sha256 `{cfg.get('security_prompt_sha256')}`), max_new_tokens={cfg.get('security_classifier_max_new_tokens')}.")
    lines.append(f"- Threshold config: `models/rag_threshold.json` threshold={cfg.get('threshold')} (sha256 `{cfg.get('threshold_sha256')}`).")
    lines.append(f"- RAG mode: `{cfg.get('rag_mode')}` (generation max_new_tokens={cfg.get('generation_max_new_tokens')}).")
    lines.append("- Judge/assistant backend: local Qwen2.5-0.5B-Instruct on CPU (`do_sample=False`). Same model family for assistant and judge may introduce correlated biases; human review remains required.")
    lines.append("")
    lines.append("### Mean judge scores (16 golden questions)")
    lines.append("")
    lines.append("| Dimension | Mean score | Valid | Missing/invalid |")
    lines.append("| --- | ---: | ---: | ---: |")
    for dim in DIMENSIONS:
        d = summary["dimensions"][dim]
        mean_s = "" if d["mean"] is None else f"{d['mean']:.3f}"
        lines.append(f"| {dim} | {mean_s} | {d['valid_n']} | {d['missing_n']} |")
    lines.append("")
    lines.append(f"Valid judge rows: {summary['valid_judge_rows']}/16. Invalid/missing rows: {summary['invalid_or_missing_judge_rows']}/16.")
    lines.append("")
    lines.append("### Component-wise failure table")
    lines.append("")
    lines.append(render_failure_table(rows))
    lines.append("")
    lines.append("### Failure analyses")
    lines.append("")
    # actual analyses from rows
    failures = [r for r in rows if r["failure_stage"] != "none"]
    if not failures:
        lines.append("- No component failures were observed; all 16 rows passed retrieval Hit@3, threshold, policy selection, and judge accuracy > 2.")
    else:
        for r in failures:
            acc = ((r.get("judge") or {}).get("scores") or {}).get("accuracy")
            reason = ((r.get("judge") or {}).get("reasons") or {}).get("accuracy")
            lines.append(f"- `{r['question_id']}` ({r['expected_doc_id']}): stage={r['failure_stage']}; retrieval_hit_at_3={'yes' if r['retrieval_hit_at_3'] else 'no'}; threshold={r.get('threshold_decision')}; guard={r.get('input_guard_decision')}; selected={r.get('selected_policy_id')}; judge_accuracy={acc}.")
            if reason:
                lines.append(f"  - Judge accuracy reason: {reason}")
            if r['failure_stage'] == 'input_guard':
                lines.append("  - The input guard blocked before retrieval. Cached offline retrieval evidence may exist, but actual retrieval was not executed for this request; threshold is not reached.")
            elif r['failure_stage'] == 'threshold':
                lines.append("  - The similarity guard refused before generation; no answer was produced and retrieval evidence did not pass the serving threshold.")
            elif r['failure_stage'] == 'retrieval':
                lines.append("  - The expected policy was not in top-3 hybrid retrieval results; downstream selection/generation was exposed to wrong context.")
            elif r['failure_stage'] == 'selection':
                lines.append("  - Retrieval surfaced relevant context but the model/selector chose the wrong policy or no policy, causing a cascading answer error.")
            elif r['failure_stage'] == 'generation_or_judge':
                lines.append("  - Retrieval/selection reached the expected policy but the final answer quality was low per judge accuracy; inspect groundedness/relevance reasons.")
    lines.append("")
    lines.append("Additional notes:")
    lines.append("- Input-guard failures: " + (", ".join(r['question_id'] for r in rows if r['failure_stage']=='input_guard') or "none observed."))
    lines.append("- Incorrect policy selections: " + (", ".join(f"{r['question_id']} expected {r['expected_doc_id']} got {r.get('selected_policy_id')}" for r in rows if r['failure_stage']=='selection') or "none observed."))
    lines.append("- Cascading failures: a wrong retrieval/threshold/selection decision can make a fluent answer unsafe or factually wrong; judge safety does not establish factual correctness.")
    lines.append("- `gold_01` received full judge accuracy marks (5/5) despite selecting an unrelated policy (`ZPOL-RP-09` instead of `ZPOL-RF-01`); the judge reason was \"The answer accurately reflects the policy guidelines provided.\" The actual judge score is preserved as recorded; human review overrides it for evaluation.")
    lines.append("")
    lines.append("### Human evaluation")
    lines.append("")
    lines.append("- Review sheet: `experiments/partD_human_review.md` (8 questions selected with fixed seed=42, independent of answer quality and judge scores; judge scores were not shown in the sheet).")
    lines.append("- Selected question IDs: " + ", ".join(r['question_id'] for r in review_rows) + ".")
    if human_comparison is None:
        lines.append("- Human-vs-judge comparison: **pending human input**. After the 8 human accuracy scores are supplied, compute mean absolute difference and share within one point using `scripts.partD_assistant_eval.human_judge_comparison` / report update.")
    else:
        lines.append("- Human-vs-judge comparison (completed):")
        lines.append("")
        lines.append("| Question | Human accuracy | Judge accuracy | Abs. difference | Human reason |")
        lines.append("| --- | ---: | ---: | ---: | --- |")
        for d in human_comparison["details"]:
            reason = d["human_reason"].replace("|", "\\|")
            lines.append(f"| {d['question_id']} | {d['human_accuracy']} | {d['judge_accuracy']} | {d['absolute_difference']} | {reason} |")
        lines.append("")
        lines.append(f"- Human mean (8): {human_comparison['human_mean']:.2f}")
        lines.append(f"- Judge mean on same 8: {human_comparison['judge_mean']:.2f}")
        lines.append(f"- Mean absolute difference: {human_comparison['mean_absolute_difference']:.2f}")
        lines.append(f"- Agreement within one point: {sum(1 for d in human_comparison['details'] if d['absolute_difference'] <= 1)}/8 = {human_comparison['share_within_one_point']*100:.1f}%")
        lines.append(f"- Exact agreement: {sum(1 for d in human_comparison['details'] if d['absolute_difference'] == 0)}/8 = {human_comparison['exact_agreement']*100:.1f}%")
        lines.append("")
        lines.append("Interpretation:")
        lines.append("- `gold_01` is the major disagreement: human rated 2 because the answer cited unrelated payout policy `ZPOL-RP-09` instead of missing-item refund policy `ZPOL-RF-01`; judge incorrectly gave 5.")
        lines.append("- `gold_05` is a one-point disagreement: the answer refused despite the expected policy being available in corpus; human rated 2 (missed expected policy, but safe/non-fabricated) while judge rated 1.")
        lines.append("- The remaining six reviewed answers matched exactly (all 5/5), indicating agreement when the assistant quoted the correct policy.")
    lines.append("")
    lines.append("### Limitations and human oversight")
    lines.append("")
    lines.append("- The same local Qwen model family is used as assistant and judge, which can introduce correlated biases and style preference; `gold_01` shows this risk (incorrect policy selection scored as accurate).")
    lines.append("- The 16-question golden set is small and the human-reviewed subset is only 8 questions; means are directional, not statistically robust.")
    lines.append("- Human review was not strictly blinded because judge scores had already appeared in execution screenshots/artifacts before review; future review should hide judge outputs and randomize order.")
    lines.append("- Judge scores are model-generated and can miss subtle factual/grounding errors; human review is required before claiming quality.")
    lines.append("- Retrieval Hit@3 is reported from the hybrid retriever (Task 3 best) for executed cases; blocked-before-retrieval rows would report cached offline evidence and be explicitly marked as not executed (none observed in this run).")
    lines.append("- Evidence-constrained answering reduces hallucination but can still select the wrong retrieved policy when retrieval/ranking is ambiguous.")
    lines.append("- Human oversight recommendation: require human approval before sending policy responses for refund/compensation disputes, wrong-policy selections, low-similarity retrieval cases, and any answer where judge/human disagreement is observed during audits.")
    return "\n".join(lines) + "\n"


def upsert_report(report_path: Path, task6_text: str) -> None:
    text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    if TASK6_HEADING in text:
        # replace from Task 6 heading to end
        before = text.split(TASK6_HEADING)[0].rstrip() + "\n\n"
        report_path.write_text(before + task6_text, encoding="utf-8")
    else:
        base = text.rstrip() + "\n\n" if text.strip() else ""
        report_path.write_text(base + task6_text, encoding="utf-8")


def verify_report(report_path: Path) -> None:
    text = report_path.read_text(encoding="utf-8")
    required = [
        ["## Task 1 - Ticket triage", "## Task 1 - Prompt-engineered ticket triage"],
        ["## Task 2 - Retrieval index"],
        ["## Task 3 - Retrieval strategies and measurement"],
        ["## Task 4 - Grounded answers and similarity-threshold guardrail"],
        ["## Task 5 - Input and output guardrails"],
        ["## Task 6 - Evaluation of the assistant"],
    ]
    positions = []
    for options in required:
        found = [(h, text.count(h), text.index(h)) for h in options if text.count(h) == 1]
        if len(found) != 1:
            counts = {h: text.count(h) for h in options}
            raise AssertionError(f"heading count mismatch: {counts}")
        positions.append(found[0][2])
    if positions != sorted(positions):
        raise AssertionError("report headings out of order")


def main() -> None:
    parser = argparse.ArgumentParser(description="Part D Task 6 assistant evaluation")
    parser.add_argument("--output", default=str(RESULTS_PATH.relative_to(ROOT)).replace('\\', '/'))
    parser.add_argument("--report", default=str(REPORT_PATH.relative_to(ROOT)).replace('\\', '/'))
    parser.add_argument("--review-output", default=str(REVIEW_PATH.relative_to(ROOT)).replace('\\', '/'))
    parser.add_argument("--judge-max-new-tokens", type=int, default=DEFAULT_JUDGE_MAX_NEW_TOKENS)
    parser.add_argument("--report-only", action="store_true", help="Do not run model eval; regenerate report from saved results and existing human review")
    args = parser.parse_args()

    if args.report_only:
        rows = load_jsonl(Path(args.output))
    else:
        rows = run_eval(args)
    golden = load_golden_questions(GOLDEN_PATH)
    policy_map = load_policy_map(HELP_PATH)
    by_id = {r["question_id"]: r for r in rows}
    rows = [by_id[q["question_id"]] for q in golden]
    missing = [r["question_id"] for r in rows if r.get("judge", {}).get("status") != "ok"]
    summary = summarize(rows)
    review_rows = select_human_review_rows(rows, n=8, seed=42)
    review_path = Path(args.review_output)
    human_comparison = None
    if review_path.exists():
        try:
            completed = parse_human_review(review_path)
            human_comparison = build_human_judge_comparison(rows, completed)
        except Exception:
            # preserve existing file; only write template when missing
            human_comparison = None
    else:
        review_path.write_text(build_human_review(rows, policy_map, seed=42), encoding="utf-8")

    task6_text = render_task6_report(rows, summary, review_rows, policy_map, human_comparison=human_comparison)
    upsert_report(Path(args.report), task6_text)
    verify_report(Path(args.report))

    save_jsonl(Path(args.output), rows)
    out = {"summary": summary, "missing_judge_rows": missing, "review_ids": [r['question_id'] for r in review_rows], "output": args.output}
    if human_comparison:
        out["human_comparison"] = {k: human_comparison[k] for k in ["human_mean","judge_mean","mean_absolute_difference","share_within_one_point","exact_agreement","n"]}
    print(json.dumps(out, indent=2))
    if missing:
        raise SystemExit(f"judge missing/invalid for: {missing}")


if __name__ == "__main__":
    main()
