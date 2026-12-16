from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.retrieval import (
    BM25_B,
    BM25_K1,
    CHROMA_PATH,
    COLLECTION_NAME,
    CROSS_ENCODER_MODEL,
    EMBED_MODEL_NAME,
    RETRIEVE_TOP_K,
    RRF_K,
    bm25_search,
    build_bm25_index,
    cross_encoder_revision,
    dense_search,
    load_policy_corpus,
    model_revision,
    open_collection,
    reciprocal_rank_fusion,
    rerank_with_cross_encoder,
    tokenize,
)

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
RESULTS_PATH = ROOT / "experiments" / "partD_retrieval_results.json"
REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
TASK3_HEADING = "## Task 3 - Retrieval strategies and measurement"
RETRIEVER_KEYS = ["dense", "bm25", "hybrid", "cross_encoder"]
RETRIEVER_LABELS = {
    "dense": "Dense (cosine)",
    "bm25": "BM25",
    "hybrid": "Hybrid (RRF k=60)",
    "cross_encoder": "Cross-encoder rerank",
}
HIT_K = 3


def load_golden() -> list[dict[str, str]]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def first_rank(rows: list[dict[str, Any]], expected_doc_id: str) -> int | None:
    for idx, row in enumerate(rows, start=1):
        if row["doc_id"] == expected_doc_id:
            return idx
    return None


def evaluate_question(question: str, expected: str, collection, bm25, docs) -> dict[str, Any]:
    dense_rows = dense_search(question, collection, top_k=RETRIEVE_TOP_K)
    bm25_rows = bm25_search(question, bm25, docs, top_k=RETRIEVE_TOP_K)
    hybrid_rows = reciprocal_rank_fusion(dense_rows, bm25_rows, k=RRF_K, top_k=RETRIEVE_TOP_K)

    cross_rows: list[dict[str, Any]]
    cross_error = None
    try:
        cross_rows = rerank_with_cross_encoder(question, hybrid_rows, batch_size=8)
    except Exception as exc:  # pragma: no cover - documented fallback path
        cross_error = f"{type(exc).__name__}: {exc}"
        cross_rows = []
        for idx, row in enumerate(hybrid_rows, start=1):
            fallback = dict(row)
            fallback["cross_encoder_score"] = None
            fallback["rerank_rank"] = idx
            cross_rows.append(fallback)

    retrievers = {
        "dense": {
            "rank": first_rank(dense_rows, expected),
            "top10_ids": [r["doc_id"] for r in dense_rows],
            "rows": [{k: r.get(k) for k in ("doc_id", "similarity", "dense_rank")} for r in dense_rows],
        },
        "bm25": {
            "rank": first_rank(bm25_rows, expected),
            "top10_ids": [r["doc_id"] for r in bm25_rows],
            "rows": [{k: r.get(k) for k in ("doc_id", "bm25_score", "bm25_rank")} for r in bm25_rows],
        },
        "hybrid": {
            "rank": first_rank(hybrid_rows, expected),
            "top10_ids": [r["doc_id"] for r in hybrid_rows],
            "rows": [{
                "doc_id": r["doc_id"],
                "rrf_score": r["rrf_score"],
                "hybrid_rank": r["hybrid_rank"],
                "dense_rank": r["dense_rank"],
                "bm25_rank": r["bm25_rank"],
            } for r in hybrid_rows],
        },
        "cross_encoder": {
            "rank": first_rank(cross_rows, expected),
            "top10_ids": [r["doc_id"] for r in cross_rows],
            "rows": [{
                "doc_id": r["doc_id"],
                "cross_encoder_score": r.get("cross_encoder_score"),
                "rerank_rank": r.get("rerank_rank"),
                "hybrid_rank": r.get("hybrid_rank"),
            } for r in cross_rows],
        },
    }
    return {
        "question": question,
        "expected_doc_id": expected,
        "retrievers": retrievers,
        "cross_encoder_error": cross_error,
    }


def compute_metrics(questions: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    n = len(questions)
    for key in RETRIEVER_KEYS:
        ranks = [q["retrievers"][key]["rank"] for q in questions]
        hits = sum(1 for r in ranks if r is not None)
        misses = n - hits
        hit_at_k = sum(1 for r in ranks if r is not None and r <= HIT_K)
        reciprocal = sum((1.0 / r) if r is not None else 0.0 for r in ranks)
        metrics[key] = {
            "questions": n,
            "hits": hits,
            "misses": misses,
            "hit_at_3_count": hit_at_k,
            "hit_rate_at_3": hit_at_k / n,
            "mrr": reciprocal / n,
            "ranks": ranks,
        }
    return metrics


def select_best(metrics: dict[str, Any]) -> dict[str, Any]:
    # highest Hit Rate@3, then highest MRR, then prefer simpler retriever
    simplicity = {"dense": 0, "bm25": 1, "hybrid": 2, "cross_encoder": 3}
    ranked = sorted(
        RETRIEVER_KEYS,
        key=lambda k: (-metrics[k]["hit_rate_at_3"], -metrics[k]["mrr"], simplicity[k]),
    )
    best = ranked[0]
    return {
        "retriever": best,
        "label": RETRIEVER_LABELS[best],
        "hit_rate_at_3": metrics[best]["hit_rate_at_3"],
        "mrr": metrics[best]["mrr"],
        "tie_break_order": ranked,
        "rule": "highest Hit Rate@3, then highest MRR, then simpler retriever",
    }


def analyse_failures(questions: list[dict[str, Any]], docs) -> list[dict[str, Any]]:
    doc_text = {d.doc_id: d.text for d in docs}
    candidates = []
    for q in questions:
        ranks = {k: q["retrievers"][k]["rank"] for k in RETRIEVER_KEYS}
        worst = max([r for r in ranks.values() if r is not None], default=0)
        has_miss = any(r is None for r in ranks.values())
        outside_top3 = any(r is None or r > HIT_K for r in ranks.values())
        if outside_top3:
            candidates.append((has_miss, worst if not has_miss else 999, q))

    # lowest ranked questions first, misses ahead of merely low ranks
    candidates.sort(key=lambda t: (-t[0], -t[1]))
    analyses = []
    for _, _, q in candidates[:2]:
        expected = q["expected_doc_id"]
        ranks = {k: q["retrievers"][k]["rank"] for k in RETRIEVER_KEYS}
        fixes = [k for k in RETRIEVER_KEYS if ranks[k] is not None and ranks[k] <= HIT_K]
        q_tokens = set(tokenize(q["question"]))
        exp_tokens = set(tokenize(doc_text[expected]))
        shared = sorted(q_tokens & exp_tokens)
        missing_terms = sorted({t for t in ("zpol", "gc", "04", "zf", "330") if t in q_tokens and t not in exp_tokens})

        dense_ids = q["retrievers"]["dense"]["top10_ids"]
        bm25_ids = q["retrievers"]["bm25"]["top10_ids"]
        top_dense = dense_ids[0] if dense_ids else "none"
        top_bm25 = bm25_ids[0] if bm25_ids else "none"

        if fixes:
            fixed_by = ", ".join(RETRIEVER_LABELS[f] for f in fixes)
            cause = "vocabulary mismatch" if not shared else "weak exact-term overlap"
            remedy = f"{fixed_by} places the expected policy in the top 3."
        else:
            fixed_by = "no retriever"
            cause = "missing exact term / vocabulary mismatch"
            remedy = "a query rewrite or synonym/alias list would be required; none of the four retrievers fixes this question."

        analyses.append({
            "question": q["question"],
            "expected_doc_id": expected,
            "expected_text": doc_text[expected],
            "ranks": ranks,
            "shared_tokens": shared,
            "quoted_terms_not_in_policy": missing_terms,
            "top_dense_doc": top_dense,
            "top_bm25_doc": top_bm25,
            "fixed_by": fixes,
            "cause": cause,
            "remedy": remedy,
        })
    return analyses


def render_report(results: dict[str, Any]) -> str:
    cfg = results["config"]
    metrics = results["metrics"]
    questions = results["questions"]
    analyses = results["failure_analyses"]
    ce = results["cross_encoder"]

    lines: list[str] = []
    lines.append(TASK3_HEADING)
    lines.append("")
    lines.append("### Configuration")
    lines.append("")
    lines.append(f"- Corpus: **{cfg['corpus_docs']}** policy documents; every retriever indexes the exact string `<doc_id>: <text>`.")
    lines.append(f"- Candidates per retriever: top **{cfg['retrieve_top_k']}**; all ranks are one-based.")
    lines.append(f"- Dense: `{cfg['embed_model']}` (revision `{cfg['embed_revision']}`), normalized embeddings, Chroma cosine collection `{cfg['collection']}`; actual cosine similarities retained separately from other scores.")
    lines.append(f"- BM25: `rank-bm25` BM25Okapi with k1={cfg['bm25_k1']}, b={cfg['bm25_b']}; tokenizer `re.findall(r\"[a-z0-9]+\", text.lower())`; only strictly positive scores are returned.")
    lines.append(f"- Hybrid: reciprocal rank fusion of the dense and BM25 top-10 with k={cfg['rrf_k']}: `score = 1/(k + dense_rank) + 1/(k + bm25_rank)`; absent documents contribute zero; ties broken by `doc_id`.")
    lines.append(f"- Cross-encoder: `{cfg['cross_encoder_model']}` (revision `{cfg['cross_encoder_revision']}`), CPU, lazy inference-only, batch size {cfg['cross_encoder_batch_size']}; it reorders only the hybrid top-10 and preserves candidate membership.")
    if ce["status"] == "real":
        lines.append(f"- Cross-encoder status: **real inference** ({ce['scored_pairs']} query/candidate pairs scored on CPU).")
    else:
        lines.append(f"- Cross-encoder status: **fallback** - {ce['blocker']}. Row (d) is therefore identical to row (c) as the assignment permits, and this is reported explicitly rather than silently substituted.")
    lines.append("")
    lines.append("### Rank of the expected policy (top-10, one-based; `miss` if absent)")
    lines.append("")
    lines.append("| # | Question | Expected | Dense | BM25 | Hybrid | Cross-encoder |")
    lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
    for i, q in enumerate(questions, start=1):
        def fmt(key: str) -> str:
            r = q["retrievers"][key]["rank"]
            return "miss" if r is None else str(r)
        question = q["question"].replace("|", "\\|")
        lines.append(f"| {i} | {question} | {q['expected_doc_id']} | {fmt('dense')} | {fmt('bm25')} | {fmt('hybrid')} | {fmt('cross_encoder')} |")
    lines.append("")
    hit_rate = {k: metrics[k]["hit_rate_at_3"] for k in RETRIEVER_KEYS}
    mrr = {k: metrics[k]["mrr"] for k in RETRIEVER_KEYS}
    line_checks = []
    for key in ("dense", "bm25", "hybrid"):
        y = sum(1 for q in questions if q["retrievers"][key]["rank"] is not None and q["retrievers"][key]["rank"] <= HIT_K)
        r = sum((1.0 / q["retrievers"][key]["rank"]) if q["retrievers"][key]["rank"] is not None else 0.0 for q in questions)
        line_checks.append(f"{key}: hit@3={y}/16, reciprocal-sum={r:.6f}")
    lines.append("### Metrics (all 16 questions; misses contribute zero to MRR)")
    lines.append("")
    lines.append("| Retriever | Hit@3 | Hit Rate@3 | MRR | Hits (in top 10) | Misses |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for key in RETRIEVER_KEYS:
        m = metrics[key]
        lines.append(f"| {RETRIEVER_LABELS[key]} | {m['hit_at_3_count']}/16 | {m['hit_rate_at_3']:.6f} | {m['mrr']:.6f} | {m['hits']} | {m['misses']} |")
    lines.append("")
    lines.append("Numerical consistency from the rank table: " + "; ".join(line_checks) + ".")
    lines.append("")
    lines.append("### Failure analyses")
    lines.append("")
    for i, a in enumerate(analyses, start=1):
        ranks_str = ", ".join(f"{k}={('miss' if v is None else v)}" for k, v in a["ranks"].items())
        lines.append(f"**Failure {i}: {a['question']}** (expected `{a['expected_doc_id']}`)")
        lines.append("")
        lines.append(f"- Ranks: {ranks_str}. Expected policy text: \"{a['expected_text']}\".")
        lines.append(f"- Shared query/policy tokens: {a['shared_tokens'] or 'none'}; quoted terms absent from the policy: {a['quoted_terms_not_in_policy'] or 'none'}.")
        lines.append(f"- Cause: {a['cause']}; top dense result `{a['top_dense_doc']}`, top BM25 result `{a['top_bm25_doc']}`.")
        lines.append(f"- Outcome: {a['remedy']}")
        lines.append("")
    lines.append("### Selected retriever")
    lines.append("")
    sel = results["selected_retriever"]
    lines.append(f"- **{sel['label']}** was selected using the stated rule ({sel['rule']}): Hit Rate@3 = {sel['hit_rate_at_3']:.6f}, MRR = {sel['mrr']:.6f}.")
    lines.append(f"- Selection order after scoring: {', '.join(sel['tie_break_order'])}.")
    lines.append("- Limitations: the golden set is small (16 questions) and heavily lexical for the quoted-ID questions, so BM25-friendly exact matches inflate its rank; the corpus is 18 short policies without hard negatives; dense MiniLM similarities and cross-encoder logits are not calibrated to each other. These numbers are a retrieval sanity check, not a production ranking estimate.")
    lines.append("")
    lines.append("### Persisted results")
    lines.append("")
    lines.append("- Full rankings, per-retriever scores, model revisions, configuration and metrics: `experiments/partD_retrieval_results.json` (later tasks reuse this instead of re-running evaluation).")
    lines.append("")
    return "\n".join(lines)


def upsert_task3(report_path: Path, section: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    if TASK3_HEADING in text:
        start = text.index(TASK3_HEADING)
        rest = text[start + len(TASK3_HEADING):]
        next_idx = None
        for marker in ["\n## Task 4", "\n## Task 5", "\n## Task 6"]:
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
    for heading in ["## Task 1 - Prompt-engineered ticket triage", "## Task 2 - Retrieval index", TASK3_HEADING]:
        if text.count(heading) != 1:
            raise ValueError(f"heading must appear exactly once: {heading}")
    if not (text.index("## Task 1 - Prompt-engineered ticket triage") < text.index("## Task 2 - Retrieval index") < text.index(TASK3_HEADING)):
        raise ValueError("task headings out of order")
    for marker in ["### Configuration", "### Rank of the expected policy", "### Metrics", "### Failure analyses", "### Selected retriever"]:
        if marker not in text:
            raise ValueError(f"report missing: {marker}")


def main() -> None:
    docs = load_policy_corpus()
    golden = load_golden()
    assert len(golden) == 16, f"expected 16 golden questions, got {len(golden)}"

    embed_rev = model_revision(EMBED_MODEL_NAME)
    ce_rev = cross_encoder_revision(CROSS_ENCODER_MODEL)
    collection = open_collection(CHROMA_PATH, COLLECTION_NAME)
    bm25 = build_bm25_index(docs)

    questions = []
    ce_status = "real"
    ce_blocker = None
    for item in golden:
        result = evaluate_question(item["question"], item["expected_doc_id"], collection, bm25, docs)
        if result["cross_encoder_error"]:
            ce_status = "fallback"
            ce_blocker = result["cross_encoder_error"]
        questions.append(result)

    metrics = compute_metrics(questions)
    selected = select_best(metrics)
    analyses = analyse_failures(questions, docs)

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "corpus_docs": len(docs),
            "index_string": "<doc_id>: <text>",
            "retrieve_top_k": RETRIEVE_TOP_K,
            "embed_model": EMBED_MODEL_NAME,
            "embed_revision": embed_rev,
            "collection": COLLECTION_NAME,
            "bm25_library": "rank-bm25 BM25Okapi",
            "bm25_k1": BM25_K1,
            "bm25_b": BM25_B,
            "tokenizer": "re.findall(r\"[a-z0-9]+\", text.lower())",
            "rrf_k": RRF_K,
            "cross_encoder_model": CROSS_ENCODER_MODEL,
            "cross_encoder_revision": ce_rev,
            "cross_encoder_batch_size": 8,
        },
        "cross_encoder": {
            "status": ce_status,
            "blocker": ce_blocker,
            "scored_pairs": sum(len(q["retrievers"]["cross_encoder"]["top10_ids"]) for q in questions) if ce_status == "real" else 0,
        },
        "questions": questions,
        "metrics": metrics,
        "selected_retriever": selected,
        "failure_analyses": analyses,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    section = render_report(results)
    upsert_task3(REPORT_PATH, section)
    verify_report(REPORT_PATH)

    print(f"golden_questions={len(questions)}")
    print(f"embed_revision={embed_rev}")
    print(f"cross_encoder_revision={ce_rev} status={ce_status}")
    for key in RETRIEVER_KEYS:
        m = metrics[key]
        print(f"{key}: hit@3={m['hit_at_3_count']}/16 hit_rate={m['hit_rate_at_3']:.6f} mrr={m['mrr']:.6f} hits={m['hits']} misses={m['misses']}")
    print(f"selected={selected['retriever']} ({selected['label']})")
    print(f"results_json={RESULTS_PATH}")
    print("report_verification=PASSED")


if __name__ == "__main__":
    main()
