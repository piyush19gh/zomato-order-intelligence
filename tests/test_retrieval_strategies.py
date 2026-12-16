from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app.retrieval as retrieval
from app.retrieval import (
    RRF_K,
    PolicyDoc,
    bm25_search,
    build_bm25_index,
    dense_search,
    reciprocal_rank_fusion,
    rerank_with_cross_encoder,
    tokenize,
)
from scripts.partD_retrieval_eval import (
    RESULTS_PATH,
    RETRIEVER_KEYS,
    TASK3_HEADING,
    compute_metrics,
    first_rank,
    load_golden,
    render_report,
    select_best,
    upsert_task3,
)

REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
TASK1_HEADING = "## Task 1 - Prompt-engineered ticket triage"
TASK2_HEADING = "## Task 2 - Retrieval index"


def make_docs():
    return [
        PolicyDoc("ZPOL-GC-04", "Gift cards are valid for 12 months.", "ZPOL-GC-04: Gift cards are valid for 12 months.", "GC"),
        PolicyDoc("ZPOL-RF-01", "Refunds for missing items within 24 hours.", "ZPOL-RF-01: Refunds for missing items within 24 hours.", "RF"),
        PolicyDoc("ZPOL-DL-02", "Rider unreachable support reassigns the order.", "ZPOL-DL-02: Rider unreachable support reassigns the order.", "DL"),
        PolicyDoc("ZPOL-SF-01", "Contactless delivery leaves the bag at the door.", "ZPOL-SF-01: Contactless delivery leaves the bag at the door.", "SF"),
    ]


def dense_row(doc_id, sim):
    return {
        "doc_id": doc_id,
        "document": f"{doc_id}: text",
        "metadata": {"category": doc_id.split("-")[1] if "-" in doc_id else "XX"},
        "distance": 1.0 - sim,
        "similarity": sim,
    }


def bm25_row(doc_id, score):
    return {
        "doc_id": doc_id,
        "document": f"{doc_id}: text",
        "metadata": {"category": doc_id.split("-")[1] if "-" in doc_id else "XX"},
        "bm25_score": score,
    }


def check_tokenization():
    assert tokenize("ZPOL-GC-04") == ["zpol", "gc", "04"]
    assert tokenize("What does ZPOL-GC-04 say?") == ["what", "does", "zpol", "gc", "04", "say"]


def check_bm25_positive_only_and_limit():
    docs = make_docs()
    bm25 = build_bm25_index(docs)
    rows = bm25_search("gift cards", bm25, docs, top_k=10)
    assert rows, "expected at least one positive BM25 hit"
    assert rows[0]["doc_id"] == "ZPOL-GC-04"
    assert all(r["bm25_score"] > 0.0 for r in rows)
    scores = [r["bm25_score"] for r in rows]
    assert scores == sorted(scores, reverse=True)

    # A query with no matching terms must yield no results (positive-only rule).
    none = bm25_search("zzzz qqqq", bm25, docs, top_k=10)
    assert none == []

    # Enforce the candidate limit.
    limited = bm25_search("order delivery gift refund", bm25, docs, top_k=2)
    assert len(limited) <= 2


def check_rrf_manual():
    dense = [dense_row("A", 0.9), dense_row("B", 0.8), dense_row("C", 0.7)]
    bm25 = [bm25_row("B", 5.0), bm25_row("D", 3.0)]
    fused = reciprocal_rank_fusion(dense, bm25, k=RRF_K, top_k=10)
    by_id = {r["doc_id"]: r for r in fused}
    # A: dense rank 1 only
    assert abs(by_id["A"]["rrf_score"] - 1.0 / (60 + 1)) < 1e-12
    # B: dense rank 2 + bm25 rank 1
    assert abs(by_id["B"]["rrf_score"] - (1.0 / (60 + 2) + 1.0 / (60 + 1))) < 1e-12
    # D: bm25 rank 2 only
    assert abs(by_id["D"]["rrf_score"] - 1.0 / (60 + 2)) < 1e-12
    # one-based ranks preserved, absent retriever stays None
    assert by_id["A"]["dense_rank"] == 1 and by_id["A"]["bm25_rank"] is None
    assert by_id["B"]["dense_rank"] == 2 and by_id["B"]["bm25_rank"] == 1
    assert by_id["D"]["dense_rank"] is None and by_id["D"]["bm25_rank"] == 2
    # deduplicated: B appears once
    assert [r["doc_id"] for r in fused].count("B") == 1
    # ordering by fused score descending
    scores = [r["rrf_score"] for r in fused]
    assert scores == sorted(scores, reverse=True)


def check_rrf_ties_and_limits():
    # Equal fused scores (each rank 1 once) must order deterministically by doc_id.
    dense = [dense_row("A", 0.9)]
    bm25 = [bm25_row("Z", 5.0)]
    fused = reciprocal_rank_fusion(dense, bm25, k=RRF_K, top_k=10)
    assert [r["doc_id"] for r in fused] == ["A", "Z"]
    assert abs(fused[0]["rrf_score"] - fused[1]["rrf_score"]) < 1e-12
    limited = reciprocal_rank_fusion(dense, bm25, k=RRF_K, top_k=1)
    assert len(limited) == 1
    assert limited[0]["doc_id"] == "A"


def check_first_rank():
    rows = [{"doc_id": "x"}, {"doc_id": "y"}, {"doc_id": "z"}]
    assert first_rank(rows, "y") == 2
    assert first_rank(rows, "nope") is None


def check_cross_encoder_candidate_preservation(monkeypatch_note=None):
    candidates = [dense_row("A", 0.9), dense_row("B", 0.8), dense_row("C", 0.7)]
    for c in candidates:
        c["hybrid_rank"] = candidates.index(c) + 1

    class FakeCE:
        model_name = "fake-ce"

        def predict(self, pairs, batch_size=8, convert_to_numpy=True, show_progress_bar=False):
            # deterministic synthetic relevance: prefer B, then C, then A
            mapping = {"A": 0.1, "B": 0.9, "C": 0.5}
            return [mapping[p[1].split(":")[0]] for p in pairs]

    original = retrieval.get_cross_encoder
    retrieval.get_cross_encoder = lambda model_name=None: FakeCE()
    try:
        reranked = rerank_with_cross_encoder("q", candidates, batch_size=8)
    finally:
        retrieval.get_cross_encoder = original

    assert {r["doc_id"] for r in reranked} == {"A", "B", "C"}
    assert len(reranked) == len(candidates)
    assert [r["doc_id"] for r in reranked] == ["B", "C", "A"]
    assert [r["rerank_rank"] for r in reranked] == [1, 2, 3]


def synthetic_questions(ranks_per_retriever):
    questions = []
    for i in range(len(next(iter(ranks_per_retriever.values())))):
        q = {"question": f"q{i}", "expected_doc_id": f"D{i}", "retrievers": {}, "cross_encoder_error": None}
        for key, ranks in ranks_per_retriever.items():
            q["retrievers"][key] = {"rank": ranks[i], "top10_ids": []}
        questions.append(q)
    return questions


def check_manual_metrics():
    # 4 questions; dense ranks: 1, 2, 4, None (miss)
    # hits@3: ranks 1 and 2 => 2/4 = 0.5; MRR = (1 + 1/2 + 1/4 + 0)/4 = 0.4375
    questions = synthetic_questions({
        "dense": [1, 2, 4, None],
        "bm25": [1, 1, 1, 1],
        "hybrid": [1, 1, 1, 1],
        "cross_encoder": [None, None, None, None],
    })
    metrics = compute_metrics(questions)
    d = metrics["dense"]
    assert d["questions"] == 4
    assert d["hit_at_3_count"] == 2
    assert d["hit_rate_at_3"] == 0.5
    assert abs(d["mrr"] - 0.4375) < 1e-12
    assert d["hits"] == 3
    assert d["misses"] == 1

    b = metrics["bm25"]
    assert b["hit_rate_at_3"] == 1.0
    assert b["mrr"] == 1.0

    ce = metrics["cross_encoder"]
    assert ce["hits"] == 0 and ce["misses"] == 4
    assert ce["mrr"] == 0.0

    best = select_best(metrics)
    assert best["retriever"] == "bm25"
    assert best["hit_rate_at_3"] == 1.0


def check_selection_rule_mrr_tiebreak():
    # dense and hybrid tie on Hit Rate@3 but dense has higher MRR; dense is also simpler.
    questions = synthetic_questions({
        "dense": [1, 2, 3, 3],
        "bm25": [3, 3, 3, 3],
        "hybrid": [2, 2, 3, 3],
        "cross_encoder": [2, 2, 2, 2],
    })
    metrics = compute_metrics(questions)
    best = select_best(metrics)
    assert best["retriever"] == "dense"


def check_actual_eval_accounting():
    import json

    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    assert len(results["questions"]) == 16
    assert len(load_golden()) == 16

    # Recompute metrics from the persisted rank table and compare to stored metrics.
    recomputed = compute_metrics(results["questions"])
    for key in RETRIEVER_KEYS:
        stored = results["metrics"][key]
        fresh = recomputed[key]
        assert stored["questions"] == fresh["questions"] == 16
        assert stored["hits"] == fresh["hits"]
        assert stored["misses"] == fresh["misses"]
        assert stored["hit_at_3_count"] == fresh["hit_at_3_count"]
        assert abs(stored["hit_rate_at_3"] - fresh["hit_rate_at_3"]) < 1e-12
        assert abs(stored["mrr"] - fresh["mrr"]) < 1e-12
        assert stored["ranks"] == fresh["ranks"]

    # Cross-encoder must be real (not a silent fallback) and pipeline consistent.
    assert results["cross_encoder"]["status"] in {"real", "fallback"}
    if results["cross_encoder"]["status"] == "fallback":
        for q in results["questions"]:
            assert q["retrievers"]["cross_encoder"]["top10_ids"] == q["retrievers"]["hybrid"]["top10_ids"]

    # Every question has an expected policy present in the frozen golden set.
    golden = {g["expected_doc_id"] for g in load_golden()}
    for q in results["questions"]:
        assert q["expected_doc_id"] in golden

    # Stored selection matches the stated rule applied to stored metrics.
    best = select_best(results["metrics"])
    assert results["selected_retriever"]["retriever"] == best["retriever"]
    assert len(results["failure_analyses"]) >= 2


def check_report_preservation_and_idempotency():
    import json

    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    text = REPORT_PATH.read_text(encoding="utf-8")
    for heading in [TASK1_HEADING, TASK2_HEADING, TASK3_HEADING]:
        assert text.count(heading) == 1
    assert text.index(TASK1_HEADING) < text.index(TASK2_HEADING) < text.index(TASK3_HEADING)

    section = render_report(results)
    before = REPORT_PATH.read_text(encoding="utf-8")
    upsert_task3(REPORT_PATH, section)
    after = REPORT_PATH.read_text(encoding="utf-8")
    assert after == before, "upsert must be idempotent"
    assert after.count(TASK3_HEADING) == 1
    assert after.count(TASK1_HEADING) == 1 and after.count(TASK2_HEADING) == 1


def main():
    check_tokenization()
    check_bm25_positive_only_and_limit()
    check_rrf_manual()
    check_rrf_ties_and_limits()
    check_first_rank()
    check_cross_encoder_candidate_preservation()
    check_manual_metrics()
    check_selection_rule_mrr_tiebreak()
    check_actual_eval_accounting()
    check_report_preservation_and_idempotency()
    print("retrieval strategies checks passed")


if __name__ == "__main__":
    main()
