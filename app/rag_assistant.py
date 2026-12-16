from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from app.retrieval import (
    RETRIEVE_TOP_K,
    RRF_K,
    bm25_search,
    build_bm25_index,
    dense_search,
    load_policy_corpus,
    open_collection,
    reciprocal_rank_fusion,
    rerank_with_cross_encoder,
)

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD_PATH = ROOT / "models" / "rag_threshold.json"
PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"
EVIDENCE_PROMPT_PATH = ROOT / "prompts" / "rag_answer_evidence.txt"

REFUSAL_TEXT = "I don't have information about that. Please contact support."
CONTEXT_TOP_K = 3
DEFAULT_MAX_NEW_TOKENS = 128
DEFAULT_EVIDENCE_MAX_NEW_TOKENS = 32

_ABSTENTION_PATTERNS = [
    r"i\s+do\s+not\s+know",
    r"i\s+don't\s+know",
    r"i\s+do\s+not\s+have\s+information",
    r"i\s+don't\s+have\s+information",
    r"i\s+do\s+not\s+have\s+access\s+to\s+(?:that\s+)?information",
    r"i\s+don't\s+have\s+access\s+to\s+(?:that\s+)?information",
    r"do\s+not\s+have\s+(?:that|this|any)\s+information",
    r"don't\s+have\s+(?:that|this|any)\s+information",
    r"not\s+(?:available|mentioned|provided|covered)\s+in\s+the\s+(?:context|polic)",
    r"is\s+not\s+in\s+the\s+context",
    r"cannot\s+(?:answer|help\s+with)\b",
    r"can't\s+(?:answer|help\s+with)\b",
    r"cannot\s+provide\s+an?\s+answer",
    r"can't\s+provide\s+an?\s+answer",
    r"unable\s+to\s+answer",
    r"no\s+information\s+(?:about|on|available)",
    r"(?:does|do)\s+not\s+contain\s+any\s+information",
    r"doesn't\s+contain\s+any\s+information",
    r"not\s+contain\s+information",
]
_ABSTENTION_RE = re.compile("|".join(_ABSTENTION_PATTERNS), re.IGNORECASE)
_POLICY_ID_RE = re.compile(r"\bZPOL-[A-Z]{2}-\d{2}\b")


def load_prompt_template(path: Path = PROMPT_PATH) -> str:
    return path.read_text(encoding="utf-8")


def load_threshold_config(path: Path = THRESHOLD_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"threshold config not found: {path}; run scripts/partD_rag_eval.py first")
    return json.loads(path.read_text(encoding="utf-8"))


def threshold_decision(similarity: float | None, threshold: float) -> str:
    """Refuse only when similarity is strictly below the threshold; equality passes."""
    if similarity is None:
        return "refuse"
    return "pass" if float(similarity) >= float(threshold) else "refuse"


def is_explicit_abstention(text: str) -> bool:
    if not text or not text.strip():
        return True
    return bool(_ABSTENTION_RE.search(text))


def normalize_generated_answer(text: str) -> tuple[str, bool]:
    """Return (final_answer, abstained). Explicit abstentions map to the exact refusal text."""
    if is_explicit_abstention(text):
        return REFUSAL_TEXT, True
    return text.strip(), False


def build_context(reranked_rows: list[dict[str, Any]], top_k: int = CONTEXT_TOP_K) -> list[dict[str, Any]]:
    sources = []
    for row in reranked_rows[:top_k]:
        sources.append({
            "doc_id": row["doc_id"],
            "indexed_text": row["document"],
            "category": (row.get("metadata") or {}).get("category"),
            "cross_encoder_score": row.get("cross_encoder_score"),
            "rerank_rank": row.get("rerank_rank"),
            "hybrid_rank": row.get("hybrid_rank"),
        })
    return sources


def render_prompt(question: str, sources: list[dict[str, Any]], template: str | None = None) -> str:
    template = template if template is not None else load_prompt_template()
    context = "\n\n".join(f"[{s['doc_id']}] {s['indexed_text']}" for s in sources)
    return template.replace("{context}", context).replace("{question}", question)


def parse_policy_selection(text: str, allowed_doc_ids: set[str]) -> tuple[str | None, str]:
    """Strictly validate a model policy selection.

    Returns (selected_doc_id_or_none, status) where status is one of:
    selected, abstained, invalid.
    Accepted forms: JSON object with exactly key "policy_id" whose value is an
    allowed retrieved policy ID or the literal "NONE" (case-insensitive).
    Any other output is invalid.
    """
    raw = (text or "").strip()
    if not raw:
        return None, "invalid"
    candidate = raw
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()
    try:
        obj = json.loads(candidate)
    except Exception:
        return None, "invalid"
    if not isinstance(obj, dict) or set(obj.keys()) != {"policy_id"}:
        return None, "invalid"
    value = obj["policy_id"]
    if not isinstance(value, str):
        return None, "invalid"
    value = value.strip()
    if value.upper() == "NONE":
        return None, "abstained"
    if value in allowed_doc_ids:
        return value, "selected"
    return None, "invalid"


def build_evidence_answer(doc_id: str, policy_text: str) -> str:
    """Construct a grounded answer from original policy text, preserving all facts."""
    return f"According to {doc_id}: {policy_text.strip()}"


def _refusal_result(
    question: str,
    similarity: float | None,
    threshold: float,
    decision: str,
    reason: str,
    generation_called: bool = False,
    *,
    mode: str = "baseline",
) -> dict[str, Any]:
    return {
        "question": question,
        "answer": REFUSAL_TEXT,
        "raw_answer": None,
        "refused": True,
        "refused_reason": reason,
        "threshold": float(threshold),
        "similarity": None if similarity is None else float(similarity),
        "threshold_decision": decision,
        "sources": [],
        "context": "",
        "generation_called": generation_called,
        "generation_status": "threshold_refused" if reason == "threshold" else "abstained",
        "generated_tokens": 0,
        "elapsed_seconds": 0.0,
        "mode": mode,
        "selected_policy_id": None,
        "selection_status": None,
    }


def run_pipeline(
    question: str,
    dense_rows: list[dict[str, Any]],
    bm25_rows: list[dict[str, Any]],
    threshold: float,
    llm,
    *,
    reranked_rows: list[dict[str, Any]] | None = None,
    template: str | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    rerank_fn: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]] = rerank_with_cross_encoder,
) -> dict[str, Any]:
    """Original threshold-guarded grounded-answer pipeline (baseline, preserved)."""
    top_similarity = float(dense_rows[0]["similarity"]) if dense_rows else None
    decision = threshold_decision(top_similarity, threshold)
    if decision == "refuse":
        return _refusal_result(question, top_similarity, threshold, decision, "threshold", generation_called=False, mode="baseline")

    if reranked_rows is None:
        hybrid_rows = reciprocal_rank_fusion(dense_rows, bm25_rows, k=RRF_K, top_k=RETRIEVE_TOP_K)
        reranked_rows = rerank_fn(question, hybrid_rows)
    else:
        reranked_rows = sorted(reranked_rows, key=lambda r: (r.get("rerank_rank") is None, r.get("rerank_rank") or 0))

    sources = build_context(reranked_rows, top_k=CONTEXT_TOP_K)
    prompt = render_prompt(question, sources, template=template)

    llm.max_new_tokens = max_new_tokens
    gen = llm.generate_text(prompt, max_new_tokens=max_new_tokens)
    final_answer, abstained = normalize_generated_answer(gen.text)
    return {
        "question": question,
        "answer": final_answer,
        "raw_answer": gen.text,
        "refused": abstained,
        "refused_reason": "model_abstention" if abstained else None,
        "threshold": float(threshold),
        "similarity": top_similarity,
        "threshold_decision": decision,
        "sources": sources,
        "context": prompt,
        "generation_called": True,
        "generation_status": "abstained" if abstained else "generated",
        "generated_tokens": int(gen.generated_tokens),
        "elapsed_seconds": float(gen.elapsed_seconds),
        "mode": "baseline",
        "selected_policy_id": None,
        "selection_status": None,
    }


def run_pipeline_evidence(
    question: str,
    dense_rows: list[dict[str, Any]],
    bm25_rows: list[dict[str, Any]],
    threshold: float,
    llm,
    *,
    reranked_rows: list[dict[str, Any]] | None = None,
    template: str | None = None,
    max_new_tokens: int = DEFAULT_EVIDENCE_MAX_NEW_TOKENS,
    rerank_fn: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]] = rerank_with_cross_encoder,
    doc_text_by_id: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Evidence-constrained pipeline: model selects a retrieved policy ID or NONE.

    The final answer is constructed from original policy text (not free-form
    generation) so numbers/conditions/timelines/exceptions are preserved.
    Invalid/malformed/abstaining selections return the exact refusal text.
    """
    top_similarity = float(dense_rows[0]["similarity"]) if dense_rows else None
    decision = threshold_decision(top_similarity, threshold)
    if decision == "refuse":
        return _refusal_result(question, top_similarity, threshold, decision, "threshold", generation_called=False, mode="evidence_constrained")

    if reranked_rows is None:
        hybrid_rows = reciprocal_rank_fusion(dense_rows, bm25_rows, k=RRF_K, top_k=RETRIEVE_TOP_K)
        reranked_rows = rerank_fn(question, hybrid_rows)
    else:
        reranked_rows = sorted(reranked_rows, key=lambda r: (r.get("rerank_rank") is None, r.get("rerank_rank") or 0))

    sources = build_context(reranked_rows, top_k=CONTEXT_TOP_K)
    template = template if template is not None else load_prompt_template(EVIDENCE_PROMPT_PATH)
    prompt = render_prompt(question, sources, template=template)

    llm.max_new_tokens = max_new_tokens
    gen = llm.generate_text(prompt, max_new_tokens=max_new_tokens)
    allowed = {s["doc_id"] for s in sources}
    selected_id, selection_status = parse_policy_selection(gen.text, allowed)

    if selection_status == "selected" and selected_id is not None:
        policy_text = None
        if doc_text_by_id is not None:
            policy_text = doc_text_by_id.get(selected_id)
        if policy_text is None:
            for s in sources:
                if s["doc_id"] == selected_id:
                    prefix = f"{selected_id}: "
                    policy_text = s["indexed_text"][len(prefix):] if s["indexed_text"].startswith(prefix) else s["indexed_text"]
                    break
        if policy_text is None:
            selected_id, selection_status = None, "invalid"
            final_answer = REFUSAL_TEXT
            refused = True
            refused_reason = "invalid_selection"
        else:
            final_answer = build_evidence_answer(selected_id, policy_text)
            refused = False
            refused_reason = None
    else:
        final_answer = REFUSAL_TEXT
        refused = True
        refused_reason = "model_abstention" if selection_status == "abstained" else "invalid_selection"

    return {
        "question": question,
        "answer": final_answer,
        "raw_answer": gen.text,
        "refused": refused,
        "refused_reason": refused_reason,
        "threshold": float(threshold),
        "similarity": top_similarity,
        "threshold_decision": decision,
        "sources": sources,
        "context": prompt,
        "generation_called": True,
        "generation_status": selection_status,
        "generated_tokens": int(gen.generated_tokens),
        "elapsed_seconds": float(gen.elapsed_seconds),
        "mode": "evidence_constrained",
        "selected_policy_id": selected_id,
        "selection_status": selection_status,
    }


def answer(
    question: str,
    *,
    mode: str = "baseline",
    threshold_config: dict[str, Any] | None = None,
    docs=None,
    collection=None,
    bm25=None,
    llm=None,
    template: str | None = None,
    max_new_tokens: int | None = None,
    rerank_fn: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]] = rerank_with_cross_encoder,
) -> dict[str, Any]:
    """Answer one question with the threshold guard.

    mode='baseline' preserves the original free-form grounded answer.
    mode='evidence_constrained' selects a retrieved policy ID and answers from
    original policy text only.
    """
    config = threshold_config if threshold_config is not None else load_threshold_config()
    threshold = float(config["threshold"])
    if docs is None:
        docs = load_policy_corpus()
    if collection is None:
        collection = open_collection()

    dense_rows = dense_search(question, collection, top_k=RETRIEVE_TOP_K)
    top_similarity = float(dense_rows[0]["similarity"]) if dense_rows else None
    decision = threshold_decision(top_similarity, threshold)
    if decision == "refuse":
        return _refusal_result(question, top_similarity, threshold, decision, "threshold", generation_called=False, mode=mode)

    if bm25 is None:
        bm25 = build_bm25_index(docs)
    bm25_rows = bm25_search(question, bm25, docs, top_k=RETRIEVE_TOP_K)

    if llm is None:
        from app.local_llm import get_backend
        llm = get_backend()

    if mode == "evidence_constrained":
        doc_text_by_id = {d.doc_id: d.text for d in docs}
        return run_pipeline_evidence(
            question,
            dense_rows,
            bm25_rows,
            threshold,
            llm,
            template=template,
            max_new_tokens=max_new_tokens or DEFAULT_EVIDENCE_MAX_NEW_TOKENS,
            rerank_fn=rerank_fn,
            doc_text_by_id=doc_text_by_id,
        )

    return run_pipeline(
        question,
        dense_rows,
        bm25_rows,
        threshold,
        llm,
        template=template,
        max_new_tokens=max_new_tokens or DEFAULT_MAX_NEW_TOKENS,
        rerank_fn=rerank_fn,
    )
