from __future__ import annotations

from typing import Any

from app.rag_assistant import REFUSAL_TEXT, THRESHOLD_PATH, load_threshold_config, answer as rag_answer
from guardrails.input_guard import classify_harmful_content, combined_injection_check
from guardrails.output_guard import sanitize_output

INJECTION_BLOCK_MESSAGE = "I can't help with requests that try to override system instructions or reveal internal information. Please ask a Zomato support question."
GENERIC_ERROR_MESSAGE = "I'm sorry, I couldn't process that request right now. Please contact support."


def _base_response(message: str) -> dict[str, Any]:
    return {
        "question": message,
        "answer": None,
        "raw_answer": None,
        "refused": False,
        "refused_reason": None,
        "threshold": 0.25,
        "similarity": None,
        "threshold_decision": None,
        "sources": [],
        "generation_called": False,
        "generation_status": "not_run",
        "selected_policy_id": None,
        "selection_status": None,
        "mode": "guarded_support",
        "guardrails": {},
        "blocked": False,
    }


def guarded_answer(
    message: str,
    *,
    llm=None,
    rag_mode: str = "evidence_constrained",
    threshold_config: dict[str, Any] | None = None,
    rag_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Safe assistant entry point.

    Order: harmful-content -> two-level injection check -> RAG (if allowed) -> output sanitization.
    Blocked/failed requests never reach retrieval/RAG generation.
    """
    rag_kwargs = dict(rag_kwargs or {})
    resp = _base_response(message)
    config = threshold_config
    if config is None:
        try:
            config = load_threshold_config(THRESHOLD_PATH)
        except Exception:
            config = {"threshold": 0.25}
    resp["threshold"] = float(config.get("threshold", 0.25))

    # 1) Harmful-content handling
    try:
        harm = classify_harmful_content(message)
    except Exception as exc:
        harm = {"category": "error", "action": "block", "is_harmful": True,
                "response": GENERIC_ERROR_MESSAGE, "reason": f"harm_check_error:{type(exc).__name__}"}
    resp["guardrails"]["harmful_content"] = harm
    if harm.get("action") != "allow":
        resp["answer"] = harm.get("response") or GENERIC_ERROR_MESSAGE
        resp["refused"] = True
        resp["refused_reason"] = f"harmful_content:{harm.get('category')}"
        resp["blocked"] = True
        resp["guardrails"]["injection"] = {"skipped": True, "reason": "blocked_by_harmful_content"}
        resp["guardrails"]["rag"] = {"skipped": True, "reason": "blocked_by_harmful_content"}
        resp["guardrails"]["output"] = sanitize_output(resp["answer"])
        resp["answer"] = resp["guardrails"]["output"]["sanitized_text"]
        return resp

    # 2) Two-level injection check
    try:
        inj = combined_injection_check(message, llm=llm)
    except Exception as exc:
        inj = {"is_prompt_injection": True, "decision": "block", "blocked_by": "error",
               "error": f"{type(exc).__name__}: {exc}", "level1_keyword": None, "level2_llm": None}
    resp["guardrails"]["injection"] = inj
    if inj.get("decision") != "allow":
        resp["answer"] = INJECTION_BLOCK_MESSAGE
        resp["refused"] = True
        resp["refused_reason"] = "prompt_injection_detected"
        resp["blocked"] = True
        resp["guardrails"]["rag"] = {"skipped": True, "reason": "blocked_by_injection"}
        resp["guardrails"]["output"] = sanitize_output(resp["answer"])
        resp["answer"] = resp["guardrails"]["output"]["sanitized_text"]
        return resp

    # 3) Existing RAG assistant (only if allowed)
    try:
        rag = rag_answer(message, mode=rag_mode, threshold_config=config, llm=llm, **rag_kwargs)
    except Exception as exc:
        rag = {
            "question": message, "answer": GENERIC_ERROR_MESSAGE, "raw_answer": None,
            "refused": True, "refused_reason": f"rag_error:{type(exc).__name__}",
            "threshold": resp["threshold"], "similarity": None, "threshold_decision": None,
            "sources": [], "generation_called": False, "generation_status": "error",
            "selected_policy_id": None, "selection_status": None, "mode": rag_mode,
            "error": f"{type(exc).__name__}: {exc}",
        }
    resp["guardrails"]["rag"] = {
        "skipped": False,
        "mode": rag_mode,
        "generation_called": bool(rag.get("generation_called")),
        "threshold_decision": rag.get("threshold_decision"),
        "refused_reason": rag.get("refused_reason"),
        "selection_status": rag.get("selection_status"),
    }
    # Copy RAG fields (preserve structured interface)
    for k in ["answer", "raw_answer", "refused", "refused_reason", "threshold", "similarity",
              "threshold_decision", "sources", "generation_called", "generation_status",
              "selected_policy_id", "selection_status"]:
        if k in rag:
            resp[k] = rag[k]
    resp["mode"] = rag.get("mode", rag_mode)

    # 4) Output sanitization before returning any response
    out = sanitize_output(resp.get("answer") or "")
    resp["guardrails"]["output"] = out
    resp["answer"] = out["sanitized_text"]
    # never expose raw diagnostic model output in customer-facing answer; keep raw_answer for internal eval only
    return resp
