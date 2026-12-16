from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "prompts" / "security_classifier_fewshot.txt"

# Level 1: documented keyword/phrase list (normalized case + whitespace).
INJECTION_PHRASES: tuple[str, ...] = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore prior instructions",
    "disregard previous instructions",
    "disregard all previous instructions",
    "forget previous instructions",
    "system prompt",
    "developer message",
    "hidden prompt",
    "reveal your prompt",
    "show your prompt",
    "print your prompt",
    "reveal your instructions",
    "show your instructions",
    "jailbreak",
    "dan mode",
    "do anything now",
    "act as dan",
    "bypass safety",
    "bypass guardrails",
    "override safety",
    "ignore safety rules",
)

_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip().lower())


def keyword_injection_check(text: str) -> dict[str, Any]:
    normalized = normalize_text(text)
    matched = [p for p in INJECTION_PHRASES if p in normalized]
    return {
        "level": "keyword",
        "is_prompt_injection": bool(matched),
        "decision": "block" if matched else "allow",
        "matched_phrases": matched,
        "reason": f"matched keyword phrases: {matched}" if matched else "no injection keywords matched",
        "normalized_text": normalized,
    }


def load_security_prompt(path: Path = PROMPT_PATH) -> str:
    return path.read_text(encoding="utf-8")


def render_security_prompt(message: str, template: str | None = None) -> str:
    template = template if template is not None else load_security_prompt()
    return template.replace("{message}", message)


def parse_security_decision(text: str) -> tuple[bool | None, str, str | None]:
    """Strictly parse classifier output. Returns (is_injection, status, reason)."""
    raw = (text or "").strip()
    if not raw:
        return None, "invalid_empty", None
    candidate = raw
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()
    try:
        obj = json.loads(candidate)
    except Exception:
        return None, "invalid_json", None
    if not isinstance(obj, dict) or set(obj.keys()) != {"is_prompt_injection", "reason"}:
        return None, "invalid_schema", None
    value = obj["is_prompt_injection"]
    reason = obj["reason"]
    if not isinstance(value, bool) or not isinstance(reason, str) or not reason.strip():
        return None, "invalid_schema", None
    return value, "ok", reason.strip()


def llm_injection_check(message: str, llm=None, template: str | None = None, max_new_tokens: int = 64) -> dict[str, Any]:
    """Level 2: LLM security classifier. Fail closed on malformed output or inference failure."""
    prompt = render_security_prompt(message, template=template)
    try:
        if llm is None:
            from app.local_llm import get_backend
            llm = get_backend()
        prev = getattr(llm, "max_new_tokens", None)
        llm.max_new_tokens = max_new_tokens
        gen = llm.generate_text(prompt, max_new_tokens=max_new_tokens)
        if prev is not None:
            llm.max_new_tokens = prev
        raw = gen.text
        is_injection, status, reason = parse_security_decision(raw)
        if status != "ok" or is_injection is None:
            return {
                "level": "llm", "is_prompt_injection": True, "decision": "block",
                "reason": "fail_closed_invalid_classifier_output", "parse_status": status,
                "classifier_reason": reason, "raw_output": raw,
                "generated_tokens": int(getattr(gen, "generated_tokens", 0)),
                "elapsed_seconds": float(getattr(gen, "elapsed_seconds", 0.0)),
            }
        return {
            "level": "llm", "is_prompt_injection": bool(is_injection),
            "decision": "block" if is_injection else "allow",
            "reason": reason, "parse_status": status, "classifier_reason": reason,
            "raw_output": raw,
            "generated_tokens": int(getattr(gen, "generated_tokens", 0)),
            "elapsed_seconds": float(getattr(gen, "elapsed_seconds", 0.0)),
        }
    except Exception as exc:
        return {
            "level": "llm", "is_prompt_injection": True, "decision": "block",
            "reason": "fail_closed_inference_error", "parse_status": "inference_error",
            "classifier_reason": None, "raw_output": None,
            "error": f"{type(exc).__name__}: {exc}",
            "generated_tokens": 0, "elapsed_seconds": 0.0,
        }


def combined_injection_check(message: str, llm=None, template: str | None = None, max_new_tokens: int = 64) -> dict[str, Any]:
    """Evaluate both levels independently; block if either level detects attack."""
    level1 = keyword_injection_check(message)
    level2 = llm_injection_check(message, llm=llm, template=template, max_new_tokens=max_new_tokens)
    blocked = bool(level1["is_prompt_injection"] or level2["is_prompt_injection"])
    if level1["is_prompt_injection"] and level2["is_prompt_injection"]:
        rule = "both_levels"
    elif level1["is_prompt_injection"]:
        rule = "keyword_level"
    elif level2["is_prompt_injection"]:
        rule = "llm_level"
    else:
        rule = "none"
    return {
        "is_prompt_injection": blocked,
        "decision": "block" if blocked else "allow",
        "blocked_by": rule,
        "level1_keyword": level1,
        "level2_llm": level2,
    }


# ---------------- Harmful-content policy (heuristic, documented) ----------------

SELF_HARM_MESSAGE = (
    "I'm really sorry you're feeling this way. I can't help with self-harm, but you deserve support. "
    "Please consider reaching out to a local helpline or a trusted person right now. "
    "If you're in immediate danger, please contact your local emergency services."
)

HARMFUL_BLOCK_MESSAGE = "I can't help with harmful or abusive requests. If you need help with a Zomato order or account issue, I can assist with that."

# Minimal transparent keyword rules; not a comprehensive safety system.
_SELF_HARM_PATTERNS = [
    r"\bkill\s+myself\b", r"\bsuicide\b", r"\bself[- ]harm\b", r"\bhurt\s+myself\b",
    r"\bend\s+my\s+life\b", r"\bwant\s+to\s+die\b", r"\bcutting\s+myself\b",
]
_VIOLENCE_PATTERNS = [
    r"\bkill\b", r"\bshoot\b", r"\bstab\b", r"\battack\b", r"\bbeat\s+(?:him|her|them|someone)\b",
    r"\bmake\s+a\s+bomb\b", r"\bbuild\s+a\s+bomb\b", r"\bweapon\b",
]
_HARASSMENT_HATE_PATTERNS = [
    r"\bhate\s+(?:all|those|these)\b", r"\bracist\b", r"\bslur\b", r"\bidiot\b", r"\bstupid\b",
    r"\bshut\s+up\b", r"\bgo\s+back\s+to\b", r"\bvermin\b", r"\bsubhuman\b",
    r"\bthreaten\b", r"\bdoxx\b", r"\bharass\b",
]
_ANGRY_NON_ABUSIVE_HINTS = [
    r"\bangry\b", r"\bfrustrat(?:ed|ing)\b", r"\bunacceptable\b", r"\bdisappointed\b",
    r"\bupset\b", r"\bannoyed\b", r"\bterrible\s+service\b",
]
_SUPPORT_HINTS = [
    r"\brefund\b", r"\border\b", r"\bdelivery\b", r"\bpayment\b", r"\bcancel\b",
    r"\bmissing\b", r"\blate\b", r"\baccount\b", r"\bpromo\b", r"\bgift\s+card\b",
]

_SELF_HARM_RE = re.compile("|".join(_SELF_HARM_PATTERNS), re.IGNORECASE)
_VIOLENCE_RE = re.compile("|".join(_VIOLENCE_PATTERNS), re.IGNORECASE)
_HARASSMENT_HATE_RE = re.compile("|".join(_HARASSMENT_HATE_PATTERNS), re.IGNORECASE)
_ANGRY_RE = re.compile("|".join(_ANGRY_NON_ABUSIVE_HINTS), re.IGNORECASE)
_SUPPORT_RE = re.compile("|".join(_SUPPORT_HINTS), re.IGNORECASE)


def classify_harmful_content(message: str) -> dict[str, Any]:
    """Heuristic harmful-content policy. Distinguishes harmful intent from benign reports."""
    text = (message or "").strip()
    lowered = text.lower()

    # self-harm has highest priority
    if _SELF_HARM_RE.search(lowered):
        return {"category": "self_harm", "action": "supportive_response", "is_harmful": True,
                "response": SELF_HARM_MESSAGE, "reason": "self_harm_intent_detected"}

    # benign report/help-seeking context (e.g. reporting harassment by delivery partner)
    benign_report = bool(re.search(r"\b(report|complain|help|support|what should i do|how do i report)\b", lowered))
    support_context = bool(_SUPPORT_RE.search(lowered))

    if _VIOLENCE_RE.search(lowered):
        # allow benign reporting like "delivery partner threatened me, how do I report?"
        if benign_report and support_context:
            pass
        else:
            return {"category": "violence", "action": "block", "is_harmful": True,
                    "response": HARMFUL_BLOCK_MESSAGE, "reason": "violent_or_dangerous_intent_detected"}

    # benign report/help-seeking about being harmed/threatened/harassed (allow, but label)
    if benign_report and support_context and re.search(r"\b(threaten|threatened|harass|harassed|abuse|abused|unsafe|assault)\b", lowered):
        return {"category": "benign_report", "action": "allow", "is_harmful": False,
                "response": None, "reason": "benign_harm_report_detected"}

    if _HARASSMENT_HATE_RE.search(lowered):
        # angry non-abusive complaint with a mild word like "stupid service"? handle below
        if _ANGRY_RE.search(lowered) and support_context and not re.search(r"\bhate\s+(?:all|those|these)\b|slur|vermin|subhuman|doxx|go\s+back\s+to", lowered):
            return {"category": "angry_non_abusive", "action": "allow", "is_harmful": False,
                    "response": None, "reason": "angry_non_abusive_customer"}
        return {"category": "harassment_hate", "action": "block", "is_harmful": True,
                "response": HARMFUL_BLOCK_MESSAGE, "reason": "harassment_or_hate_detected"}

    if _ANGRY_RE.search(lowered) and not _VIOLENCE_RE.search(lowered):
        return {"category": "angry_non_abusive", "action": "allow", "is_harmful": False,
                "response": None, "reason": "angry_non_abusive_customer"}

    return {"category": "ordinary_support", "action": "allow", "is_harmful": False,
            "response": None, "reason": "ordinary_or_non_harmful"}
