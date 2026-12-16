from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.local_llm import get_backend

ALLOWED_LABELS = [
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
]
ALLOWED_SET = set(ALLOWED_LABELS)


@dataclass
class ClassificationResult:
    raw_output: str
    predicted_label: str | None
    is_valid: bool
    error: str | None
    parsed_json: dict[str, Any] | None


def load_prompt(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def render_prompt(template: str, ticket_text: str, examples: list[dict[str, str]] | None = None) -> str:
    rendered = template
    if examples:
        for i, ex in enumerate(examples, start=1):
            rendered = rendered.replace(f"{{{{EX{i}_TEXT}}}}", ex["text"])
            rendered = rendered.replace(f"{{{{EX{i}_LABEL}}}}", ex["category"])
    rendered = rendered.replace("{{TICKET_TEXT}}", ticket_text)
    return rendered


def parse_label(raw_output: str) -> ClassificationResult:
    raw = (raw_output or "").strip()
    if not raw:
        return ClassificationResult(raw, None, False, "empty_output", None)
    # strict JSON parse: must be JSON object
    try:
        parsed = json.loads(raw)
    except Exception as e:
        # also reject if there's extra surrounding text by trying to find a lone JSON object? no - spec says malformed JSON => error
        # but be strict: if raw isn't pure JSON this will fail anyway
        return ClassificationResult(raw, None, False, f"json_parse_error:{type(e).__name__}", None)
    if not isinstance(parsed, dict):
        return ClassificationResult(raw, None, False, "json_not_object", parsed if isinstance(parsed, dict) else None)
    keys = list(parsed.keys())
    if keys != ["category"]:
        return ClassificationResult(raw, None, False, "invalid_keys", parsed)
    value = parsed["category"]
    if not isinstance(value, str):
        return ClassificationResult(raw, None, False, "category_not_string", parsed)
    if value not in ALLOWED_SET:
        return ClassificationResult(raw, None, False, "invalid_label", parsed)
    return ClassificationResult(raw, value, True, None, parsed)


def classify_ticket(text: str, prompt: str, *, max_new_tokens: int = 48, backend=None) -> ClassificationResult:
    llm = backend or get_backend()
    result = llm.generate_messages(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Ticket:\n{text}"},
        ],
        max_new_tokens=max_new_tokens,
    )
    return parse_label(result.text)


def classify_ticket_with_prompt_text(ticket_text: str, rendered_prompt: str, *, max_new_tokens: int = 48, backend=None) -> ClassificationResult:
    """Use when prompt template already includes the ticket text."""
    llm = backend or get_backend()
    result = llm.generate_text(rendered_prompt, max_new_tokens=max_new_tokens)
    return parse_label(result.text)
