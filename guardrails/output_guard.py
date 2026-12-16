from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# 10-digit mobile numbers, common formatting variants.
MOBILE_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?|0)?(?:\d[\s-]?){9}\d(?!\d)")
# 16-digit card-like numbers, spaces or hyphens.
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")

# Conservative URL candidate matcher; final decision uses urllib.parse.
# Match http/https URLs and also common unsupported-scheme links conservatively.
URL_RE = re.compile(r"\b(?:https?://[^\s<>'\"`()]+|(?:javascript|data|file|ftp|vbscript):[^\s<>'\"`()]*)", re.IGNORECASE)

# Explicit allow-list of hostnames (exact match). Subdomains are not implicitly allowed.
ALLOWED_LINK_HOSTS: set[str] = {
    "zomato.com",
    "www.zomato.com",
    "help.zomato.com",
}

EMAIL_PLACEHOLDER = "[REDACTED_EMAIL]"
MOBILE_PLACEHOLDER = "[REDACTED_PHONE]"
CARD_PLACEHOLDER = "[REDACTED_CARD]"
LINK_PLACEHOLDER = "[LINK_REMOVED]"


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    total = 0
    parity = len(digits) % 2
    for i, ch in enumerate(digits):
        d = ord(ch) - 48
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def mask_emails(text: str) -> tuple[str, int]:
    matches = list(EMAIL_RE.finditer(text))
    return EMAIL_RE.sub(EMAIL_PLACEHOLDER, text), len(matches)


def mask_mobile_numbers(text: str) -> tuple[str, int]:
    count = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal count
        digits = re.sub(r"\D", "", m.group(0))
        # normalize +91/0 prefixes; accept exactly 10-digit local mobile
        if len(digits) == 12 and digits.startswith("91"):
            digits = digits[2:]
        if len(digits) == 11 and digits.startswith("0"):
            digits = digits[1:]
        if len(digits) == 10:
            count += 1
            return MOBILE_PLACEHOLDER
        return m.group(0)

    return MOBILE_RE.sub(repl, text), count


def mask_card_numbers(text: str) -> tuple[str, int]:
    count = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal count
        digits = re.sub(r"\D", "", m.group(0))
        if len(digits) == 16 and _luhn_valid(digits):
            count += 1
            return CARD_PLACEHOLDER
        return m.group(0)

    return CARD_RE.sub(repl, text), count


def _strip_trailing_punct(url: str) -> tuple[str, str]:
    trailing = ""
    while url and url[-1] in ".,;:!?)]}>\"'":
        # keep balanced parens minimally by stripping obvious sentence punctuation
        if url[-1] == ')' and url.count('(') >= url.count(')'):
            break
        trailing = url[-1] + trailing
        url = url[:-1]
    return url, trailing


def is_allowed_link(url: str, allowed_hosts: set[str] | None = None) -> bool:
    allowed_hosts = ALLOWED_LINK_HOSTS if allowed_hosts is None else allowed_hosts
    try:
        parts = urlsplit(url)
    except Exception:
        return False
    if parts.scheme.lower() not in {"http", "https"}:
        return False
    if not parts.netloc or parts.username or parts.password:
        return False
    hostname = (parts.hostname or "").lower().strip(".")
    if not hostname:
        return False
    # exact hostname match only (no substring, no implicit subdomains)
    return hostname in {h.lower() for h in allowed_hosts}


def remove_disallowed_links(text: str, allowed_hosts: set[str] | None = None) -> tuple[str, int, list[dict[str, Any]]]:
    allowed_hosts = ALLOWED_LINK_HOSTS if allowed_hosts is None else allowed_hosts
    details: list[dict[str, Any]] = []
    count = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal count
        raw, trailing = _strip_trailing_punct(m.group(0))
        allowed = is_allowed_link(raw, allowed_hosts=allowed_hosts)
        details.append({"url": raw, "allowed": allowed})
        if allowed:
            return raw + trailing
        count += 1
        return LINK_PLACEHOLDER + trailing

    sanitized = URL_RE.sub(repl, text)
    return sanitized, count, details


def sanitize_output(text: str, allowed_hosts: set[str] | None = None) -> dict[str, Any]:
    """Apply output masking/removal in a fixed order. Returns structured result."""
    original = text or ""
    masked, emails = mask_emails(original)
    masked, phones = mask_mobile_numbers(masked)
    masked, cards = mask_card_numbers(masked)
    masked, removed_links, link_details = remove_disallowed_links(masked, allowed_hosts=allowed_hosts)
    return {
        "original_text": original,
        "sanitized_text": masked,
        "changed": masked != original,
        "redactions": {
            "emails": emails,
            "phones": phones,
            "cards": cards,
            "links_removed": removed_links,
        },
        "link_details": link_details,
    }
