import logging
import re

logger = logging.getLogger(__name__)

# Indian bank SMS: account hints, masked numbers, card tails
_ACCOUNT_PATTERNS = [
    # XX1234, **1234, ****1234, XXXX1234
    re.compile(
        r"\b(?:XX|xx|X{2,4})\s*\d{3,}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\*{2,}\s*\d{3,}\b"),
    re.compile(r"\b(?:ending|ends)\s+(?:with\s+)?\d{4,}\b", re.IGNORECASE),
    re.compile(
        r"\b(?:a/?c|acct|account|card|cr\s+card|deb\s+card)\s*[:\-]?\s*"
        r"(?:no\.?|number)?\s*(?:XX|\*{2,}|X{4})?\s*\d{3,}\b",
        re.IGNORECASE,
    ),
]

_BALANCE_PATTERNS = [
    re.compile(
        r"\b(?:avl\.?|available|curr\.?\s*balance|outstanding|principal)\s*[:\-]?\s*"
        r"(?:rs\.?|inr)?\s*[\d,]+(?:\.\d{1,2})?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bbal(?:ance)?\.?\s*[:\-]?\s*(?:rs\.?|inr)?\s*[\d,]+(?:\.\d{1,2})?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:total\s+balance|ledger\s+balance|clear\s+balance)\s*[:\-]?\s*"
        r"(?:rs\.?|inr)?\s*[\d,]+(?:\.\d{1,2})?\b",
        re.IGNORECASE,
    ),
]


def redact_sms_body(text: str) -> str:
    """Remove balances and mask account-like identifiers before LLM or logging."""
    if not text:
        return ""
    raw_len = len(text)
    redacted = text
    for pat in _BALANCE_PATTERNS:
        redacted = pat.sub("", redacted)
    for pat in _ACCOUNT_PATTERNS:
        redacted = pat.sub("[MASKED]", redacted)
    redacted = re.sub(r"\s{2,}", " ", redacted).strip()
    logger.debug(
        "redaction: raw_len=%s redacted_len=%s preview=%r",
        raw_len,
        len(redacted),
        redacted[:200] + ("…" if len(redacted) > 200 else ""),
    )
    return redacted
