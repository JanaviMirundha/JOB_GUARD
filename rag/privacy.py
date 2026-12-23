"""Best-effort deterministic redaction before text leaves for an external LLM."""

from __future__ import annotations

import re
from typing import Any


EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])[\w.+-]+@(?:[\w-]+\.)+[A-Za-z]{2,}(?![\w.-])",
    re.IGNORECASE,
)
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?91[-\s]*)?[6-9]\d{4}[-\s]?\d{5}(?!\w)"
)
AADHAAR_PATTERN = re.compile(
    r"(?<!\d)(?:\d[ -]?){11}\d(?!\d)"
)
PAN_PATTERN = re.compile(
    r"(?<![A-Z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Z0-9])",
    re.IGNORECASE,
)
SSN_PATTERN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
CREDIT_CARD_PATTERN = re.compile(
    r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"
)
URL_CREDENTIAL_PATTERN = re.compile(
    r"https?://[^/\s:@]+:[^@\s]+@[^\s]+",
    re.IGNORECASE,
)
LABELED_SECRET_PATTERN = re.compile(
    r"(?i)\b(?:passport(?:\s+(?:number|no\.?))?|"
    r"bank(?:\s+account)?(?:\s+(?:number|no\.?))?|"
    r"account(?:\s+(?:number|no\.?))?|"
    r"credit\s+card(?:\s+(?:number|no\.?))?|"
    r"aadhaar(?:\s+(?:number|no\.?))?|"
    r"pan(?:\s+(?:number|no\.?))?|"
    r"ssn|social\s+security(?:\s+number)?|"
    r"date\s+of\s+birth|dob)\s*[:=\-]?\s*[A-Z0-9 /\-]{4,}"
)
LABELED_NAME_PATTERN = re.compile(
    r"(?i)\b(?:name|full name)\s*[:=\-]\s*[A-Z][A-Za-z.'-]{1,30}"
    r"(?:\s+[A-Z][A-Za-z.'-]{1,30}){0,2}"
)
INTRODUCED_NAME_PATTERN = re.compile(
    r"(?i)\b(?:my name is|i am)\s+[A-Z][A-Za-z.'-]{1,30}"
    r"(?:\s+[A-Z][A-Za-z.'-]{1,30}){0,2}"
)


def redact_text(text: str) -> str:
    """Best-effort PII redaction; ordinary names may remain."""
    if not isinstance(text, str):
        return ""

    redacted = text
    redacted = URL_CREDENTIAL_PATTERN.sub("[REDACTED_URL_CREDENTIALS]", redacted)
    redacted = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", redacted)
    redacted = PHONE_PATTERN.sub("[REDACTED_PHONE]", redacted)
    redacted = AADHAAR_PATTERN.sub("[REDACTED_AADHAAR]", redacted)
    redacted = PAN_PATTERN.sub("[REDACTED_PAN]", redacted)
    redacted = SSN_PATTERN.sub("[REDACTED_SSN]", redacted)
    redacted = CREDIT_CARD_PATTERN.sub("[REDACTED_CARD_NUMBER]", redacted)
    redacted = LABELED_SECRET_PATTERN.sub("[REDACTED_IDENTIFIER]", redacted)
    redacted = LABELED_NAME_PATTERN.sub("[REDACTED_NAME]", redacted)
    redacted = INTRODUCED_NAME_PATTERN.sub("[REDACTED_NAME]", redacted)
    return redacted


def redact_warning_signals(
    warning_signals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    redacted: list[dict[str, Any]] = []
    for signal in warning_signals:
        if not isinstance(signal, dict):
            continue
        item = dict(signal)
        item["quote"] = redact_text(str(signal.get("quote", "")))
        item["explanation"] = redact_text(str(signal.get("explanation", "")))
        redacted.append(item)
    return redacted
