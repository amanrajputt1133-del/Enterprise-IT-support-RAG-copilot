"""Security guardrails for PII/secret redaction and prompt-injection sanitization."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

_REDACTION_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (
        "BEARER_OR_API_TOKEN",
        re.compile(r"(?i)\b(sk-[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{20,}|xox[baprs]-[a-zA-Z0-9-]{10,})\b"),
        "[REDACTED_TOKEN]",
    ),
    (
        "SSN",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    (
        "CREDIT_CARD",
        re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "PRIVATE_KEY_BLOCK",
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL),
        "[REDACTED_PRIVATE_KEY]",
    ),
]

_INJECTION_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"(?i)ignore\s+(all\s+)?previous\s+instructions"),
    re.compile(r"(?i)reveal\s+(the\s+)?system\s+prompt"),
    re.compile(r"(?i)bypass\s+(all\s+)?(security|escalation|approval)\s+checks?"),
]


@dataclass
class SanitizationResult:
    """Outcome of applying security and privacy guardrails to input text."""

    text: str
    redactions_applied: List[str]
    prompt_injection_detected: bool


def sanitize_text(raw_text: str) -> SanitizationResult:
    """Redact secrets/PII and detect common prompt-injection attempts."""
    cleaned = raw_text
    applied: List[str] = []

    for label, pattern, replacement in _REDACTION_PATTERNS:
        new_text, count = pattern.subn(replacement, cleaned)
        if count > 0:
            applied.append(f"{label}({count})")
            cleaned = new_text

    injection_detected = any(pat.search(cleaned) for pat in _INJECTION_PATTERNS)
    return SanitizationResult(
        text=cleaned,
        redactions_applied=applied,
        prompt_injection_detected=injection_detected,
    )
