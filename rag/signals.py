"""Find limited, quoted wording patterns that merit human verification."""

from __future__ import annotations

import re
from typing import Any


PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "upfront_payment",
        re.compile(
            r"\b(?:upfront|registration|application|training|processing|equipment)\s+"
            r"(?:fees?|costs?|payments?|deposits?)\b|\bpay\s+(?:a|an|the)?\s*"
            r"(?:fee|deposit|for\s+(?:training|equipment))\b|\bstarter equipment\b",
            re.IGNORECASE,
        ),
        "Official job-scam guidance identifies requests for job-related deposits or fees as a warning sign. Verify independently before paying.",
    ),
    (
        "unusually_high_pay",
        re.compile(
            r"\b(?:earn|make|salary of|pay of)\s+\$?\s?\d[\d,]*(?:\.\d{2})?"
            r"(?:\s*(?:-|to)\s*\$?\s?\d[\d,]*)?\s*(?:per|a)\s*"
            r"(?:week|day|hour|month)\b|\b(?:high pay|easy money|fast money)\b",
            re.IGNORECASE,
        ),
        "The Canadian Anti-Fraud Centre lists high pay for minimal work among reported job-fraud warning signs. Compare the offer with independently verified role details.",
    ),
    (
        "cryptocurrency_or_gift_cards",
        re.compile(r"\b(?:cryptocurrency|crypto|bitcoin|gift cards?)\b", re.IGNORECASE),
        "The Canadian Anti-Fraud Centre describes cryptocurrency task schemes in job-fraud examples. Independently verify the opportunity before transferring value.",
    ),
    (
        "money_transfer",
        re.compile(
            r"\b(?:forward|transfer|send)\s+(?:the\s+)?(?:money|funds|payment)\b"
            r"|\b(?:deposit|cash)\s+(?:this|the)\s+check\b"
            r"|\b(?:receive|process)\s+(?:payments?|funds?)\s+(?:for|through)\b",
            re.IGNORECASE,
        ),
        "The Canadian Anti-Fraud Centre warns about counterfeit-cheque and money-forwarding job approaches. Never move money through a personal account for an unverified employer.",
    ),
    (
        "sensitive_information",
        re.compile(
            r"\b(?:social security number|ssn|passport|bank account|credit card|"
            r"driver'?s license|identity documents?|id documents?)\b",
            re.IGNORECASE,
        ),
        "The source guidance recommends withholding identity documents from unverified contacts. Verify who is asking and why through the employer's official channel.",
    ),
    (
        "urgency_pressure",
        re.compile(
            r"\b(?:act now|immediately|within 24 hours|today only|urgent|"
            r"before this opportunity expires)\b",
            re.IGNORECASE,
        ),
        "Pressure to respond quickly is a reason to slow down and independently verify the opportunity.",
    ),
    (
        "unsolicited_offer_language",
        re.compile(
            r"\b(?:you have been selected|you were selected|we selected you|"
            r"job offer without an interview|no interview required)\b",
            re.IGNORECASE,
        ),
        "The source describes unsolicited job offers among reported approaches. Verify the recruiter and role using contact information from the employer's official website.",
    ),
)


def find_warning_signals(message: str, max_signals: int = 6) -> list[dict[str, Any]]:
    if len(message) > 10_000:
        raise ValueError("Signal detection is limited to 10,000 characters.")
    signals: list[dict[str, Any]] = []
    for signal_id, pattern, explanation in PATTERNS:
        match = pattern.search(message)
        if match:
            signals.append(
                {
                    "signal_id": signal_id,
                    "quote": match.group(0)[:240],
                    "explanation": explanation,
                }
            )
        if len(signals) >= max_signals:
            break
    return signals
