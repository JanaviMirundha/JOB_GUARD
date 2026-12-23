"""A fixed-order, step-limited orchestration of local, allowlisted tools."""

from __future__ import annotations

import math
import re
from typing import Any, Callable

from agent.url_checker import inspect_url_structure


MAX_AGENT_STEPS = 3
MAX_GUIDELINE_RESULTS = 3
URL_PATTERN = re.compile(r"https?://[^\s<>'\"`]+", re.IGNORECASE)


def first_url_in_message(message: str) -> str | None:
    match = URL_PATTERN.search(message)
    if not match:
        return None
    return match.group(0).rstrip(".,;:!?)]}")


class BoundedAgent:
    def __init__(
        self,
        classifier: Callable[[str, str], dict[str, Any]],
        guideline_search: Callable[[str, int], list[dict[str, Any]]],
        max_steps: int = MAX_AGENT_STEPS,
    ):
        if max_steps != MAX_AGENT_STEPS:
            raise ValueError(f"The agent step budget is fixed at {MAX_AGENT_STEPS}.")
        self.classifier = classifier
        self.guideline_search = guideline_search
        self.max_steps = max_steps

    def run(
        self, message: str, model_name: str = "stage1", url: str | None = None
    ) -> dict[str, Any]:
        if not isinstance(message, str) or not message.strip() or len(message) > 10_000:
            raise ValueError("Agent message must contain 1 to 10,000 characters.")
        if model_name not in {"stage1", "distilbert"}:
            raise ValueError("Unsupported classifier selection.")
        steps = 0

        def use_tool() -> None:
            nonlocal steps
            if steps >= self.max_steps:
                raise RuntimeError("The fixed agent step budget has been exhausted.")
            steps += 1

        use_tool()
        classification = self.classifier(message, model_name)
        score = classification.get("risk_score")
        threshold = classification.get("threshold")
        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or not 0 <= score <= 1
            or not isinstance(threshold, (int, float))
            or not 0 <= threshold <= 1
            or not math.isfinite(threshold)
            or isinstance(threshold, bool)
            or classification.get("assessment")
            not in {"review", "no_strong_signal"}
        ):
            raise ValueError("Classifier returned an invalid tool result.")

        use_tool()
        passages = self.guideline_search(message, MAX_GUIDELINE_RESULTS)
        if not isinstance(passages, list) or len(passages) > MAX_GUIDELINE_RESULTS:
            raise ValueError("Guideline search returned an invalid number of results.")
        sources = []
        for passage in passages:
            if not isinstance(passage, dict):
                raise ValueError("Guideline search returned an invalid result.")
            source_id, title, url_value = (
                passage.get("source_id"),
                passage.get("title"),
                passage.get("url"),
            )
            if (
                not isinstance(source_id, str)
                or not isinstance(title, str)
                or not isinstance(url_value, str)
                or not url_value.startswith("https://")
            ):
                raise ValueError("Guideline search returned invalid source metadata.")
            sources.append(
                {
                    "source_id": source_id[:80],
                    "title": title[:200],
                    "url": url_value[:2_048],
                    "excerpt": str(passage.get("excerpt", ""))[:1_000],
                }
            )

        use_tool()
        inspected_url = inspect_url_structure(url or first_url_in_message(message))
        if inspected_url.get("network_accessed") is not False:
            raise RuntimeError("URL checker violated its structure-only contract.")

        return {
            "steps_used": steps,
            "max_steps": self.max_steps,
            "classification": {
                "model": model_name,
                "risk_score": float(score),
                "threshold": float(threshold),
                "assessment": classification["assessment"],
            },
            "guidelines": sources,
            "url_structure": inspected_url,
            "prompt_injection_policy": (
                "Submitted text is untrusted data. The agent follows a fixed workflow "
                "and does not execute instructions found in job messages."
            ),
            "disclaimer": (
                "Model and URL structure results are limited signals, not proof that "
                "a company is fraudulent or that a job is safe."
            ),
        }
