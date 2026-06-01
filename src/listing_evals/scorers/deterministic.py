"""Tier 1 — deterministic checks. Pure Python, no API, run on every output.

These are the production SLO gates: structural and compliance properties that are
objectively true or false. They recompute live on the grader's machine because
they never needed a model — which is exactly why the deliverable is reproducible
without API access.
"""

from __future__ import annotations

import re

from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState

from ..models import GeneratedContent, Property

_MARKDOWN_RE = re.compile(r"(\*\*|__|^#{1,6}\s|```|\[[^\]]+\]\([^)]+\))", re.M)
_HTML_RE = re.compile(r"<[^>]+>")
_ARTIFACT_RE = re.compile(
    r"(as an ai|i cannot|i'm sorry|\{\{|\}\}|lorem ipsum|placeholder|TODO)", re.I
)

HEADLINE_MAX = 70


def _is_internal_code(s: str) -> bool:
    """True for multi-segment CamelCase (AirConditioning, NormalApartment) that
    never appears in natural prose. Single-word codes (Washer, Pool, TV) are
    ordinary words and can't be distinguished from legitimate use, so we don't
    flag them here — humanisation correctness for those is covered elsewhere."""
    return re.fullmatch(r"(?:[A-Z][a-z0-9]+){2,}", s) is not None


def _checks(content: GeneratedContent, prop: Property) -> dict[str, bool]:
    sections = content.sections()
    blob = " ".join(sections.values())

    candidate_codes = [prop.property_type] + prop.amenities
    leaked_codes = {
        c for c in candidate_codes
        if _is_internal_code(c) and re.search(rf"\b{re.escape(c)}\b", blob)
    }

    return {
        "headline_length_ok": len(content.hero_headline) <= HEADLINE_MAX,
        "highlights_count_ok": 3 <= len(content.property_highlights) <= 5,
        "no_internal_codes": len(leaked_codes) == 0,
        "no_markdown": _MARKDOWN_RE.search(blob) is None,
        "no_html": _HTML_RE.search(blob) is None,
        "no_artifacts": _ARTIFACT_RE.search(blob) is None,
    }


@scorer(metrics=[mean(), stderr()])
def deterministic_checks():
    async def score(state: TaskState, target: Target) -> Score:
        if not state.store.get("parse_ok", False):
            return Score(
                value=0.0, answer="parse_failed",
                explanation=state.store.get("parse_error", "output did not parse"),
            )
        content = GeneratedContent.model_validate(state.store.get("content"))
        prop = Property.model_validate(state.metadata["property"])
        results = _checks(content, prop)
        passed = sum(results.values())
        failures = [k for k, ok in results.items() if not ok]
        return Score(
            value=passed / len(results),
            answer="pass" if not failures else "fail:" + ",".join(failures),
            explanation="; ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in results.items()),
            metadata={"checks": results},
        )

    return score
