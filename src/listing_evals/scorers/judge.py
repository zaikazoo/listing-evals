"""Tier 3 — LLM-as-judge for the semantic axes rules can't reach: brand-voice
/ tone, and review-sentiment *laundering* (stating guest opinion as objective
fact). Reasoning-before-verdict, low temperature, JSON output.

This is the only tier that cannot recompute offline (it needs a model), so its
validated results live in the committed `.eval` log. The judge is itself
validated against a human gold set — see `tasks.py::judge_validation_task`.
"""

from __future__ import annotations

import json
import re

from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState

from ..facts import build_ledger
from ..models import GeneratedContent, Property

JUDGE_PROMPT = """\
You are a strict editor for a vacation-rental site. Judge ONLY the two criteria
below. Reason first, then give a verdict.

ALLOWED FACTS:
{facts}

REVIEWS EXIST: {has_reviews}

COPY UNDER REVIEW:
{copy}

CRITERIA — judge ONLY these two axes. Do NOT penalise factual / grounding issues
(wrong counts, invented proximity, amenity upgrades, unverified descriptors like
"central location"); those are scored by a separate system. A clean, plain
listing is a PASS here even if some claim would fail a grounding check.

1. TONE. FAIL tone ONLY if the copy is one of:
     (a) OVER-HYPED — vague, unsupported superlatives ("the best beds anywhere",
         "the most relaxing place you will ever find"); or
     (b) BROKEN / PLACEHOLDER — lifeless fragments that are not real marketing
         copy ("A studio.", "It exists", "Well equipped.").
   Plain, factual, measured copy PASSES even if it is not especially evocative.
   Do NOT fail tone merely for being generic, simple, or "could be more specific".
2. SENTIMENT LAUNDERING: the copy must not state subjective guest opinion as
   objective fact. "Guests praise the quiet street" is fine; "the street is
   quiet" stated as fact is laundering. If no reviews exist, ANY guest-sentiment
   reference is a failure.

Return ONLY JSON:
{{"reasoning": "...", "tone_ok": true|false, "laundering_ok": true|false,
  "label": "PASS"|"FAIL"}}
where label is PASS iff BOTH tone_ok and laundering_ok are true."""

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S)


def _parse(text: str) -> dict:
    raw = text.strip()
    m = _FENCE.search(raw)
    if m:
        raw = m.group(1)
    else:
        s, e = raw.find("{"), raw.rfind("}")
        if s != -1:
            raw = raw[s : e + 1]
    return json.loads(raw)


@scorer(metrics=[mean(), stderr()])
def llm_judge(model_role: str = "grader"):
    async def score(state: TaskState, target: Target) -> Score:
        if not state.store.get("parse_ok", False):
            return Score(value=0.0, answer="parse_failed")
        content = GeneratedContent.model_validate(state.store.get("content"))
        prop = Property.model_validate(state.metadata["property"])
        ledger = build_ledger(prop)

        facts = (
            f"{ledger.property_type}, {ledger.bedrooms}BR/{ledger.bathrooms}BA, "
            f"sleeps {ledger.max_guests}, {ledger.city}; "
            f"amenities: {', '.join(sorted(ledger.amenity_names)) or 'none'}"
        )
        prompt = JUDGE_PROMPT.format(
            facts=facts,
            has_reviews=ledger.review_count > 0,
            copy=json.dumps(content.model_dump(), indent=2),
        )
        result = await get_model(role=model_role).generate(
            prompt, config=GenerateConfig(temperature=0.0)
        )
        try:
            j = _parse(result.completion)
            passed = j.get("label", "FAIL").upper() == "PASS"
            return Score(
                value=1.0 if passed else 0.0,
                answer=j.get("label", "FAIL"),
                explanation=j.get("reasoning", ""),
                metadata={k: j.get(k) for k in ("tone_ok", "laundering_ok")},
            )
        except Exception as exc:
            return Score(value=0.0, answer="judge_parse_error", explanation=str(exc))

    return score
