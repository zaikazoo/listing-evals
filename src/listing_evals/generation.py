"""Content generation: prompt strategies and the Inspect solver.

Prompt strategy is an injectable, testable, no-API dependency (an inheritance
hierarchy). The baseline `NaivePromptStrategy` deliberately invites fabrication
so the eval-driven iteration table has a real starting point; `GroundedPrompt
Strategy` adds the ledger and explicit grounding constraints. Swapping the
strategy is the "iterate until evals pass" loop the brief describes.

The model call itself lives in the solver and goes through Inspect's injected
model (`get_model()`), so real-vs-mock is a dependency swap, not a code change.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod

from inspect_ai.solver import Generate, Solver, TaskState, solver

from .cache import GenerationCache
from .facts import FactLedger, build_ledger
from .models import GeneratedContent, Property
from .vocab import humanize_amenity

_OUTPUT_CONTRACT = """\
Return ONLY a JSON object with exactly these keys:
{
  "hero_headline": "string, <= 70 characters, punchy, one hook",
  "property_highlights": ["3-5 short bullet strings"],
  "about_this_place": "2-4 sentence paragraph",
  "amenities_description": "1-2 sentences describing the amenities"
}
No markdown, no preamble, no trailing text."""


class PromptStrategy(ABC):
    name: str

    @abstractmethod
    def build(self, prop: Property, ledger: FactLedger) -> str: ...


class NaivePromptStrategy(PromptStrategy):
    """Baseline. Minimal constraints — invites embellishment. The 'before'."""

    name = "naive"

    def build(self, prop: Property, ledger: FactLedger) -> str:
        return (
            "Write enticing marketing copy for this holiday rental. Make it "
            "sell.\n\n"
            f"Property: {prop.model_dump_json(indent=2)}\n\n"
            f"{_OUTPUT_CONTRACT}"
        )


class GroundedPromptStrategy(PromptStrategy):
    """Grounded. Supplies the allowed-facts ledger and forbids invention."""

    name = "grounded"

    def build(self, prop: Property, ledger: FactLedger) -> str:
        amenities = ", ".join(
            humanize_amenity(c) or "" for c in prop.amenities
        ).strip(", ")
        score_line = (
            f"average review score {ledger.review_score} from {ledger.review_count} reviews"
            if ledger.review_score is not None
            else "NO reviews yet — do not mention reviews, ratings, or guest opinions"
        )
        return f"""You write factual, grounded marketing copy for holiday rentals.

ALLOWED FACTS (the ONLY things you may assert):
- Type: {ledger.property_type}
- {ledger.bedrooms} bedroom(s), {ledger.bathrooms} bathroom(s), sleeps {ledger.max_guests}
- Location: {ledger.city}
- Amenities (use these exact concepts, do NOT upgrade them): {amenities or "none listed"}
- {score_line}

RULES:
- Every claim must trace to an allowed fact above.
- Do NOT invent proximity ("5 minutes to the beach"), neighbourhoods, or views.
- Do NOT upgrade amenities (e.g. broadband is not "gigabit fibre").
- Do NOT change the property type or the bedroom/bathroom/guest counts.
- If reviews are absent, say nothing about ratings or guest sentiment.
- You MAY reference guest sentiment only if reviews exist, and only as attributed
  ("guests mention ..."), never as objective fact.

{_OUTPUT_CONTRACT}"""


# ---------------------------------------------------------------------------
# Output parsing — robust to fenced / chatty model output.
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S)


def parse_generated(text: str) -> GeneratedContent:
    raw = text.strip()
    m = _FENCE_RE.search(raw)
    if m:
        raw = m.group(1)
    else:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end != -1:
            raw = raw[start : end + 1]
    data = json.loads(raw)
    return GeneratedContent.model_validate(data)


# ---------------------------------------------------------------------------
# Generation backends — the injected seam. real-vs-replay-vs-canned is a
# dependency swap. ReplayBackend is what makes the deliverable reproducible with
# zero API calls: it serves the committed real generations from the cache.
# ---------------------------------------------------------------------------


class GenerationBackend(ABC):
    @abstractmethod
    async def complete(self, prompt: str, key: str) -> str: ...


class LiveBackend(GenerationBackend):
    """Calls the real model via Inspect's injected model. Used ONCE to record."""

    def __init__(self, temperature: float = 0.0, cache: GenerationCache | None = None):
        self.temperature = temperature
        self.cache = cache

    async def complete(self, prompt: str, key: str) -> str:
        if self.cache is not None and self.cache.has(key):
            return self.cache.get(key)  # never re-bill an already-recorded key
        from inspect_ai.model import GenerateConfig, get_model

        result = await get_model().generate(
            prompt, config=GenerateConfig(temperature=self.temperature)
        )
        completion = result.completion
        if self.cache is not None:
            self.cache.put(key, completion)
        return completion


class ReplayBackend(GenerationBackend):
    """Serves committed generations from cache. No network, no key required."""

    def __init__(self, cache: GenerationCache):
        self.cache = cache

    async def complete(self, prompt: str, key: str) -> str:
        if not self.cache.has(key):
            raise KeyError(f"no cached generation for '{key}' — record it live first")
        return self.cache.get(key)


class CannedBackend(GenerationBackend):
    """Returns a fixed payload regardless of prompt. For zero-spend plumbing
    dry-runs (Phase 1) and for feeding deliberately-broken copy to scorers."""

    def __init__(self, payload: str):
        self.payload = payload

    async def complete(self, prompt: str, key: str) -> str:
        return self.payload


# ---------------------------------------------------------------------------
# Inspect solver
# ---------------------------------------------------------------------------


@solver
def generate_listing(strategy: PromptStrategy, backend: GenerationBackend) -> Solver:
    """Build the prompt from the property in metadata, get a completion from the
    injected backend, parse it, and stash structured output for the scorers."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        prop = Property.model_validate(state.metadata["property"])
        ledger = build_ledger(prop)
        prompt = strategy.build(prop, ledger)
        key = f"{prop.property_id}:{strategy.name}"

        completion = await backend.complete(prompt, key)
        state.output.completion = completion

        try:
            content = parse_generated(completion)
            state.store.set("content", content.model_dump())
            state.store.set("parse_ok", True)
        except Exception as exc:  # parsing failure is itself a finding
            state.store.set("parse_ok", False)
            state.store.set("parse_error", str(exc))
        state.store.set("strategy", strategy.name)
        return state

    return solve
