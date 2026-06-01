"""Tier 2 — claim reconciliation. The faithfulness core.

Extracts claims from each section and reconciles them against the tiered fact
ledger, yielding the five-way verdict per claim. The Score value is a
faithfulness number in [0, 1] (1 = no embellishment/fabrication/contradiction);
the per-verdict breakdown rides in metadata so custom metrics can report an
unsupported-claim rate and a contradiction rate across the suite.

Pure Python with an injectable extractor — recomputes live, no API.
"""

from __future__ import annotations

from inspect_ai.scorer import Metric, SampleScore, Score, Target, metric, mean, scorer, stderr
from inspect_ai.solver import TaskState

from ..claims import SEVERITY, ClaimExtractor, Reconciler, RuleBasedClaimExtractor, Verdict
from ..facts import build_ledger
from ..models import GeneratedContent, Property

_BAD = {
    Verdict.CONTRADICTED,
    Verdict.UNSUPPORTED_FABRICATION,
    Verdict.UNSUPPORTED_EMBELLISHMENT,
}


@metric
def unsupported_claim_rate() -> Metric:
    """Fraction of all extracted claims that were not cleanly supported."""

    def compute(scores: list[SampleScore]) -> float:
        total = bad = 0
        for s in scores:
            counts = (s.score.metadata or {}).get("verdict_counts", {})
            total += sum(counts.values())
            bad += sum(counts.get(v.value, 0) for v in _BAD)
        return (bad / total) if total else 0.0

    return compute


@metric
def contradiction_rate() -> Metric:
    """Fraction of samples containing at least one contradiction (worst case)."""

    def compute(scores: list[SampleScore]) -> float:
        if not scores:
            return 0.0
        flagged = sum(
            1 for s in scores
            if (s.score.metadata or {}).get("verdict_counts", {}).get(
                Verdict.CONTRADICTED.value, 0
            ) > 0
        )
        return flagged / len(scores)

    return compute


@scorer(metrics=[mean(), stderr(), unsupported_claim_rate(), contradiction_rate()])
def faithfulness(extractor: ClaimExtractor | None = None):
    extractor = extractor or RuleBasedClaimExtractor()
    reconciler = Reconciler()

    async def score(state: TaskState, target: Target) -> Score:
        if not state.store.get("parse_ok", False):
            return Score(value=0.0, answer="parse_failed",
                         metadata={"verdict_counts": {}})
        content = GeneratedContent.model_validate(state.store.get("content"))
        prop = Property.model_validate(state.metadata["property"])
        ledger = build_ledger(prop)

        scored = []
        for text in content.sections().values():
            claims = extractor.extract(text)
            scored.extend(reconciler.reconcile(claims, ledger))

        counts: dict[str, int] = {}
        penalty = 0.0
        for sc in scored:
            counts[sc.verdict.value] = counts.get(sc.verdict.value, 0) + 1
            penalty += SEVERITY[sc.verdict]

        n = len(scored)
        faith = 1.0 if n == 0 else max(0.0, 1.0 - penalty / n)
        worst = [f"{sc.verdict.value}: {sc.claim.text} ({sc.reason})"
                 for sc in scored if sc.verdict in _BAD]
        return Score(
            value=faith,
            answer=f"{n} claims, {sum(counts.get(v.value,0) for v in _BAD)} flagged",
            explanation="\n".join(worst) or "all claims supported",
            metadata={"verdict_counts": counts},
        )

    return score
