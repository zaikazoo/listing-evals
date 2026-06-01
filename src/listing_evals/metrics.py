"""Judge-validation metrics.

A judge is untrustworthy until measured against human labels. Agreement alone is
misleading (a judge that always says PASS scores high when failures are rare),
so we report TPR and TNR separately, plus Cohen's kappa. These operate on scores
whose metadata carries both the judge prediction and the human truth.

Convention: PASS is the positive class.
"""

from __future__ import annotations

from inspect_ai.scorer import Metric, SampleScore, metric


def _pairs(scores: list[SampleScore]) -> list[tuple[str, str]]:
    out = []
    for s in scores:
        md = s.score.metadata or {}
        if "judge" in md and "truth" in md:
            out.append((md["judge"].upper(), md["truth"].upper()))
    return out


@metric
def tpr() -> Metric:
    """P(judge=PASS | truth=PASS) — catches real passes."""

    def compute(scores: list[SampleScore]) -> float:
        p = _pairs(scores)
        tp = sum(1 for j, t in p if t == "PASS" and j == "PASS")
        fn = sum(1 for j, t in p if t == "PASS" and j == "FAIL")
        return tp / (tp + fn) if (tp + fn) else 0.0

    return compute


@metric
def tnr() -> Metric:
    """P(judge=FAIL | truth=FAIL) — catches real failures."""

    def compute(scores: list[SampleScore]) -> float:
        p = _pairs(scores)
        tn = sum(1 for j, t in p if t == "FAIL" and j == "FAIL")
        fp = sum(1 for j, t in p if t == "FAIL" and j == "PASS")
        return tn / (tn + fp) if (tn + fp) else 0.0

    return compute


@metric
def balanced_accuracy() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        p = _pairs(scores)
        tp = sum(1 for j, t in p if t == "PASS" and j == "PASS")
        fn = sum(1 for j, t in p if t == "PASS" and j == "FAIL")
        tn = sum(1 for j, t in p if t == "FAIL" and j == "FAIL")
        fp = sum(1 for j, t in p if t == "FAIL" and j == "PASS")
        tpr_v = tp / (tp + fn) if (tp + fn) else 0.0
        tnr_v = tn / (tn + fp) if (tn + fp) else 0.0
        return (tpr_v + tnr_v) / 2

    return compute


@metric
def cohen_kappa() -> Metric:
    """Agreement between judge and human, corrected for chance."""

    def compute(scores: list[SampleScore]) -> float:
        p = _pairs(scores)
        n = len(p)
        if n == 0:
            return 0.0
        po = sum(1 for j, t in p if j == t) / n
        j_pass = sum(1 for j, _ in p if j == "PASS") / n
        t_pass = sum(1 for _, t in p if t == "PASS") / n
        pe = j_pass * t_pass + (1 - j_pass) * (1 - t_pass)
        return (po - pe) / (1 - pe) if (1 - pe) else 0.0

    return compute
