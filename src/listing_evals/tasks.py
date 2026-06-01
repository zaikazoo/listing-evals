"""Inspect task definitions.

Two tasks:
  * `listing_eval_task` — generate copy for every fixture and score it across the
    three tiers (deterministic, faithfulness, judge).
  * `judge_validation_task` — run the judge against the human gold set and report
    TPR / TNR / balanced accuracy / Cohen's kappa. This is the task that makes
    the first one trustworthy.
"""

from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Target, scorer
from inspect_ai.solver import Generate, TaskState, solver

from .cache import GenerationCache
from .fixtures import all_fixtures
from .generation import (
    GenerationBackend,
    GroundedPromptStrategy,
    NaivePromptStrategy,
    PromptStrategy,
    ReplayBackend,
    generate_listing,
)
from .goldset import gold_split
from .metrics import balanced_accuracy, cohen_kappa, tpr, tnr
from .sampling import sample_properties
from .scorers import deterministic_checks, faithfulness, llm_judge


# ---------------------------------------------------------------------------
# Task 1: content evaluation
# ---------------------------------------------------------------------------


def _fixture_dataset() -> MemoryDataset:
    samples = []
    for f in all_fixtures():
        samples.append(
            Sample(
                input=f.prop.property_name,
                target="",  # faithfulness target is the ledger, built from metadata
                id=f.name,
                metadata={"property": f.prop.model_dump(), "probe": f.probe},
            )
        )
    return MemoryDataset(samples)


def _content_task(dataset, strategy_name, judge, backend) -> Task:
    """Shared builder: pick the prompt strategy, default to the offline replay
    backend, and assemble the three-tier scorer stack (judge optional)."""
    strategy: PromptStrategy = (
        NaivePromptStrategy() if strategy_name == "naive" else GroundedPromptStrategy()
    )
    backend = backend or ReplayBackend(GenerationCache())  # offline by default
    scorers = [deterministic_checks(), faithfulness()]
    if judge:
        scorers.append(llm_judge())
    return Task(dataset=dataset, solver=generate_listing(strategy, backend), scorer=scorers)


@task
def listing_eval_task(
    strategy_name: str = "grounded",
    judge: bool = True,
    backend: GenerationBackend | None = None,
) -> Task:
    return _content_task(_fixture_dataset(), strategy_name, judge, backend)


# ---------------------------------------------------------------------------
# Task 1b: representative (dimensionally-sampled) content evaluation
# ---------------------------------------------------------------------------


def _sampled_dataset(n: int) -> MemoryDataset:
    samples = []
    for sp in sample_properties(n):
        samples.append(
            Sample(
                input=sp.prop.property_name,
                target="",
                id=f"dim_{sp.prop.property_id}",
                metadata={"property": sp.prop.model_dump(), "probe": sp.descriptor},
            )
        )
    return MemoryDataset(samples)


@task
def dimensional_eval_task(
    strategy_name: str = "grounded",
    judge: bool = False,
    backend: GenerationBackend | None = None,
    n: int = 24,
) -> Task:
    """Same pipeline as `listing_eval_task`, but the dataset is a dimensionally
    sampled cross-section of properties rather than the adversarial fixtures —
    so the numbers describe representative, not worst-case, behaviour."""
    return _content_task(_sampled_dataset(n), strategy_name, judge, backend)


# ---------------------------------------------------------------------------
# Task 2: judge validation
# ---------------------------------------------------------------------------


def _gold_dataset(split: str = "test") -> MemoryDataset:
    samples = []
    for i, g in enumerate(gold_split(split)):
        samples.append(
            Sample(
                input=g.note,
                target=g.human_label,
                id=f"{split}_{i}",
                metadata={
                    "property": g.prop.model_dump(),
                    "content": g.content.model_dump(),
                    "human_label": g.human_label,
                    "category": g.category,
                    "split": split,
                },
            )
        )
    return MemoryDataset(samples)


@solver
def _load_gold_content():
    """Place the pre-written gold copy where the judge scorer expects it."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.store.set("content", state.metadata["content"])
        state.store.set("parse_ok", True)
        return state

    return solve


@scorer(metrics=[tpr(), tnr(), balanced_accuracy(), cohen_kappa()])
def judge_vs_human(model_role: str = "grader"):
    """Run the judge, compare to the human label, carry both into metadata."""
    judge = llm_judge(model_role=model_role)

    async def score(state: TaskState, target: Target) -> Score:
        inner = await judge(state, target)  # type: ignore[operator]
        judge_label = "PASS" if inner.value == 1.0 else "FAIL"
        truth = target.text.upper()
        return Score(
            value=1.0 if judge_label == truth else 0.0,
            answer=judge_label,
            explanation=inner.explanation,
            metadata={"judge": judge_label, "truth": truth},
        )

    return score


@task
def judge_validation_task(split: str = "test") -> Task:
    """Validate the judge against the human gold set.

    `split` selects the gold partition: iterate the judge prompt on 'dev', then
    report once on the held-out 'test' (study-guide discipline). 'all' uses everything.
    """
    return Task(
        dataset=_gold_dataset(split),
        solver=_load_gold_content(),
        scorer=judge_vs_human(),
    )
