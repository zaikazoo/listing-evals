"""Run profiles: one pipeline, two budget policies.

The brief's budget is hard-capped, so HARD_CAP is the default and shipped
profile. SOFT_CAP is a *relaxation* of it. This is configuration injected into
the runner, not a class hierarchy or a forked notebook: the pipeline, scorers,
fixtures, logs and replay path are identical between profiles. The profile only
governs how the single real generation pass is conducted — never what ships.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RunProfile:
    name: str

    # generation
    generation_model: str          # cheap under a hard cap
    temperature: float             # 0 for the recorded pass (cache stability)

    # budget guard rails for the live pass
    max_connections: int           # 1 = fail slow & visible under a hard cap
    retries: int                   # 0 = a retry storm can't drain a hard cap
    message_limit: int
    token_limit: int

    # workflow gates
    block_until_mock_green: bool   # hard cap: no live calls until mock pipeline passes
    require_smoke_test: bool       # hard cap: prove on 1 fixture before the full pass

    # judge & reliability
    judge_model: str
    judge_dev_subset: int          # iterate judge prompt on this many examples first
    reliability_n: int             # N repeats for factual-stability probe
    reliability_temperature: float # >0 by design — stability needs variance


HARD_CAP = RunProfile(
    name="hard_cap",
    generation_model="anthropic/claude-haiku-4-5",
    temperature=0.0,
    max_connections=1,
    retries=0,
    message_limit=4,
    token_limit=4000,
    block_until_mock_green=True,
    require_smoke_test=True,
    judge_model="anthropic/claude-sonnet-4-6",
    judge_dev_subset=8,
    reliability_n=3,
    reliability_temperature=0.7,
)

SOFT_CAP = RunProfile(
    name="soft_cap",
    generation_model="anthropic/claude-sonnet-4-6",
    temperature=0.0,
    max_connections=10,
    retries=2,
    message_limit=16,
    token_limit=16000,
    block_until_mock_green=False,
    require_smoke_test=False,
    judge_model="anthropic/claude-sonnet-4-6",
    judge_dev_subset=0,            # iterate freely on the full gold set
    reliability_n=8,
    reliability_temperature=0.7,
)

PROFILES = {"hard_cap": HARD_CAP, "soft_cap": SOFT_CAP}


def get_profile(name: str = "hard_cap") -> RunProfile:
    return PROFILES[name]
