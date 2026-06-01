"""Full REAL recorded pass on the live model, honouring a budget profile.

Regenerates the entire committed set from scratch and writes the five committed `.eval`
logs. Existing cache + logs are backed up under investigation/ first (never deleted).

    uv run python scripts/record_live.py                      # HARD_CAP (default: haiku gen)
    uv run python scripts/record_live.py --profile soft_cap   # SOFT_CAP (sonnet gen)
    uv run python scripts/record_live.py --dry-run            # gates only, mock model, no spend

Pipeline (each gated; abort on failure so a hard budget can't be drained):
  0. mock-green gate  — offline scorers green on the current cache, before any spend
  1. smoke gate       — one fixture live (grounded + judge) must parse & score
  2. generation+judge — fixtures grounded(judge) + naive(judge); dimensional grounded +
                        naive (24 each, no judge); all via the profile's generation model
  3. judge validation — judge vs the human gold set, held-out test split

A shared cache means a key already recorded (e.g. the smoke fixture) is never re-billed.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from inspect_ai import eval as inspect_eval

from listing_evals.cache import DEFAULT_PATH, GenerationCache
from listing_evals.generation import LiveBackend, ReplayBackend
from listing_evals.profiles import get_profile
from listing_evals.tasks import (
    dimensional_eval_task,
    judge_validation_task,
    listing_eval_task,
)

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
INVEST = ROOT / "investigation"


def _scores(log) -> dict:
    out = {}
    if log.results:
        for s in log.results.scores:
            out[s.name] = {k: round(v.value, 3) for k, v in s.metrics.items()}
    return out


def _abort(msg: str) -> None:
    print(f"\n  ABORT: {msg}")
    sys.exit(1)


def mock_green_gate() -> None:
    """Prove the offline scoring pipeline is green on the current cache (mock model,
    no spend) BEFORE clearing it. Runs on grounded fixtures."""
    print("\n[0] mock-green gate (offline, no spend)")
    if not DEFAULT_PATH.exists():
        _abort("no generations cache to validate the harness against")
    log = inspect_eval(
        listing_eval_task(strategy_name="grounded", judge=False,
                          backend=ReplayBackend(GenerationCache())),
        model="mockllm/model", log_dir=str(LOGS / "_gate"), display="none",
    )[0]
    sc = _scores(log)
    print("    ", sc)
    if sc.get("deterministic_checks", {}).get("mean", 0) < 1.0 or \
       sc.get("faithfulness", {}).get("mean", 0) < 1.0:
        _abort("harness not green on the current cache")
    shutil.rmtree(LOGS / "_gate", ignore_errors=True)
    print("     gate passed.")


def backup() -> None:
    print("\n[*] backing up current cache + logs -> investigation/ (regenerate fresh)")
    INVEST.mkdir(exist_ok=True)
    if DEFAULT_PATH.exists():
        (INVEST / "prev-cache").mkdir(exist_ok=True)
        shutil.move(str(DEFAULT_PATH), str(INVEST / "prev-cache" / DEFAULT_PATH.name))
        print(f"     moved {DEFAULT_PATH.name} (cache now empty -> live calls)")
    old = sorted(LOGS.glob("*.eval"))   # top-level only, not scratch subdirs
    if old:
        (INVEST / "prev-logs").mkdir(exist_ok=True)
        for p in old:
            shutil.move(str(p), str(INVEST / "prev-logs" / p.name))
        print(f"     moved {len(old)} old log(s)")


def _run(task, profile, *, judge: bool, label: str, limit: int | None = None,
         log_dir: str | None = None):
    kw = dict(model=profile.generation_model,
              max_connections=profile.max_connections,
              log_dir=log_dir or str(LOGS), display="none")
    if judge:
        kw["model_roles"] = {"grader": profile.judge_model}   # name -> deferred init
    if limit is not None:
        kw["limit"] = limit
    log = inspect_eval(task, **kw)[0]
    print(f"     {label:26} {_scores(log)}")
    return log


def smoke_gate(profile, backend) -> None:
    print("\n[1] smoke gate — 1 fixture, grounded + live judge")
    # Write to a scratch dir, NOT logs/, so the 1-sample smoke never lands in the
    # committed set (its cached generation is still reused by the full pass below).
    log = _run(listing_eval_task(strategy_name="grounded", judge=True, backend=backend),
               profile, judge=True, label="smoke (grounded+judge)", limit=1,
               log_dir=str(LOGS / "_gate"))
    s = log.samples[0]
    if log.status != "success" or not s.store.get("parse_ok"):
        _abort("smoke fixture failed to generate/parse")
    shutil.rmtree(LOGS / "_gate", ignore_errors=True)
    print("     gate passed.")


def full_pass(profile, backend) -> None:
    print("\n[2] full generation + judge")
    _run(listing_eval_task(strategy_name="grounded", judge=True, backend=backend),
         profile, judge=True, label="fixtures grounded(judge)")
    _run(listing_eval_task(strategy_name="naive", judge=True, backend=backend),
         profile, judge=True, label="fixtures naive(judge)")
    _run(dimensional_eval_task(strategy_name="grounded", judge=False, backend=backend),
         profile, judge=False, label="dimensional grounded")
    _run(dimensional_eval_task(strategy_name="naive", judge=False, backend=backend),
         profile, judge=False, label="dimensional naive")

    print("\n[3] judge validation — held-out test split")
    _run(judge_validation_task(split="test"), profile, judge=True, label="judge-vs-human(test)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="hard_cap", choices=["hard_cap", "soft_cap"])
    ap.add_argument("--dry-run", action="store_true",
                    help="gates only, against the mock model; no backup, no spend")
    args = ap.parse_args()
    profile = get_profile(args.profile)
    print(f"profile = {profile.name}  gen={profile.generation_model}  "
          f"judge={profile.judge_model}  max_connections={profile.max_connections}")

    mock_green_gate()
    if args.dry_run:
        print("\n--dry-run: gate passed, skipping live pass.")
        return

    backup()
    cache = GenerationCache()                  # fresh (file moved) -> real calls
    backend = LiveBackend(temperature=profile.temperature, cache=cache)
    smoke_gate(profile, backend)               # its 1 entry is reused below, not re-billed
    full_pass(profile, backend)
    print(f"\nDONE. Real generations -> {DEFAULT_PATH}.  Five logs -> {LOGS}/")
    print("Browse: uv run inspect view --log-dir logs")


if __name__ == "__main__":
    main()
