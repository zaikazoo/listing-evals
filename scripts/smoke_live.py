"""Smoke-test the LIVE path on a single fixture before any billed pass.

This honours the HARD_CAP "prove on 1 fixture first" gate: it exercises the full
LiveBackend -> get_model -> parse -> cache -> .eval-log path end to end, but on
exactly one sample.

Two modes:

  --mock   zero spend, zero key. Runs against `mockllm/model` and a THROWAWAY
           cache in a temp dir, so the committed generations are never touched.
           Proves the wiring (the model call still won't return valid JSON, so
           you should expect a parse failure — that's the plumbing working).

  (real)   the default. Uses the HARD_CAP generation model, the live judge as
           the `grader` role, and the committed on-disk cache. Needs
           ANTHROPIC_API_KEY in .env. Writes to logs/smoke/ so it never clobbers
           the committed top-level logs.

Usage:
  uv run python scripts/smoke_live.py --mock      # no key, no spend
  uv run python scripts/smoke_live.py             # one real generation + judge
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from inspect_ai import eval as inspect_eval

from listing_evals.cache import GenerationCache
from listing_evals.generation import LiveBackend
from listing_evals.profiles import get_profile
from listing_evals.tasks import listing_eval_task


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="dry-run the wiring, no key/spend")
    args = ap.parse_args()
    profile = get_profile("hard_cap")

    if args.mock:
        tmp = Path(tempfile.mkdtemp()) / "throwaway.json"
        backend = LiveBackend(temperature=profile.temperature, cache=GenerationCache(tmp))
        logs = inspect_eval(
            listing_eval_task(strategy_name="grounded", judge=False, backend=backend),
            model="mockllm/model",
            limit=1,                 # smoke: one fixture only
            log_dir="logs/smoke",
        )
    else:
        backend = LiveBackend(temperature=profile.temperature, cache=GenerationCache())
        logs = inspect_eval(
            listing_eval_task(strategy_name="grounded", judge=True, backend=backend),
            model=profile.generation_model,
            # Pass the role as a NAME, not a constructed Model: this defers client
            # init into eval(), which loads .env first. Constructing it here would
            # require ANTHROPIC_API_KEY before .env is read.
            model_roles={"grader": profile.judge_model},
            limit=1,                 # smoke: one fixture only
            log_dir="logs/smoke",
        )

    log = logs[0]
    print(f"\nstatus={log.status}  model={log.eval.model}  samples={log.eval.dataset.samples}")
    if log.results:
        for s in log.results.scores:
            print(f"  {s.name}: " + ", ".join(f"{k}={v.value:.3f}" for k, v in s.metrics.items()))
    sample = log.samples[0] if log.samples else None
    if sample is not None:
        print(f"\nparse_ok={sample.store.get('parse_ok')}")
        print("completion (first 200 chars):")
        print("  " + (sample.output.completion or "")[:200].replace("\n", " "))


if __name__ == "__main__":
    main()
