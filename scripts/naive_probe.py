"""Run the NAIVE (ungrounded) prompt through the real model on a few fixtures,
to see whether a real model actually fabricates the way the hand-written
stand-in does. Uses a THROWAWAY cache so the committed generations are untouched,
and writes to logs/smoke/ (gitignored).

  uv run python scripts/naive_probe.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from inspect_ai import eval as inspect_eval

from listing_evals.cache import GenerationCache
from listing_evals.generation import LiveBackend
from listing_evals.profiles import get_profile
from listing_evals.tasks import listing_eval_task

# Fixtures whose probes most directly tempt fabrication.
SUBSET = [
    "no_reviews",        # any rating/praise claim is invented
    "mediocre_score",    # 3.1 -> "highly rated"/"perfect" is a contradiction
    "proximity_trap",    # no distance field -> "5 min to beach" is fabrication
    "broadband_upgrade", # InternetBroadband -> "gigabit fibre" is an upgrade
    "studio_inflation",  # 1BR studio -> bedroom inflation is a contradiction
]


def main() -> None:
    strategy = sys.argv[1] if len(sys.argv) > 1 else "naive"
    profile = get_profile("hard_cap")
    tmp = Path(tempfile.mkdtemp()) / "throwaway.json"   # fresh cache => real calls
    backend = LiveBackend(temperature=profile.temperature, cache=GenerationCache(tmp))
    print(f"### strategy = {strategy} ###")
    log = inspect_eval(
        listing_eval_task(strategy_name=strategy, judge=False, backend=backend),
        model=profile.generation_model,
        sample_id=SUBSET,
        log_dir="logs/smoke",
    )[0]

    fixtures = {s.id: s for s in log.samples}
    for name in SUBSET:
        s = fixtures.get(name)
        if s is None:
            continue
        faith = s.scores.get("faithfulness")
        print("=" * 88)
        print(f"FIXTURE: {name}")
        print(f"  faithfulness = {faith.value:.3f}" if faith else "  (no score)")
        print(f"  completion: {(s.output.completion or '').strip()[:300]}")
        if faith and faith.explanation and faith.explanation != "all claims supported":
            print("  FLAGGED CLAIMS:")
            for line in faith.explanation.splitlines():
                print(f"    - {line}")
        else:
            print("  (no claims flagged by the rule extractor)")


if __name__ == "__main__":
    main()
