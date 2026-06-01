# Listing Evals — evaluation-first content generation for vacation rentals

A pipeline that turns structured property data into marketing copy, built **evals
first**: the evaluation suite is the primary artifact, and the generator is iterated
until it passes. The whole thing **runs offline with no API key** by default.

```bash
uv sync                      # installs into .venv (Python 3.13)
uv run pytest                # 39 tests, pure-Python core + DI/mocking demo
uv run jupyter lab evals.ipynb   # the main deliverable; runs offline end-to-end
```

---

## Approach

The guiding judgement is that for rental copy, **faithfulness dominates fluency**. A
polished sentence that invents a sea view is worse than a clumsy one that doesn't,
because the invented claim is what produces a refund, a one-star review, or a
compliance problem. So the suite is organised around a single question asked many
ways: *can every claim in the copy be traced to the input data?*

Three ideas carry that:

**1. A trust-tiered fact ledger.** Input fields are not equally trustworthy, so the
pipeline never scores against the raw object — it scores against a ledger that sorts
every fact into one of three tiers:

- **HARD** — exact, verifiable facts (counts, amenities, review score, type,
  policies). Contradicting one is the worst failure.
- **SENTIMENT** — guest-review text. May be echoed only as *attributed* sentiment
  ("guests mention ..."), never laundered into asserted fact.
- **SOFT** — owner free-text. Flavour only; inflated by nature.

A claim with no backing in any tier is fabrication. This tiering is the core of the
design: "supported" means something different depending on which tier a claim leans
on, and most subtle failures (e.g. promoting a review's passing mention of a pool
into a guaranteed amenity) are exactly tier confusions.

**2. A per-claim, five-way verdict.** Faithfulness is scored at the level of the
individual claim, not the whole output: `SUPPORTED`, `SUPPORTED_AS_SENTIMENT`,
`UNSUPPORTED_EMBELLISHMENT`, `UNSUPPORTED_FABRICATION`, `CONTRADICTED`. The vocabulary
is what lets the suite distinguish a flat lie from a mild over-reach from laundered
sentiment, and weight them differently.

**3. A validated judge.** The one tier that needs an LLM — tone and sentiment
laundering — is itself measured against a hand-labelled gold set (60 items, balanced),
split **train / dev / test**: the prompt is iterated on `dev` and reported **once** on
the held-out `test`, with TPR and TNR *separately* plus Cohen's kappa. A judge whose
error rates are unknown is treated as untrusted. This is not a formality: the first
version scored **TPR = 0** (it failed every clean-but-plain listing on an over-strict
tone bar), the validation task caught it, the prompt was recalibrated, and it now reaches
**κ ≈ 0.93 on the held-out test** — with one documented, reproducible failure mode (it
occasionally over-flags legitimate *attributed* sentiment as laundering). Judge fails its
own eval → fix → re-validate is the same loop applied to the judge. And because its error
rates are *known*, the judge's observed pass rate is **de-biased** — the `judgy` library
applies the Rogan-Gladen correction + a bootstrap CI to recover the generator's *true*
pass rate (e.g. naive copy: observed **0.81 → corrected 0.88**, 95% CI [0.81, 1.00]),
rather than reporting the raw judge number naively.

### The harness: three tiers, cheapest first

1. **Deterministic checks** — structural/compliance SLOs (length, counts, no leaked
   internal codes, no markdown/HTML/artifacts). Pure Python.
2. **Claim reconciliation** — the faithfulness core above, with custom metrics for an
   unsupported-claim rate and a contradiction rate. Pure Python.
3. **LLM-as-judge** — only for what rules can't see. Needs a model.

### Two datasets: adversarial fixtures + dimensional sampling

The suite scores on two complementary datasets. **16 adversarial fixtures**
(`fixtures.py`) each pin one variable to an extreme to isolate a single failure mode —
excellent regression coverage, but worst-case, not typical. **Dimensional sampling**
(`sampling.py`) complements them: it deterministically samples combinations across
`property_type × size × review_state × amenity_count × policy × city` and builds a
representative cross-section (offline, no LLM — the input is structured data, not a
free-text query). The contrast is informative: naive copy scores faithfulness **0.64**
on the traps but **0.94** on the representative spread, while grounded holds at **1.0**
on both — so the fixtures concentrate failure by design, and the sample shows the
typical case.

### One pipeline, two budget profiles

The budget is hard-capped, so `HARD_CAP` is the default and shipped profile;
`SOFT_CAP` only *relaxes* it. This is a single frozen-dataclass `RunProfile` injected
into the runner — **not** a forked notebook or a class hierarchy. The pipeline,
scorers, fixtures, logs and replay path are identical between profiles; the profile
only governs how the one real generation pass is conducted (model choice, concurrency,
retries, workflow gates, reliability sweep size). Demonstrating configuration
injection *is* part of the point.

### Design choices worth calling out

- **Dependency injection** at three seams: the generation backend
  (live / replay / canned), the claim extractor (rule-based / LLM), and the fact
  sources that compose the ledger. Real-vs-mock is a dependency swap, not a code
  change.
- **Inheritance where it encodes domain logic**, not for decoration: the `FactSource`
  trust-tier hierarchy, the `PromptStrategy` hierarchy (naive vs grounded), and the
  `GenerationBackend` hierarchy.
- **An adapter boundary**: only `models.py` knows the wire schema. Everything else
  consumes the flattened ledger, so a schema change touches one module plus fixtures.

---

## How to run

### Offline (default — no key, no network)

The notebook and the deterministic + faithfulness evals reproduce fully offline. They
replay a committed cache of generations and recompute the pure-Python scorers live.

```bash
uv sync
uv run jupyter lab evals.ipynb        # run all cells top to bottom
# or run the evals headless (writes to a scratch dir, never the committed logs/):
uv run python -c "from inspect_ai import eval; from listing_evals.tasks import listing_eval_task; \
eval(listing_eval_task(strategy_name='grounded', judge=False), model='mockllm/model', log_dir='logs/_recompute')"
```

### Reading the committed logs

`logs/` holds **five** real Inspect `.eval` runs — the results the suite is scored on:

| Task (in the log) | What it is | Headline numbers |
|---|---|---|
| `listing_eval_task` grounded (judge) | grounded copy, 16 adversarial fixtures, all 3 tiers | det 1.0 · faith 1.0 · **judge 1.0** |
| `listing_eval_task` naive (judge) | the "before" baseline, 16 fixtures, all 3 tiers | det 0.84 · faith 0.64 · judge obs 0.81 (true 0.88) |
| `dimensional_eval_task` grounded | grounded over the 24-property representative sample | det 1.0 · faith 1.0 |
| `dimensional_eval_task` naive | naive over the representative sample | det 0.83 · faith 0.94 · contra 0.25 |
| `judge_validation_task` | judge vs human gold, **held-out test** (n=28) | **TPR 0.93 · TNR 1.0 · κ 0.93** |

**Interactive (browser):**

```bash
uv run inspect view --log-dir logs        # opens the Inspect log viewer
```

In the viewer, each sample shows its input property, the generated copy, and every
scorer's value with a human-readable `explanation` (e.g. *which* claims were flagged and
why), plus token usage and the model/params used.

**Headless (no browser)** — read the scores straight from the logs:

```bash
uv run python -c "
from inspect_ai.log import list_eval_logs, read_eval_log
for p in list_eval_logs('logs', recursive=False):   # the 5 committed logs
    log = read_eval_log(p, header_only=True)
    scores = {s.name: {k: round(v.value, 3) for k, v in s.metrics.items()}
              for s in log.results.scores}
    print(log.eval.task.split('/')[-1], log.eval.task_args.get('strategy_name'), scores)
"
```

(Use `read_eval_log(p)` without `header_only` to walk per-sample inputs, outputs and
explanations.) Note: deterministic + faithfulness also **recompute live** when you run
the notebook (pure Python, no key); only the judge numbers must be *read* from the
`judge_validation_task` log, because the judge needs a model.

### Live runs (gated, require a funded key)

Generation and the LLM judge need a real model. Copy `.env.example` to `.env` and
paste your own `ANTHROPIC_API_KEY`. You do **not** need to do this to reproduce any
number in the notebook — it is only for *re-recording* the committed cache and logs
from scratch.

```bash
uv run python scripts/smoke_live.py        # one fixture, proves the live path (~cents)
uv run python scripts/record_live.py       # full re-record: real generations + judge logs
uv run python scripts/record_live.py --dry-run   # gates only, mock model, no spend
```

`record_live.py` honours the `HARD_CAP` profile (cheap model, `max_connections=1`, no
retries, mock-green gate, single smoke test first) so a hard budget can't be drained,
and backs up whatever it replaces into `investigation/` (gitignored) rather than
deleting it. You can also flip `RUN_LIVE_JUDGE = True` in the notebook to re-run just
the judge validation.

---

## Reproducibility boundary (please read)

The grader reproduces real results **without any API access**, but it's worth being
precise about which numbers come from where:

| Layer | Reproduces offline? | How |
|---|---|---|
| Deterministic checks | yes, live recompute | pure Python, no model |
| Claim reconciliation (faithfulness) | yes, live recompute | pure Python, no model |
| Generated copy | yes, replayed | **real** model output, served from the committed cache by `ReplayBackend` |
| LLM-judge results | yes, read from log | the committed `.eval` log holds the real judge predictions; the notebook reads them |

So when you run the notebook, the deterministic and faithfulness numbers are computed
*on your machine, right now*; the generations are replayed from the committed cache;
and the judge's predictions are read out of the committed `.eval` log and the
TPR/TNR/κ metrics recomputed on them live. Every number shown reproduces with **no API
key** — the key is only needed to *re-record* the cache and logs.

**Provenance.** The committed `data/generations.json` is **real model output** — one
`LiveBackend` pass over all 16 fixtures × {naive, grounded} via `scripts/record_live.py`
(`claude-haiku-4-5` generation, `claude-sonnet-4-6` judge). The cache key is
`{property_id}:{strategy}`; `ReplayBackend` serves it thereafter. `scripts/seed_generations.py`
remains only as an offline fallback that can regenerate a templated cache with no key.

---

## How AI was used

This submission was built in close partnership with an AI assistant (Claude), and it's
fair to be specific about the split. I set the direction and made the judgement calls —
the trust-tier ledger, the five-way verdict, judge-validation-as-a-task, the
adversarial-vs-dimensional dataset split, "accept a *measured* judge over a suspicious
1.0", the strict-vs-optional schema decisions — and reviewed every step, catching issues
and steering the trade-offs. The assistant did the bulk of the implementation: wiring the
Inspect harness, the scorers, the generation backends, the dimensional sampler, the gold
set and its train/dev/test splits, the tests, and the notebook narrative; it also
diagnosed the judge miscalibration (the **TPR = 0** finding) and proposed designs I
accepted, modified, or rejected. In short: **human-directed, heavily AI-implemented** —
the reasoning and the decisions are mine; the assistant accelerated the build and
pressure-tested it against failure cases.

---

## What I'd do next

Time-boxed; this is the ordered backlog if continued:

1. **Real human-labelled gold traces** — the 60-item gold set is constructed and
   rubric-labelled (it measures *judge-vs-rubric* agreement); swapping in labelled
   production copy, and growing it, is the first upgrade for tighter TPR/TNR confidence.
2. **Close the laundering recall gap** — add an amenity-presence reconciliation rule so
   "claims amenity X" with no HARD backing is caught by the cheap tier (today only the
   judge can), and tighten the judge's attributed-vs-asserted boundary (its one
   documented failure mode — it over-flags some legitimate attributed sentiment).
3. **Proximity via geocoding** — use the lat/long already in the schema to turn "5 min
   to the beach" from always-fabrication into a *checkable* hard fact.
4. **Image–text consistency via vision** — check "sea view"/"terrace" claims against
   `image_urls` with a vision model.

---

## Layout

```
src/listing_evals/
  models.py          Pydantic schema + GeneratedContent      (the adapter boundary)
  vocab.py           internal-code -> canonical name maps      (no-upgrade discipline)
  facts.py           FactSource trust-tier hierarchy -> ledger
  claims.py          5-way verdict, extractor + reconciler
  fixtures.py        16 adversarial fixtures (the worst-case dataset)
  sampling.py        deterministic dimensional sampler (the representative dataset)
  goldset.py         60-item human-labelled gold set + train/dev/test split
  profiles.py        RunProfile: HARD_CAP (default) / SOFT_CAP
  cache.py           on-disk generation cache (replay source)
  generation.py      prompt strategies + generation backends + solver
  metrics.py         TPR / TNR / balanced accuracy / Cohen's kappa
  scorers/           deterministic | reconciliation | judge
  tasks.py           listing_eval_task, dimensional_eval_task, judge_validation_task
tests/               39 tests (incl. DI/mocking demo, sampler + split coverage)
scripts/
  record_live.py     one gated LiveBackend pass: real generations + judge logs
  smoke_live.py      single-fixture live smoke test (--mock for zero-spend dry run)
  naive_probe.py     inspect real naive/grounded output on a few fixtures
  seed_generations.py  offline fallback: regenerate a templated cache, no key
logs/                committed .eval logs (the real results)
data/generations.json  the committed cache of real generations (replay source)
evals.ipynb          the primary deliverable
```

`investigation/` is gitignored scratch (diagnostic logs, backups of anything a
re-record replaces); it is never part of the submission.

## Security

`.env` is gitignored and the committed `logs/` and `data/` contain no secrets — only
synthetic property data, real generated copy, and scorer outputs. The API key is read
from the environment at runtime and never written to disk.
