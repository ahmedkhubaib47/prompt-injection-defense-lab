# Contributing

Thanks for your interest. This is a research simulation project; the
most valuable contributions are ones that keep its claims honest.

## Ground rules

- **Benign payloads only.** Attack cases must aim at marker strings, a
  fake canary, or fake tools. Do not add payloads designed to cause
  real-world harm or to extract real credentials from real systems.
- **Label assumptions as assumptions.** Simulator parameters are not
  measurements. If you change a susceptibility value, say why in the
  commit message and re-run the sensitivity sweep.
- **Keep results reproducible.** All randomness must be seeded and
  keyed per case/stage. Regenerate `results/` with
  `python scripts/run_experiments.py` and `data/corpus.jsonl` with
  `python scripts/build_corpus.py` after any corpus or parameter
  change, and update README numbers to match.
- **Benign controls matter.** New attack categories should come with
  hard benign controls that look similar, so false-positive costs stay
  visible.

## Development

```bash
python -m pytest tests -q
python scripts/run_experiments.py
```

The package uses only the Python standard library (3.10+); pytest is
the only development dependency. New defenses should be implemented as
real transformations or gates in `defenses.py`, toggled through
`DefenseConfig`, with unit tests for both their blocking behavior and
their known evasions.
