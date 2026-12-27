# Changelog

## v0.1.0 — 2026-12-27

Initial release.

- Attack taxonomy with 11 categories across direct injection, indirect
  injection, RAG poisoning, exfiltration, and tool-use hijack
  (`docs/taxonomy.md`).
- Labeled corpus of 230 cases (170 attacks, 60 benign controls
  including hard benign), generated transparently from templates in
  `corpus.py` and exported to `data/corpus.jsonl`. All payloads are
  benign in effect (marker strings, a fake canary, fake tools).
- Deterministic mock LLM simulator with explicit susceptibility
  parameters and seeded, per-stage random draws; no live model is
  called.
- Six composable defenses: spotlighting/delimiting, canary tokens,
  instruction hierarchy, output filtering, privilege separation (tool
  gate + quarantined reader), and input sanitization.
- Mock TF-IDF RAG pipeline with a corpus-poisoning sweep over planted
  document count and defense configuration.
- Experiment harness reporting ASR with bootstrap confidence
  intervals, benign false-positive rate, per-category breakdowns, and
  a susceptibility sensitivity sweep; results in `results/`.
- 53 tests covering defense transforms, canary detection, hierarchy
  framing, RAG rank shift, harness determinism, and benign controls.
