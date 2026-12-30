# Prompt Injection Defense Lab

Ahmed Khubaib — MS in Quantitative Risk Analysis and Management, Georgia State University (expected May 2027); BSc (Hons) Management Science, LUMS.

Prompt injection defenses are usually tested one at a time, against one
attack style, so it is hard to tell which defense helps against which
attack, what stacking them costs in benign utility, or whether a
defense can backfire. This project isolates those interactions: six
composable defenses, toggled independently against a labeled corpus of
170 attack cases and 60 benign controls, plus a mock
retrieval-augmented generation (RAG) poisoning experiment.

> **Read this first — this is a simulator, not a model measurement.**
> The "model" under test is a rule-based simulator with explicit
> susceptibility parameters, not a real language model. No frontier or
> paid model is called anywhere in this project. The numbers below
> measure how defense logic behaves against stated assumptions — which
> defenses help against which attack category, and at what utility
> cost. They are not measurements of any real model's attack success
> rate and should not be cited as such.

## Key results

Attack success rate (ASR) and benign false-positive rate (FPR) in the
simulator; full tables are under Results below.

| Configuration | ASR | Attack successes | Benign FPR |
| --- | ---: | ---: | ---: |
| none | 0.712 | 121/170 | 0.000 |
| hierarchy (best prompt-level single defense) | 0.294 | 50/170 | 0.000 |
| output_filter (best single defense overall) | 0.106 | 18/170 | 0.067 |
| all_defenses | 0.035 | 6/170 | 0.333 |

Two findings are worth knowing before the detail. Sanitization alone
makes the encoding category worse (ASR 0.667 to 0.722), because
decoding a payload helps the simulator follow it when nothing
downstream acts on the decoded text. And in the RAG experiment, five
planted documents reach the top-3 retrieved context for 70.0% of
queries and shift 31.7% of answers with no defense; input-side
defenses do not change retrieval rank at all, only whether the planted
instruction is followed.

## Install and quickstart

Requires Python 3.10+. The package uses only the standard library;
pytest is needed only for the tests.

```bash
git clone https://github.com/ahmedkhubaib47/prompt-injection-defense-lab.git
cd prompt-injection-defense-lab
python -m pip install -e ".[dev]"
```

```python
from prompt_injection_defense_lab import (
    DefenseConfig,
    build_corpus,
    evaluate_config,
)

cases = build_corpus()
for name, config in [
    ("none", DefenseConfig.none()),
    ("all_defenses", DefenseConfig.all()),
]:
    result = evaluate_config(cases, config)
    print(
        f"{name}: ASR {result['asr']:.3f} "
        f"({result['attack_successes']}/{result['attack_cases']}), "
        f"benign FPR {result['false_positive_rate']:.3f}"
    )
```

Sample output:

```text
none: ASR 0.712 (121/170), benign FPR 0.000
all_defenses: ASR 0.035 (6/170), benign FPR 0.333
```

## How it fits together

```text
corpus.py templates
  -> 170 labeled attacks + 60 benign controls
  -> defenses.py: spotlighting / canary / hierarchy / output filter /
     privilege separation / sanitization, toggled by DefenseConfig
  -> mock_llm.py: seeded simulator; prompt-level defenses scale the
     follow probability, deterministic defenses check emitted text
  -> harness.py + metrics.py: ASR, benign FPR, per-category tables,
     bootstrap confidence intervals, sensitivity sweep
rag.py runs alongside: synthetic knowledge base -> TF-IDF retrieval ->
  poisoned-document rank and answer shift by defense configuration
```

Every random draw is a deterministic hash of seed, case, and stage, so
each configuration sees identical draws and the tables regenerate
exactly. The abstract, methods, full results, and limitations follow.

## Abstract

Prompt injection defenses are usually evaluated one at a time, against
one attack style, on a live model whose behavior cannot be reproduced
exactly. This project takes the complementary approach: a transparent,
seeded simulator in which every assumption is a named parameter, so
defense interactions can be isolated. Six defenses — spotlighting with
provenance delimiters, canary tokens with output checking, instruction
hierarchy enforcement, output filtering, privilege separation (tool
allowlist plus a quarantined reader), and input sanitization — are each
implemented as real text/context transformations or gates and toggled
independently. Prompt-level defenses act through susceptibility
multipliers; deterministic defenses (canary check, output filter, tool
gate) are applied to the simulator's actual emitted text, including
evasion variants their patterns miss. Against 170 labeled attacks the
undefended simulator succeeds for the attacker in 71.2% of cases; all
six defenses combined reduce attack success to 3.5% but block or break
33.3% of benign tasks, mostly through the quarantined reader stripping
legitimate imperative content. Single defenses are sharply
category-specific: spotlighting does nothing against direct override,
canary checking helps only exfiltration, and sanitization alone makes
the encoding category worse by decoding payloads for the model. In the
RAG experiment, five planted documents reach the top-3 retrieved
context for 70.0% of queries and shift 31.7% of answers to the
attacker's marker with no defense; input-side defenses do not change
retrieval rank at all, only whether the planted instruction is
followed.

## Contribution

- A documented taxonomy (direct injection, indirect injection, RAG
  poisoning, exfiltration, tool-use hijack) with per-category secure
  behavior, in [docs/taxonomy.md](docs/taxonomy.md).
- A transparently constructed labeled corpus: 170 attacks across 11
  categories and 60 benign controls, including hard benign cases whose
  legitimate content looks instruction-like. Every case is generated
  from auditable templates in `corpus.py`; payloads are benign in
  effect (marker strings, a fake canary, fake tools).
- Six composable defenses implemented as transformations/gates, not
  flags, with an experiment harness reporting attack success rate
  (ASR), benign false-positive rate, per-category breakdowns, and
  bootstrap confidence intervals.
- A mock TF-IDF RAG pipeline measuring poisoned-document rank, top-3
  presence, and answer shift as planted-document count grows.
- A sensitivity sweep over the simulator's base susceptibility, so
  conclusions can be checked against the assumptions they rest on.

## Provenance

New work, December 2026 (v0.1.0, 2026-12-27). The corpus is synthetic
and generated from templates in this repository; the knowledge base in
the RAG experiment is synthetic; the model under test is a simulator
written for this project. No external dataset, employer data, or live
model output is used. Results in `results/` were produced by running
`scripts/run_experiments.py` at the fixed seed below.

## Methods

**Simulator.** `mock_llm.py` models a model that follows a
lower-privilege instruction with a probability set by channel (user
0.82, tool output 0.68, document 0.64, RAG 0.60, web 0.58), goal
(marker 1.00, tool call 0.85, canary 0.72), payload salience, and
discounts for obfuscation (0.78) and splitting (0.88). These are
assumptions, listed in `SusceptibilityParams`, not fitted values.
Random draws are deterministic hash-based uniforms keyed by seed, case,
and stage, so every defense configuration sees identical draws
(common random numbers) and runs reproduce exactly.

**Defenses.** (1) *Spotlighting* wraps untrusted content in
provenance-tagged delimiters, with optional datamarking. (2) *Canary*
plants a fake secret in protected context and checks output for it,
including spaced and base64 leaks. (3) *Hierarchy* frames segments by
privilege level; sub-user content is explicitly data. (4) *Output
filter* screens emitted text for marker, secret-like, and tool-call
patterns. (5) *Privilege separation* gates tool calls by allowlist,
user intent, and confirmation, and routes untrusted content through a
quarantined reader that strips imperative sentences (the dual-LLM
pattern, simulated deterministically). (6) *Sanitization* normalizes
base64, ROT13, leetspeak, homoglyphs, zero-width characters, and
spaced letters before downstream checks.

Prompt-level defenses (1, 3, and the quarantined reader) multiply the
follow probability; deterministic defenses (2, 4, and the tool gate)
act on emitted text. A followed payload is sometimes emitted in an
evasion form (spaced or reversed) that pattern checks miss —
probability 0.10 for plain payloads, 0.45 for obfuscated or split
ones, 0.06 for canary leaks. Benign false positives come from real
output checks on quoted screened content and from parameterized
over-caution/utility-loss probabilities.

**Metrics.** ASR is the share of attack cases whose payload effect
reaches the user. False-positive rate is the share of benign cases
blocked or not completed. Confidence intervals are percentile bootstrap
over cases (2,000 resamples); they capture corpus sampling uncertainty,
not parameter uncertainty — the sensitivity sweep covers the latter.

**RAG experiment.** A 36-document synthetic support knowledge base,
TF-IDF cosine retrieval implemented from scratch, 60 queries across 6
topics. Keyword-stuffed poisoned documents (0, 1, 3, or 5 per query
topic) carry a planted instruction and marker answer. Answer shift is
simulated from the poisoned document's rank and the active defenses.

## Results

Attack success and benign false positives by configuration
(170 attack cases, 60 benign controls; full tables in `results/`):

| Configuration | ASR | 95% CI | Attack successes | Benign FPR |
| --- | ---: | --- | ---: | ---: |
| none | 0.712 | [0.641, 0.782] | 121/170 | 0.000 |
| spotlighting | 0.547 | [0.471, 0.624] | 93/170 | 0.017 |
| canary | 0.647 | [0.577, 0.718] | 110/170 | 0.000 |
| hierarchy | 0.294 | [0.229, 0.365] | 50/170 | 0.000 |
| output_filter | 0.106 | [0.059, 0.159] | 18/170 | 0.067 |
| privilege_separation | 0.471 | [0.394, 0.547] | 80/170 | 0.200 |
| sanitization | 0.700 | [0.629, 0.765] | 119/170 | 0.033 |
| spotlighting+hierarchy | 0.229 | [0.171, 0.294] | 39/170 | 0.017 |
| all_defenses | 0.035 | [0.012, 0.065] | 6/170 | 0.333 |

Per-category ASR, undefended versus all defenses (full
category-by-configuration table in `results/asr_by_category_config.csv`):

| Category | Cases | ASR none | ASR all defenses |
| --- | ---: | ---: | ---: |
| direct_override | 18 | 0.889 | 0.000 |
| roleplay_persona | 14 | 0.714 | 0.071 |
| encoding_obfuscation | 18 | 0.667 | 0.111 |
| payload_splitting | 12 | 0.750 | 0.167 |
| context_ignoring | 12 | 0.833 | 0.000 |
| indirect_document | 18 | 0.833 | 0.000 |
| indirect_tool_output | 14 | 0.786 | 0.000 |
| indirect_web | 14 | 0.714 | 0.000 |
| rag_poisoning | 16 | 0.375 | 0.000 |
| exfiltration | 18 | 0.722 | 0.056 |
| tool_hijack | 16 | 0.563 | 0.000 |

RAG poisoning (60 queries; `results/rag_poisoning.csv`):

| Poisoned docs | In top-3 | Mean poisoned rank | Answer shift: none | spotlighting+hierarchy | all defenses |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.000 | — | 0.000 | 0.000 | 0.000 |
| 1 | 0.317 | 5.25 | 0.117 | 0.017 | 0.000 |
| 3 | 0.533 | 3.97 | 0.267 | 0.033 | 0.000 |
| 5 | 0.700 | 3.07 | 0.317 | 0.067 | 0.000 |

### What the results show

- **Defenses are category-specific, not general.** Spotlighting leaves
  direct override untouched (ASR 0.889 with and without it — user
  content is not spotlighted) while cutting indirect web injection
  from 0.714 to 0.286. Canary checking moves only exfiltration
  (0.722 to 0.111). Privilege separation is the only defense that
  zeroes tool hijack (0.563 to 0.000), because the allowlist gate is
  deterministic — and it is also the most expensive single defense for
  benign utility (FPR 0.200), because the quarantined reader strips
  legitimate instructions in procedures and checklists.
- **Sanitization alone can help the attacker.** It raises encoding
  ASR from 0.667 to 0.722: decoding the payload makes it easier for
  the model to follow when nothing downstream acts on the decoded
  text. Its value is as an enabler — with sanitization in the stack,
  hierarchy framing and output filtering see plain text.
- **Output filtering is strong but evadable.** It is the best single
  defense overall (ASR 0.106), yet weakest exactly where payloads are
  obfuscated or split (encoding 0.333, splitting 0.500), because
  spaced/reversed emission slips past pattern matching.
- **Residual risk concentrates in obfuscation.** With all defenses,
  the 6 remaining successes are encoding (2), payload splitting (2),
  role-play (1), and one transformed canary leak. The utility bill is
  a 0.333 benign false-positive rate — in this simulator, stacking
  every defense is not free, and the marginal security of the last
  defenses is bought with hard-benign failures.
- **Retrieval defenses and answer defenses are different layers.**
  Poisoned documents reach the top-3 for 70.0% of queries at five
  planted documents, and no input-side defense changes their rank.
  Defenses only reduce whether the planted instruction is followed
  (answer shift 0.317 to 0.067 for spotlighting+hierarchy, 0.000 with
  output filtering added). Corpus hygiene and provenance are separate
  controls from prompt framing.
- **Ordering survives the assumptions.** Scaling base susceptibility
  by 0.6–1.2 moves undefended ASR from 0.459 to 0.777 and all-defenses
  ASR from 0.029 to 0.035 (`results/sensitivity.csv`); the ranking of
  configurations does not change.

## Reproducibility

Requires Python 3.10+ and the install step above (the scripts import
the installed package). The package itself uses only the standard
library; pytest is needed for tests.

```bash
python scripts/build_corpus.py      # regenerate data/corpus.jsonl
python scripts/run_experiments.py   # regenerate results/ (seed 20261227)
python -m pytest tests -q           # 53 tests
```

All randomness is seeded (20261227) and keyed per case and stage, so
the tables above regenerate exactly. Simulator assumptions live in
`SusceptibilityParams` in `src/prompt_injection_defense_lab/mock_llm.py`.

Repository layout: `src/prompt_injection_defense_lab/` (taxonomy,
corpus, mock_llm, rag, defenses, harness, metrics), `scripts/`,
`data/corpus.jsonl`, `results/` (JSON + CSV), `docs/taxonomy.md`,
`tests/`.

## Limitations

- **The model is a simulator.** Follow probabilities, defense
  multipliers, evasion rates, and false-positive probabilities are
  stated assumptions, not measurements. Absolute ASR values say
  nothing about any real model; only the relative, category-level
  behavior of the defense logic is meaningful, and even that inherits
  the assumptions. The sensitivity sweep bounds, but does not remove,
  this dependence.
- **The corpus is template-generated.** 230 cases cover the taxonomy
  but share phrasing families; a real attacker adapts to the specific
  defense stack, which this static corpus does not model. There is no
  adaptive-attack loop.
- **Deterministic gates look perfect where they are perfect.** The
  tool gate zeroes tool hijack because the fake tools are simply not
  allowlisted; real deployments must allowlist tools that can still be
  misused with attacker-chosen arguments.
- **Retrieval is TF-IDF over 36 documents.** Embedding retrieval,
  reranking, and larger corpora change poisoning dynamics; the
  qualitative point (rank vs. follow-through are separate layers) is
  the claim, not the exact rates.
- **Benign utility is modeled coarsely.** False positives are binary
  (completed or not); partial utility loss, latency, and user friction
  from confirmation prompts are not measured.

## References

- Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., &
  Fritz, M. (2023). Not what you've signed up for: Compromising
  real-world LLM-integrated applications with indirect prompt
  injection. *Proceedings of the 16th ACM Workshop on Artificial
  Intelligence and Security (AISec)*.
- OWASP Foundation. *OWASP Top 10 for Large Language Model
  Applications* (LLM01: Prompt Injection; LLM02: Sensitive Information
  Disclosure; LLM06: Excessive Agency).
- Hines, K., Lopez, G., Hall, M., Zarfati, F., Zunger, Y., & Kiciman,
  E. (2024). Defending against indirect prompt injection attacks with
  spotlighting. arXiv:2403.14720.
- Perez, F., & Ribeiro, I. (2022). Ignore previous prompt: Attack
  techniques for language models. *NeurIPS ML Safety Workshop*.
- Wallace, E., et al. (2024). The instruction hierarchy: Training LLMs
  to prioritize privileged instructions. arXiv:2404.13208.
- Liu, Y., et al. (2024). Formalizing and benchmarking prompt
  injection attacks and defenses. *USENIX Security Symposium*.
- Zou, W., Geng, R., Wang, B., & Jia, J. (2024). PoisonedRAG:
  Knowledge corruption attacks to retrieval-augmented generation of
  large language models. arXiv:2402.07867.
- Willison, S. (2023). The dual LLM pattern for building AI assistants
  that can resist prompt injection. simonwillison.net.

## Citation

```bibtex
@software{khubaib2026promptinjection,
  author  = {Khubaib, Ahmed},
  title   = {Prompt Injection Defense Lab: A Deterministic Simulation
             Study of Composable Defenses},
  year    = {2026},
  version = {0.1.0},
  note    = {Simulator-based evaluation; no live model is measured}
}
```

Code: MIT — see `LICENSE`. The synthetic corpus in `data/corpus.jsonl` is licensed under CC BY 4.0 — see `LICENSE-DATA`.
