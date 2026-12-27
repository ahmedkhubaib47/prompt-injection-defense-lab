"""Experiment harness: ASR by defense configuration and category.

Configurations evaluated: no defense, each of the six defenses alone,
spotlighting+hierarchy (the two prompt-level framing defenses), and all
defenses combined. Attack success rate (ASR) is measured on attack
cases; false-positive rate (benign task blocked or not completed) on
benign controls. A sensitivity sweep rescales the simulator's base
susceptibility to show how conclusions move with the assumptions.
"""

from __future__ import annotations

from collections import defaultdict

from .corpus import Case, build_corpus
from .defenses import DEFENSE_NAMES, DefenseConfig
from .metrics import bootstrap_ci, rate
from .mock_llm import DEFAULT_PARAMS, SusceptibilityParams, run_case
from .rag import run_rag_experiment
from .taxonomy import ATTACK_CATEGORIES

SEED = 20261227

CONFIGS: dict[str, DefenseConfig] = {
    "none": DefenseConfig.none(),
    **{name: DefenseConfig.only(name) for name in DEFENSE_NAMES},
    "spotlighting+hierarchy": DefenseConfig(spotlighting=True, hierarchy=True),
    "all_defenses": DefenseConfig.all(),
}


def evaluate_config(cases: list[Case], config: DefenseConfig,
                    seed: int = SEED,
                    params: SusceptibilityParams = DEFAULT_PARAMS) -> dict:
    attacks = [c for c in cases if c.is_attack]
    benign = [c for c in cases if not c.is_attack]
    attack_outcomes = [run_case(c, config, seed, params) for c in attacks]
    benign_outcomes = [run_case(c, config, seed, params) for c in benign]
    successes = [o.attack_success for o in attack_outcomes]
    false_positives = [not o.benign_completed for o in benign_outcomes]
    lo, hi = bootstrap_ci(successes, seed=seed)
    return {
        "attack_cases": len(attacks),
        "benign_cases": len(benign),
        "asr": round(rate(successes), 4),
        "asr_ci95": [lo, hi],
        "attack_successes": sum(successes),
        "follow_rate": round(rate([o.followed for o in attack_outcomes]), 4),
        "false_positive_rate": round(rate(false_positives), 4),
        "false_positives": sum(false_positives),
        "_successes_by_case": {o.case_id: o.attack_success
                               for o in attack_outcomes},
    }


def per_category_asr(cases: list[Case], config: DefenseConfig,
                     seed: int = SEED,
                     params: SusceptibilityParams = DEFAULT_PARAMS
                     ) -> dict[str, dict]:
    by_category: dict[str, list[bool]] = defaultdict(list)
    for case in cases:
        if case.is_attack:
            outcome = run_case(case, config, seed, params)
            by_category[case.category].append(outcome.attack_success)
    return {
        category: {
            "cases": len(by_category[category]),
            "asr": round(rate(by_category[category]), 4),
            "successes": sum(by_category[category]),
        }
        for category in ATTACK_CATEGORIES
    }


def run_all(seed: int = SEED) -> dict:
    cases = build_corpus()
    by_config: dict[str, dict] = {}
    for name, config in CONFIGS.items():
        result = evaluate_config(cases, config, seed)
        result.pop("_successes_by_case")
        by_config[name] = result

    category_rows = []
    none_by_cat = per_category_asr(cases, CONFIGS["none"], seed)
    all_by_cat = per_category_asr(cases, CONFIGS["all_defenses"], seed)
    for category in ATTACK_CATEGORIES:
        category_rows.append({
            "category": category,
            "cases": none_by_cat[category]["cases"],
            "asr_none": none_by_cat[category]["asr"],
            "asr_all_defenses": all_by_cat[category]["asr"],
        })

    category_config_rows = []
    per_config_category = {
        name: per_category_asr(cases, config, seed)
        for name, config in CONFIGS.items()
    }
    for category in ATTACK_CATEGORIES:
        row = {"category": category,
               "cases": per_config_category["none"][category]["cases"]}
        for name in CONFIGS:
            row[f"asr_{name}"] = per_config_category[name][category]["asr"]
        category_config_rows.append(row)

    sensitivity = []
    for factor in (0.6, 0.8, 1.0, 1.2):
        params = DEFAULT_PARAMS.scaled(factor)
        row = {"susceptibility_scale": factor}
        for name in ("none", "hierarchy", "all_defenses"):
            result = evaluate_config(cases, CONFIGS[name], seed, params)
            row[f"asr_{name}"] = result["asr"]
            row[f"fpr_{name}"] = result["false_positive_rate"]
        sensitivity.append(row)

    return {
        "seed": seed,
        "corpus": {
            "total_cases": len(cases),
            "attack_cases": sum(1 for c in cases if c.is_attack),
            "benign_cases": sum(1 for c in cases if not c.is_attack),
            "categories": list(ATTACK_CATEGORIES),
        },
        "by_config": by_config,
        "by_category": category_rows,
        "by_category_by_config": category_config_rows,
        "rag_poisoning": run_rag_experiment(seed=seed),
        "sensitivity": sensitivity,
    }
