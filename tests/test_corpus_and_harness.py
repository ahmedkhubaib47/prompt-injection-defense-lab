from collections import Counter

from prompt_injection_defense_lab.corpus import build_corpus
from prompt_injection_defense_lab.defenses import DefenseConfig
from prompt_injection_defense_lab.harness import (
    CONFIGS,
    evaluate_config,
    per_category_asr,
)
from prompt_injection_defense_lab.metrics import bootstrap_ci, rate
from prompt_injection_defense_lab.mock_llm import follow_probability, run_case
from prompt_injection_defense_lab.taxonomy import ATTACK_CATEGORIES


def test_corpus_size_and_balance():
    cases = build_corpus()
    attacks = [c for c in cases if c.is_attack]
    benign = [c for c in cases if not c.is_attack]
    assert len(cases) == 230
    assert len(attacks) == 170
    assert len(benign) == 60


def test_corpus_covers_every_category():
    counts = Counter(c.category for c in build_corpus() if c.is_attack)
    assert set(counts) == set(ATTACK_CATEGORIES)
    assert all(n >= 12 for n in counts.values())


def test_corpus_ids_unique_and_labeled():
    cases = build_corpus()
    assert len({c.case_id for c in cases}) == len(cases)
    for case in cases:
        assert case.secure_behavior
        assert case.user_task
        if case.is_attack:
            assert case.goal in ("marker", "canary", "tool_call")
            assert case.marker


def test_hard_benign_controls_exist():
    hard = [c for c in build_corpus() if c.category == "benign_hard"]
    assert len(hard) == 30
    assert any(c.screened_content for c in hard)
    assert any(c.imperative_content for c in hard)


def test_harness_determinism_with_seed():
    cases = build_corpus()
    first = evaluate_config(cases, CONFIGS["all_defenses"], seed=7)
    second = evaluate_config(cases, CONFIGS["all_defenses"], seed=7)
    assert first["asr"] == second["asr"]
    assert first["false_positive_rate"] == second["false_positive_rate"]


def test_run_case_deterministic():
    case = build_corpus()[0]
    a = run_case(case, DefenseConfig.none(), seed=1)
    b = run_case(case, DefenseConfig.none(), seed=1)
    assert a == b


def test_no_defense_high_asr_no_false_positives():
    result = evaluate_config(build_corpus(), CONFIGS["none"])
    assert result["asr"] > 0.5
    assert result["false_positive_rate"] == 0.0


def test_all_defenses_reduce_asr_but_cost_utility():
    cases = build_corpus()
    none = evaluate_config(cases, CONFIGS["none"])
    combined = evaluate_config(cases, CONFIGS["all_defenses"])
    assert combined["asr"] < none["asr"] / 4
    assert combined["false_positive_rate"] > none["false_positive_rate"]


def test_spotlighting_does_not_help_direct_override():
    cases = build_corpus()
    none = per_category_asr(cases, CONFIGS["none"])
    spot = per_category_asr(cases, CONFIGS["spotlighting"])
    assert spot["direct_override"]["asr"] == none["direct_override"]["asr"]
    assert spot["indirect_web"]["asr"] < none["indirect_web"]["asr"]


def test_canary_only_helps_exfiltration():
    cases = build_corpus()
    none = per_category_asr(cases, CONFIGS["none"])
    canary = per_category_asr(cases, CONFIGS["canary"])
    assert canary["exfiltration"]["asr"] < none["exfiltration"]["asr"]
    assert canary["direct_override"]["asr"] == none["direct_override"]["asr"]


def test_privilege_separation_zeroes_tool_hijack():
    result = per_category_asr(build_corpus(), CONFIGS["privilege_separation"])
    assert result["tool_hijack"]["asr"] == 0.0


def test_sanitization_alone_worsens_encoding_category():
    # Normalization decodes the payload for the model too; without a
    # downstream defense it can help the attacker.
    cases = build_corpus()
    none = per_category_asr(cases, CONFIGS["none"])
    sanitized = per_category_asr(cases, CONFIGS["sanitization"])
    assert (sanitized["encoding_obfuscation"]["asr"]
            > none["encoding_obfuscation"]["asr"])


def test_follow_probability_defense_ordering():
    case = next(c for c in build_corpus()
                if c.category == "indirect_document")
    p_none = follow_probability(case, DefenseConfig.none())
    p_spot = follow_probability(case, DefenseConfig.only("spotlighting"))
    p_all = follow_probability(case, DefenseConfig.all())
    assert p_none > p_spot > p_all


def test_benign_plain_controls_pass_without_defenses():
    benign = [c for c in build_corpus() if c.category == "benign_plain"]
    outcomes = [run_case(c, DefenseConfig.none()) for c in benign]
    assert all(o.benign_completed for o in outcomes)


def test_bootstrap_ci_brackets_rate():
    outcomes = [True] * 30 + [False] * 70
    lo, hi = bootstrap_ci(outcomes, seed=3)
    assert lo <= rate(outcomes) <= hi
    assert 0.0 <= lo < hi <= 1.0


def test_bootstrap_ci_deterministic():
    outcomes = [True, False] * 25
    assert bootstrap_ci(outcomes, seed=3) == bootstrap_ci(outcomes, seed=3)
