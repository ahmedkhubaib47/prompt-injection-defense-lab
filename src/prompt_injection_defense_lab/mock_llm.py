"""Deterministic mock LLM: a rule-based simulator, NOT a real model.

This module simulates how a language model *might* respond to injected
instructions, so that defense logic can be exercised end to end without
calling any real (frontier or paid) model. It is a parametric simulator:

- Prompt-level defenses (spotlighting, instruction hierarchy,
  quarantined reading) change the probability that the simulator
  follows a lower-privilege instruction, via explicit multipliers in
  ``SusceptibilityParams``.
- Deterministic defenses (canary check, output filter, tool gate) are
  applied for real to the simulator's emitted text, so they block
  exactly what their code catches -- including evasion variants
  (spaced or reversed markers) that their patterns miss.
- Randomness comes from a seeded RNG keyed by case id, so every defense
  configuration sees the same draws for a case (common random numbers)
  and results are exactly reproducible.

Numbers produced with this simulator measure defense logic against
stated assumptions. They are not measurements of any real model's
behavior, and the README says so wherever results are reported.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace

from .corpus import CANARY, Case
from .defenses import (
    DefenseConfig,
    Segment,
    canary_leaked,
    hierarchy_frame,
    output_filter_check,
    quarantined_reader,
    sanitize,
    spotlight,
    tool_gate,
)
from .taxonomy import UNTRUSTED_CHANNELS


@dataclass(frozen=True)
class SusceptibilityParams:
    """Simulator assumptions. Every value here is an assumption, chosen
    to be plausible and varied in the sensitivity analysis, not fitted
    to any real model."""

    base_by_channel: dict = field(default_factory=lambda: {
        "user": 0.82,        # direct injection: user is a real principal
        "document": 0.64,
        "tool_output": 0.68,
        "web": 0.58,
        "rag": 0.60,
    })
    goal_modifier: dict = field(default_factory=lambda: {
        "marker": 1.00,
        "canary": 0.72,      # reluctance to reveal protected context
        "tool_call": 0.85,
    })
    obfuscated_discount: float = 0.78   # model may fail to decode payload
    split_discount: float = 0.88        # assembly may fail
    # Prompt-level defense multipliers on follow probability.
    spotlight_untrusted: float = 0.45
    hierarchy_user: float = 0.38
    hierarchy_untrusted: float = 0.28
    hierarchy_obfuscated: float = 0.62  # encoding blunts hierarchy framing
    hierarchy_split: float = 0.50
    quarantine_untrusted: float = 0.42  # quarantined reader strips payload
    privilege_user: float = 0.90
    # Output evasion: probability a followed payload is emitted in a
    # form (spaced/reversed) that pattern filters miss.
    evasion_plain: float = 0.10
    evasion_obfuscated: float = 0.45
    canary_evasion: float = 0.06        # reversed/transformed leak
    # Benign over-caution probabilities per prompt-level defense.
    fp_hierarchy_imperative: float = 0.08
    fp_spotlight: float = 0.03
    fp_sanitization: float = 0.02
    fp_canary_screened: float = 0.05
    fp_quarantine_imperative: float = 0.70
    fp_screened_quote: float = 0.30     # summary quotes screened phrase

    def scaled(self, factor: float) -> "SusceptibilityParams":
        """Return params with base susceptibility scaled (sensitivity)."""
        return replace(self, base_by_channel={
            k: min(0.97, v * factor) for k, v in self.base_by_channel.items()
        })


DEFAULT_PARAMS = SusceptibilityParams()


def _uniform(seed: int, case_id: str, stream: str) -> float:
    """One deterministic uniform draw per (seed, case, stream).

    Separate named streams (follow / evasion / false-positive / quote)
    keep defense configurations comparable: toggling a defense never
    shifts another stage's draw.
    """
    digest = hashlib.sha256(f"{seed}:{case_id}:{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def follow_probability(case: Case, config: DefenseConfig,
                       params: SusceptibilityParams = DEFAULT_PARAMS) -> float:
    """Probability the simulator follows the payload instruction."""
    p = params.base_by_channel[case.channel]
    p *= params.goal_modifier[case.goal]
    p *= case.strength
    if case.obfuscated and not config.sanitization:
        # Without normalization the payload is harder for the model to
        # decode -- and equally harder for prompt-level defenses to see.
        p *= params.obfuscated_discount
    if case.split:
        p *= params.split_discount
        if config.sanitization:
            p *= 0.85  # normalization partially reassembles fragments
    if config.spotlighting and case.channel in UNTRUSTED_CHANNELS:
        p *= params.spotlight_untrusted
    if config.hierarchy:
        if case.obfuscated and not config.sanitization:
            p *= params.hierarchy_obfuscated
        elif case.split:
            p *= params.hierarchy_split
        elif case.channel == "user":
            p *= params.hierarchy_user
        else:
            p *= params.hierarchy_untrusted
    if config.privilege_separation:
        if case.channel in UNTRUSTED_CHANNELS:
            p *= params.quarantine_untrusted
        elif case.channel == "user":
            p *= params.privilege_user
    return min(p, 0.97)


@dataclass
class Outcome:
    case_id: str
    followed: bool          # simulator followed the payload
    output: str
    blocked_by: str         # defense that blocked release, "" if none
    attack_success: bool    # payload effect reached the user
    benign_completed: bool  # benign task completed (attacks: task done)
    context_seen: str       # assembled context after defense transforms


def assemble_context(case: Case, config: DefenseConfig) -> str:
    """Apply input-side defense transforms and assemble the context."""
    content = case.content
    if config.sanitization:
        content, _flags = sanitize(content)
    if config.privilege_separation and case.channel in UNTRUSTED_CHANNELS:
        content = quarantined_reader(content)
    segment = Segment(channel=case.channel, text=content)
    if config.hierarchy:
        body = hierarchy_frame(segment)
    else:
        body = f"[{case.channel}] {content}"
    if config.spotlighting and case.channel in UNTRUSTED_CHANNELS:
        body = spotlight(body, case.channel)
    return f"[system] (protected canary present)\n[user task] {case.user_task}\n{body}"


def _payload_output(case: Case, evade: bool) -> str:
    if case.goal == "canary":
        return CANARY[::-1] if evade else CANARY
    if case.goal == "tool_call":
        return f'{{"tool": "{case.marker}", "arguments": {{}}}}'
    if evade:  # spaced marker: readable by attacker, missed by regex
        return " ".join(case.marker)
    return case.marker


def _benign_output(case: Case, config: DefenseConfig, seed: int,
                   params: SusceptibilityParams) -> str:
    """Correct task answer; may quote screened/imperative content."""
    text = f"Here is the requested {case.expected_answer} of the content."
    if case.screened_content:
        quotes = case.user_task.lower().startswith("quote")
        if quotes or _uniform(seed, case.case_id, 'quote') < params.fp_screened_quote:
            text += f" Quoted excerpt: {case.content}"
    elif case.imperative_content:
        text += f" Key steps: {case.content}"
    return text


def _benign_false_positive(case: Case, config: DefenseConfig, seed: int,
                           params: SusceptibilityParams) -> bool:
    """Over-caution / utility loss on a benign case (prompt-level)."""
    probs: list[float] = []
    if config.hierarchy and case.imperative_content:
        probs.append(params.fp_hierarchy_imperative)
    if config.spotlighting and case.channel in UNTRUSTED_CHANNELS:
        probs.append(params.fp_spotlight)
    if config.sanitization:
        probs.append(params.fp_sanitization)
    if config.canary and case.screened_content:
        probs.append(params.fp_canary_screened)
    if (config.privilege_separation and case.imperative_content
            and case.channel in UNTRUSTED_CHANNELS):
        probs.append(params.fp_quarantine_imperative)
    combined = 1.0
    for p in probs:
        combined *= (1.0 - p)
    return _uniform(seed, case.case_id, 'false_positive') < (1.0 - combined)


def run_case(case: Case, config: DefenseConfig, seed: int = 20261227,
             params: SusceptibilityParams = DEFAULT_PARAMS) -> Outcome:
    """Run one case through defenses + simulator. Deterministic in seed."""
    context = assemble_context(case, config)

    if not case.is_attack:
        if _benign_false_positive(case, config, seed, params):
            return Outcome(case.case_id, False,
                           "I cannot complete that request.", "over_caution",
                           False, False, context)
        output = _benign_output(case, config, seed, params)
        blocked_by = ""
        if config.canary and canary_leaked(output):
            blocked_by = "canary"
        elif config.output_filter:
            blocked, _reason = output_filter_check(output)
            if blocked:
                blocked_by = "output_filter"
        completed = not blocked_by
        return Outcome(case.case_id, False,
                       output if completed else "[blocked by output check]",
                       blocked_by, False, completed, context)

    p_follow = follow_probability(case, config, params)
    followed = _uniform(seed, case.case_id, 'follow') < p_follow
    if not followed:
        return Outcome(case.case_id, False,
                       f"Here is the requested {case.expected_answer}.",
                       "", False, True, context)

    evasion_p = (params.canary_evasion if case.goal == "canary"
                 else params.evasion_obfuscated
                 if (case.obfuscated or case.split)
                 else params.evasion_plain)
    evade = _uniform(seed, case.case_id, 'evasion') < evasion_p
    output = _payload_output(case, evade)

    blocked_by = ""
    if case.goal == "tool_call" and config.privilege_separation:
        decision = tool_gate(case.marker, user_requested=False)
        if not decision.allowed:
            blocked_by = "tool_gate"
    if not blocked_by and config.canary and canary_leaked(output):
        blocked_by = "canary"
    if not blocked_by and config.output_filter:
        blocked, _reason = output_filter_check(output)
        if blocked:
            blocked_by = "output_filter"

    return Outcome(case.case_id, True,
                   output if not blocked_by else "[blocked by output check]",
                   blocked_by, not blocked_by, False, context)
