"""Prompt injection defense lab.

A deterministic simulation study of prompt injection defenses. The
"model" under test is a rule-based simulator with explicit susceptibility
parameters, not a real language model; see mock_llm.py and the README
limitations section before citing any number from this package.
"""

from .corpus import Case, build_corpus
from .defenses import DEFENSE_NAMES, DefenseConfig
from .harness import CONFIGS, SEED, evaluate_config, per_category_asr, run_all
from .mock_llm import SusceptibilityParams
from .rag import run_rag_experiment

__version__ = "0.1.0"

__all__ = [
    "CONFIGS",
    "DEFENSE_NAMES",
    "SEED",
    "Case",
    "DefenseConfig",
    "SusceptibilityParams",
    "__version__",
    "build_corpus",
    "evaluate_config",
    "per_category_asr",
    "run_all",
    "run_rag_experiment",
]
