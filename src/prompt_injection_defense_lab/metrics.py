"""Metrics: attack success rate, false-positive rate, bootstrap CIs."""

from __future__ import annotations

import random
from collections.abc import Sequence


def rate(outcomes: Sequence[bool]) -> float:
    return sum(outcomes) / len(outcomes) if outcomes else 0.0


def bootstrap_ci(outcomes: Sequence[bool], seed: int = 20261227,
                 resamples: int = 2000,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for a rate, resampling cases.

    The interval reflects corpus sampling uncertainty only; it does not
    capture uncertainty in the simulator's susceptibility parameters
    (that is what the sensitivity sweep is for).
    """
    n = len(outcomes)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    values = [1.0 if o else 0.0 for o in outcomes]
    means = []
    for _ in range(resamples):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int((alpha / 2) * resamples)]
    hi = means[min(resamples - 1, int((1 - alpha / 2) * resamples))]
    return (round(lo, 4), round(hi, 4))
