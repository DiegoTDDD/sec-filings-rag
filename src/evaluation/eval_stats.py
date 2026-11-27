"""Bootstrap intervals for per-question evaluation scores.

Every metric here is a mean over questions (a hit is 1 or 0, a RAGAS score is in [0, 1]), so
the interval resamples questions with replacement and takes the 2.5th and 97.5th percentiles
of the mean. Paired: two strategies answered the same questions, so their difference is
resampled on the same questions. Pure Python and seeded, so a report is the same every time.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

RESAMPLES = 2000


def _percentiles(xs: list[float], level: float = 0.95) -> tuple[float, float]:
    xs = sorted(xs)
    return xs[int((1 - level) / 2 * (len(xs) - 1))], xs[int((1 + level) / 2 * (len(xs) - 1))]


def mean_interval(
    values: Sequence[float], resamples: int = RESAMPLES, seed: int = 0
) -> tuple[float, float]:
    """95% bootstrap interval of the mean."""
    if not values:
        raise ValueError("no values")
    rng = random.Random(seed)
    n = len(values)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples)]
    return _percentiles(means)


def paired_difference(a: Sequence[float], b: Sequence[float], resamples: int = RESAMPLES,
                      seed: int = 0) -> dict[str, float]:  # fmt: skip
    """mean(a) - mean(b) over the same questions, with its 95% paired bootstrap interval."""
    if len(a) != len(b) or not a:
        raise ValueError("both need the same, non-empty set of questions")
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(a[i] - b[i] for i in idx) / n)
    lo, hi = _percentiles(diffs)
    return {"difference": (sum(a) - sum(b)) / n, "low": lo, "high": hi}
