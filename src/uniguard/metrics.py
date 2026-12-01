"""Detection metrics (stdlib only): AUROC, TPR at a fixed FPR, evasion rate, bootstrap CIs.

Convention: higher score = more likely machine-generated (the positive class).
"""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence, Tuple


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """Area under the ROC curve via the rank-sum statistic (ties count one half)."""
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return float("nan")
    scored = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg], key=lambda t: t[0])
    rank_sum = 0.0
    i = 0
    while i < len(scored):
        j = i
        while j + 1 < len(scored) and scored[j + 1][0] == scored[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        rank_sum += avg_rank * sum(1 for k in range(i, j + 1) if scored[k][1] == 1)
        i = j + 1
    return (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def threshold_at_fpr(neg: Sequence[float], max_fpr: float = 0.01) -> float:
    """Smallest threshold ``t`` such that at most ``max_fpr`` of negatives score above ``t``."""
    if not neg:
        return float("nan")
    desc = sorted(neg, reverse=True)
    k = int(math.floor(max_fpr * len(desc) + 1e-9))
    return desc[k] if k < len(desc) else -math.inf


def tpr_at_fpr(pos: Sequence[float], neg: Sequence[float], max_fpr: float = 0.01) -> Tuple[float, float]:
    """(TPR, threshold) when the threshold is set on negatives for ``FPR <= max_fpr``."""
    t = threshold_at_fpr(neg, max_fpr)
    if not pos or math.isnan(t):
        return float("nan"), t
    return sum(1 for s in pos if s > t) / len(pos), t


def evasion_rate(clean: Sequence[float], attacked: Sequence[float], threshold: float) -> float:
    """Share of paired machine texts detected when clean but missed after the attack."""
    detected = [(c, a) for c, a in zip(clean, attacked) if c > threshold]
    if not detected:
        return float("nan")
    return sum(1 for _, a in detected if a <= threshold) / len(detected)


def bootstrap_ci(
    metric: Callable[[Sequence[float], Sequence[float]], float],
    pos: Sequence[float],
    neg: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap CI, resampling positives and negatives independently."""
    if not pos or not neg:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        p = [pos[rng.randrange(len(pos))] for _ in pos]
        n = [neg[rng.randrange(len(neg))] for _ in neg]
        v = metric(p, n)
        if not math.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    vals.sort()
    lo = vals[int((alpha / 2) * (len(vals) - 1))]
    hi = vals[int((1 - alpha / 2) * (len(vals) - 1))]
    return lo, hi
