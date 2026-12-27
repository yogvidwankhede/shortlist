"""Ranking metrics and job-level uncertainty. The job, not the pair, is the unit of resampling."""
import math
import random
from statistics import NormalDist, stdev


def ndcg(grades: list[int], k: int = 10) -> float | None:
    """`grades` in the ranked order. Gain 2^g - 1. None when nothing is relevant."""
    def dcg(seq):
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(seq[:k]))

    ideal = dcg(sorted(grades, reverse=True))
    return dcg(grades) / ideal if ideal else None


def mrr(grades: list[int], threshold: int = 2) -> float:
    return next((1 / (i + 1) for i, g in enumerate(grades) if g >= threshold), 0.0)


def recall_at_k(ranked: list, relevant: set, k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 13, level: float = 0.95):
    """(mean, low, high), percentile bootstrap over the values."""
    rng = random.Random(seed)
    size = len(values)
    means = sorted(sum(rng.choices(values, k=size)) / size for _ in range(n))
    tail = (1 - level) / 2
    return sum(values) / size, means[int(tail * n)], means[min(int((1 - tail) * n), n - 1)]


def mde(diffs: list[float], alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest mean paired difference this many jobs could detect."""
    z = NormalDist().inv_cdf
    return (z(1 - alpha / 2) + z(power)) * stdev(diffs) / math.sqrt(len(diffs))
