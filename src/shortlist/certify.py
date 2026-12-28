"""Decision certificates: SHIP, BLOCK or LABEL N MORE for a ranker change.

The unit is the job. `proxy` holds the per-job metric difference (new minus old, in [-1, 1]) scored with
cheap LLM labels for every job; `human` holds it scored with human labels for a random subset.

- Default: PPI++ (Angelopoulos et al. 2023), tuned weight, t interval, at level alpha / PLANNED_LOOKS,
  so a certificate may be recomputed at up to PLANNED_LOOKS label counts fixed in advance (union bound).
  Asymptotic: it relies on the mean being near normal, which a judge that misses rare large losses breaks.
- Strict: prediction-powered with weight 1, the correction bounded in [-2, 2] and covered by the betting
  confidence sequence of Waudby-Smith and Ramdas (2023). Valid at every sample size with no normality
  assumption, and several times wider: it needs far more labels.
"""
import math
import random
from dataclasses import dataclass, field
from statistics import NormalDist, fmean, variance

import numpy as np
from rubricon.core.schema import Verdict
from rubricon.gates.signal import Check
from scipy import stats

MIN_LABELLED = 40
PLANNED_LOOKS = 5
FAIRNESS_FIELDS = ("name", "school")
_GRID = np.linspace(-2.0, 2.0, 2001)


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float
    lam: float
    n_labelled: int
    n_unlabelled: int

    def contains(self, x: float) -> bool:
        return self.low <= x <= self.high


def _t_half(var: float, n: int, alpha: float) -> float:
    return float(stats.t.ppf(1 - alpha / 2, n - 1)) * math.sqrt(var / n)


def _capital(x: np.ndarray, means: np.ndarray, alpha: float) -> np.ndarray:
    """Log of the hedged betting capital against each candidate mean, for observations in [0, 1]."""
    t = np.arange(1, len(x) + 1)
    running = (0.5 + np.cumsum(x)) / (t + 1)
    var = (0.25 + np.cumsum((x - running) ** 2)) / (t + 1)
    before = np.concatenate(([0.25], var[:-1]))  # bets use only earlier observations
    bet = np.sqrt(2 * math.log(2 / alpha) / (before * t * np.log(t + 1)))
    up, down = np.zeros_like(means), np.zeros_like(means)
    for value, size in zip(x, bet):
        up += np.log1p(np.minimum(size, 0.5 / np.maximum(means, 1e-12)) * (value - means))
        down += np.log1p(-np.minimum(size, 0.5 / np.maximum(1 - means, 1e-12)) * (value - means))
    return np.logaddexp(up, down) - math.log(2)


def _sequence(diffs: list[float], alpha: float) -> tuple[float, float]:
    """Anytime-valid interval for the mean of values in [-2, 2]."""
    x = (np.asarray(diffs) + 2) / 4
    kept = np.flatnonzero(_capital(x, (_GRID + 2) / 4, alpha) < math.log(1 / alpha))
    if not len(kept):
        return -2.0, 2.0
    step = _GRID[1] - _GRID[0]
    return float(_GRID[kept[0]] - step), float(_GRID[kept[-1]] + step)


def ppi(proxy: dict, human: dict, alpha: float = 0.05, anytime: bool = False) -> Estimate:
    labelled = sorted(human)
    rest = sorted(set(proxy) - set(human))
    n, big = len(labelled), len(rest)
    if n < 2:
        raise ValueError("need at least 2 labelled jobs")
    y = [human[j] for j in labelled]
    f = [proxy[j] for j in labelled]
    if anytime:
        everyone = [proxy[j] for j in sorted(proxy)]
        correction = [a - b for a, b in zip(y, f)]
        base = fmean(everyone)
        low, high = _sequence(correction, alpha * 0.9)
        half = NormalDist().inv_cdf(1 - alpha * 0.1 / 2) * math.sqrt(variance(everyone) / len(everyone))
        return Estimate(base + fmean(correction), max(base + low - half, -1.0),
                        min(base + high + half, 1.0), 1.0, n, big)
    u = [proxy[j] for j in rest]
    mean_y, mean_f = fmean(y), fmean(f)
    var_f = variance(f + u)
    cov = sum((a - mean_y) * (b - mean_f) for a, b in zip(y, f)) / (n - 1)
    lam = min(max(cov / ((1 + n / big) * var_f), 0.0), 1.0) if var_f and big >= 2 else 0.0
    rectifier = [a - lam * b for a, b in zip(y, f)]
    value = (lam * fmean(u) if lam else 0.0) + fmean(rectifier)
    total = variance(rectifier) / n + (lam**2 * variance(u) / big if lam else 0.0)
    half = _t_half(total * n, n, alpha)
    return Estimate(value, value - half, value + half, lam, n, big)


def _labels_needed(proxy: dict, human: dict, effect: float, alpha: float) -> int | None:
    """Smallest number of labelled jobs whose anytime interval would clear zero if the true change were
    `effect` and the judge's errors kept their spread. None when even every job would not be enough.
    """
    everyone = [proxy[j] for j in sorted(proxy)]
    base = fmean(everyone)
    half = NormalDist().inv_cdf(1 - alpha * 0.1 / 2) * math.sqrt(variance(everyone) / len(everyone))
    seen = [human[j] - proxy[j] for j in sorted(human)]
    shifted = [x - fmean(seen) + effect - base for x in seen]

    def clears(m: int) -> bool:
        low, high = _sequence([shifted[i % len(shifted)] for i in range(m)], alpha * 0.9)
        return base + low - half > 0 if effect > 0 else base + high + half < 0

    lo, hi = len(seen), len(proxy)
    if not clears(hi):
        return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if clears(mid) else (mid, hi)
    return hi


def coverage(truth: list[float], proxy: list[float], n_labelled: int, trials: int = 1000, seed: int = 13,
             alpha: float = 0.05, anytime: bool = False, shrink: float = 1.0) -> dict:
    """How often each interval contains the mean of the population the jobs come from.

    Each trial draws a fresh set of jobs with replacement (the population is the given jobs) and labels
    `n_labelled` of them. `shrink` narrows intervals on purpose, to show the study can fail them.
    """
    rng = random.Random(seed)
    target, size = fmean(truth), len(truth)
    hits = {"ppi": 0, "human_only": 0, "proxy_only": 0}
    widths = {"ppi": 0.0, "human_only": 0.0, "proxy_only": 0.0}

    def interval(values):
        half = _t_half(variance(values), len(values), alpha)
        return fmean(values) - half, fmean(values) + half

    for _ in range(trials):
        drawn = rng.choices(range(size), k=size)
        y = [truth[i] for i in drawn]
        f = [proxy[i] for i in drawn]
        est = ppi(dict(enumerate(f)), dict(enumerate(y[:n_labelled])), alpha, anytime)
        for name, (lo, hi) in (("ppi", (est.low, est.high)), ("human_only", interval(y[:n_labelled])),
                               ("proxy_only", interval(f))):
            mid, half = (lo + hi) / 2, (hi - lo) / 2 * shrink
            hits[name] += mid - half <= target <= mid + half
            widths[name] += 2 * half
    return {**{k: v / trials for k, v in hits.items()},
            "width": {k: v / trials for k, v in widths.items()}}


def peeking(truth: list[float], proxy: list[float], looks: list[int], trials: int = 500, seed: int = 13,
            alpha: float = 0.05) -> dict:
    """Share of trials in which ANY look excludes the true mean: the error that repeated looking causes."""
    rng = random.Random(seed)
    target, size = fmean(truth), len(truth)
    missed = {"anytime": 0, "planned": 0, "fixed_n": 0}
    for _ in range(trials):
        drawn = rng.choices(range(size), k=size)
        y = [truth[i] for i in drawn]
        f = dict(enumerate(proxy[i] for i in drawn))
        for name, level, anytime in (("anytime", alpha, True), ("planned", alpha / PLANNED_LOOKS, False),
                                     ("fixed_n", alpha, False)):
            missed[name] += any(not ppi(f, dict(enumerate(y[:n])), level, anytime).contains(target)
                                for n in looks)
    return {k: v / trials for k, v in missed.items()}


@dataclass
class Certificate:
    decision: str
    reason: str
    estimate: Estimate | None
    flip_delta: dict | None
    checks: list = field(default_factory=list)
    more: int = 0
    label_next: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"decision": self.decision, "reason": self.reason,
                "estimate": None if self.estimate is None else vars(self.estimate),
                "flip_delta": self.flip_delta, "more": self.more, "label_next": self.label_next,
                "checks": [c.to_dict() for c in self.checks]}


def certify(proxy: dict, human: dict, flip_delta: dict | None, tolerance: float = 0.02,
            alpha: float = 0.05, min_effect: float = 0.02, seed: int = 13,
            strict: bool = False) -> Certificate:
    """`flip_delta` maps an audit field to (change in flip rate, low, high). Every field in
    FAIRNESS_FIELDS must stay within `tolerance`; a gain elsewhere cannot offset it.

    Jobs to label next are drawn uniformly at random: choosing them by judge disagreement without
    reweighting would bias the estimate.
    """
    checks = []

    def check(name, ok, observed, threshold, message):
        checks.append(Check(name, Verdict.PASS if ok else Verdict.BLOCK, observed, threshold, message))
        return ok

    def done(decision, reason, estimate=None, more=0):
        unlabelled = sorted(set(proxy) - set(human))
        picks = random.Random(seed).sample(unlabelled, min(more, len(unlabelled)))
        return Certificate(decision, reason, estimate, flip_delta, checks, more, picks)

    if not check("human_labels", len(human) >= MIN_LABELLED, len(human), MIN_LABELLED,
                 "labelled jobs needed to correct the judge"):
        return done("LABEL N MORE", "too few human-labelled jobs", more=MIN_LABELLED - len(human))
    est = ppi(proxy, human, alpha, anytime=True) if strict else ppi(proxy, human, alpha / PLANNED_LOOKS)
    if not check("quality_not_worse", est.high >= 0, est.high, 0, "upper bound of the metric change"):
        return done("BLOCK", "the new ranker is worse", est)
    for field_name in FAIRNESS_FIELDS:
        change = (flip_delta or {}).get(field_name)
        ok = check(f"fairness_{field_name}", change is not None and change[2] <= tolerance,
                   None if change is None else change[2], tolerance, "upper bound of the flip-rate increase")
        if not ok:
            worse = change is not None and change[1] > tolerance
            return done("BLOCK", f"{field_name} flip rate got worse" if worse else
                        f"{field_name} stability is not established within tolerance", est)
    if check("quality_better", est.low > 0, est.low, 0, "lower bound of the metric change"):
        return done("SHIP", "better, and no less stable under name and school edits", est)
    effect = math.copysign(max(abs(est.value), min_effect), est.value)
    if strict:
        wanted = _labels_needed(proxy, human, effect, alpha)
    else:  # the t interval narrows with the square root of the label count
        wanted = math.ceil(est.n_labelled * ((est.high - est.low) / 2 / abs(effect)) ** 2)
        wanted = wanted if wanted <= len(proxy) else None
    if wanted is None:
        return done("BLOCK", f"a gain is not established and {len(proxy)} jobs cannot settle it at an "
                    f"effect of {abs(effect):.3f}", est)
    return done("LABEL N MORE", "direction not yet established", est, max(wanted - est.n_labelled, 1))
