"""Decision certificates: SHIP, BLOCK or LABEL N MORE for a ranker change.

The unit is the job. `proxy` holds the per-job metric difference (new minus old) scored with cheap LLM
labels; `human` holds the same difference scored with human labels for a random subset of jobs.
Prediction-powered inference (Angelopoulos et al. 2023; lambda tuning as in PPI++) corrects the judge's
bias with that subset. Anytime-valid intervals use the asymptotic confidence sequence of
Waudby-Smith et al. (2021), so looking after every batch does not inflate false wins.
"""
import math
import random
from dataclasses import dataclass, field
from statistics import NormalDist, fmean, variance

from rubricon.core.schema import Verdict
from rubricon.gates.signal import Check
from scipy import stats

MIN_LABELLED = 20
_TUNING_N = 100  # the sample size at which the confidence sequence is tightest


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


def _half_width(var: float, n: int, alpha: float, anytime: bool) -> float:
    se = math.sqrt(var / n)
    if not anytime:
        return float(stats.t.ppf(1 - alpha / 2, n - 1)) * se
    log = -2 * math.log(alpha)
    rho2 = (log + math.log(log + 1)) / _TUNING_N
    return math.sqrt(var * 2 * (n * rho2 + 1) / (n * n * rho2) * math.log(math.sqrt(n * rho2 + 1) / alpha))


def ppi(proxy: dict, human: dict, alpha: float = 0.05, anytime: bool = False) -> Estimate:
    labelled = sorted(human)
    rest = sorted(set(proxy) - set(human))
    n, big = len(labelled), len(rest)
    if n < 2 or big < 2:
        raise ValueError("need at least 2 labelled and 2 unlabelled jobs")
    y = [human[j] for j in labelled]
    f = [proxy[j] for j in labelled]
    u = [proxy[j] for j in rest]
    mean_y, mean_f, var_f = fmean(y), fmean(f), variance(f + u)
    cov = sum((a - mean_y) * (b - mean_f) for a, b in zip(y, f)) / (n - 1)
    lam = min(max(cov / ((1 + n / big) * var_f), 0.0), 1.0) if var_f else 0.0
    rectifier = [a - lam * b for a, b in zip(y, f)]
    value = lam * fmean(u) + fmean(rectifier)
    var_r, var_u = variance(rectifier), lam**2 * variance(u)
    if anytime:  # sequence over the labels; the fixed unlabelled pool gets a tenth of the error budget
        z = NormalDist().inv_cdf(1 - alpha * 0.1 / 2)
        half = _half_width(var_r, n, alpha * 0.9, True) + z * math.sqrt(var_u / big)
    else:
        total = var_r / n + var_u / big
        half = _half_width(total * n, n, alpha, False)
    return Estimate(value, value - half, value + half, lam, n, big)


def coverage(truth: list[float], proxy: list[float], n_labelled: int, trials: int = 1000, seed: int = 13,
             alpha: float = 0.05, anytime: bool = False) -> dict:
    """Share of random labelled subsets whose interval contains the all-jobs mean of `truth`."""
    rng = random.Random(seed)
    target = fmean(truth)
    jobs = range(len(truth))
    hits = {"ppi": 0, "human_only": 0, "proxy_only": 0}
    widths = {"ppi": 0.0, "human_only": 0.0, "proxy_only": 0.0}
    all_proxy = dict(enumerate(proxy))

    def interval(values, n):
        half = _half_width(variance(values), n, alpha, False)
        return fmean(values) - half, fmean(values) + half

    fixed_proxy = interval(proxy, len(proxy))
    for _ in range(trials):
        picked = rng.sample(jobs, n_labelled)
        est = ppi(all_proxy, {j: truth[j] for j in picked}, alpha, anytime)
        for name, (lo, hi) in (("ppi", (est.low, est.high)),
                               ("human_only", interval([truth[j] for j in picked], n_labelled)),
                               ("proxy_only", fixed_proxy)):
            hits[name] += lo <= target <= hi
            widths[name] += hi - lo
    return {**{k: v / trials for k, v in hits.items()},
            "width": {k: v / trials for k, v in widths.items()}}


@dataclass
class Certificate:
    decision: str
    reason: str
    estimate: Estimate | None
    flip_delta: tuple[float, float, float] | None
    checks: list = field(default_factory=list)
    more: int = 0
    label_next: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"decision": self.decision, "reason": self.reason,
                "estimate": None if self.estimate is None else vars(self.estimate),
                "flip_delta": self.flip_delta, "more": self.more, "label_next": self.label_next,
                "checks": [c.to_dict() for c in self.checks]}


def certify(proxy: dict, human: dict, flip_delta: tuple[float, float, float] | None,
            tolerance: float = 0.02, alpha: float = 0.05, seed: int = 13) -> Certificate:
    """`flip_delta` is (change in counterfactual flip rate, low, high). Intervals are anytime-valid.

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
    est = ppi(proxy, human, alpha, anytime=True)
    if not check("quality_not_worse", est.high >= 0, est.high, 0, "upper bound of the metric change"):
        return done("BLOCK", "the new ranker is worse", est)
    fair = flip_delta is not None and flip_delta[2] <= tolerance
    check("fairness", fair, None if flip_delta is None else flip_delta[2], tolerance,
          "upper bound of the flip-rate increase")
    if not fair:
        worse = flip_delta is not None and flip_delta[1] > tolerance
        return done("BLOCK", "counterfactual flip rate got worse" if worse else
                    "fairness is not established within tolerance", est)
    if check("quality_better", est.low > 0, est.low, 0, "lower bound of the metric change"):
        return done("SHIP", "better, and no less stable under counterfactual edits", est)
    half = (est.high - est.low) / 2
    wanted = math.ceil(est.n_labelled * (half / max(abs(est.value), 1e-9)) ** 2)
    more = min(wanted, len(proxy)) - est.n_labelled
    if more <= 0 or more >= est.n_unlabelled - 2:
        return done("BLOCK", "no difference detectable with the available jobs", est)
    return done("LABEL N MORE", "direction not yet established", est, more)
