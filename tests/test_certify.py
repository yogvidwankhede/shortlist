import random

import pytest
from rubricon.core.schema import Verdict

from shortlist.certify import PLANNED_LOOKS, certify, coverage, ppi


def _world(n=400, bias=0.15, seed=1, effect=0.05):
    rng = random.Random(seed)
    truth = [effect + rng.gauss(0, 0.2) for _ in range(n)]
    proxy = [t + bias + rng.gauss(0, 0.1) for t in truth]
    return truth, proxy


def test_ppi_removes_the_judges_bias():
    truth, proxy = _world()
    labelled = dict(enumerate(truth[:80]))
    est = ppi(dict(enumerate(proxy)), labelled)
    target = sum(truth) / len(truth)
    assert abs(est.value - target) < abs(sum(proxy) / len(proxy) - target)
    assert est.low < est.value < est.high


@pytest.mark.parametrize("anytime", [False, True])
def test_interval_coverage_is_at_least_nominal(anytime):
    truth, proxy = _world(bias=0.2, seed=2)
    result = coverage(truth, proxy, n_labelled=60, trials=400, anytime=anytime)
    assert result["ppi"] >= (0.95 if anytime else 0.92)
    assert result["proxy_only"] < 0.2


def test_peeking_after_every_batch_stays_within_the_error_rate():
    rng = random.Random(3)
    false_wins = 0
    for _ in range(200):
        truth = {i: rng.gauss(0, 0.2) for i in range(300)}
        proxy = {i: t + rng.gauss(0, 0.1) for i, t in truth.items()}
        false_wins += any(
            not ppi(proxy, {i: truth[i] for i in range(n)}, anytime=True).contains(0)
            for n in range(20, 200, 10))
    assert false_wins / 200 <= 0.05


_STABLE = {"name": (0.0, -0.01, 0.01), "school": (0.0, -0.01, 0.01)}


def _jobs(effect, n_jobs=400, n_labelled=120, noise=0.05):
    rng = random.Random(4)
    truth = {f"j{i}": effect + rng.gauss(0, 0.1) for i in range(n_jobs)}
    proxy = {j: t + rng.gauss(0, noise) for j, t in truth.items()}
    return proxy, {j: truth[j] for j in list(truth)[:n_labelled]}


@pytest.mark.parametrize("effect,name_flip,expected", [
    (0.2, (0.0, -0.01, 0.01), "SHIP"),
    (-0.2, (0.0, -0.01, 0.01), "BLOCK"),
    (0.2, (0.2, 0.15, 0.25), "BLOCK"),
    (0.2, (0.0, -0.05, 0.2), "BLOCK"),
    (0.008, (0.0, -0.01, 0.01), "LABEL N MORE"),
])
def test_decision_table(effect, name_flip, expected):
    proxy, human = _jobs(effect, n_jobs=3000, n_labelled=40 if expected == "LABEL N MORE" else 200)
    cert = certify(proxy, human, flip_delta={**_STABLE, "name": name_flip})
    assert cert.decision == expected, cert.reason
    assert cert.checks and all(isinstance(c.verdict, Verdict) for c in cert.checks)


def test_label_n_more_names_random_unlabelled_jobs():
    proxy, human = _jobs(0.008, n_jobs=3000, n_labelled=40)
    cert = certify(proxy, human, flip_delta=_STABLE)
    assert cert.more > 0 and cert.label_next
    assert not set(cert.label_next) & set(human)


def test_no_human_labels_can_never_ship():
    proxy, _ = _jobs(0.5)
    cert = certify(proxy, {}, flip_delta=_STABLE)
    assert cert.decision == "LABEL N MORE"
    assert cert.estimate is None


def test_missing_fairness_evidence_blocks():
    proxy, human = _jobs(0.1)
    assert certify(proxy, human, flip_delta=None).decision == "BLOCK"


def _skewed(rng, n, big_loss=0.05):
    """Mostly small gains, a few large losses, true mean exactly zero."""
    gain = big_loss * 0.8 / (1 - big_loss)
    return [-0.8 if rng.random() < big_loss else gain for _ in range(n)]


def test_skewed_differences_do_not_produce_false_wins_under_peeking():
    rng = random.Random(5)
    false_wins = 0
    for _ in range(100):
        truth = dict(enumerate(_skewed(rng, 300)))
        proxy = {i: t + rng.gauss(0, 0.05) for i, t in truth.items()}
        false_wins += any(ppi(proxy, {i: truth[i] for i in range(n)}, anytime=True).low > 0
                          for n in range(20, 200, 10))
    assert false_wins / 100 <= 0.05


def test_every_job_labelled_is_not_a_crash():
    proxy, human = _jobs(0.1, n_jobs=60, n_labelled=60)
    assert ppi(proxy, human).contains(sum(human.values()) / 60)


def test_coverage_study_notices_intervals_that_are_too_narrow():
    truth, proxy = _world(n=200, seed=7)
    honest = coverage(truth, proxy, n_labelled=80, trials=600)
    narrow = coverage(truth, proxy, n_labelled=80, trials=600, shrink=0.7)
    assert 0.92 <= honest["ppi"] <= 0.98
    assert narrow["ppi"] < 0.90


def test_one_worse_fairness_field_blocks_even_if_others_improve():
    proxy, human = _jobs(0.2)
    flips = {"name": (0.07, 0.04, 0.1), "school": (-0.1, -0.12, -0.08)}
    cert = certify(proxy, human, flip_delta=flips)
    assert cert.decision == "BLOCK" and "name" in cert.reason


def test_a_gain_too_small_to_ever_establish_is_not_promised_more_labels():
    proxy, human = _jobs(0.001, n_jobs=130, n_labelled=120)
    cert = certify(proxy, human, flip_delta=_STABLE)
    assert cert.decision == "BLOCK" and "not established" in cert.reason


def test_a_realistic_gain_can_be_certified_with_about_a_hundred_labels():
    proxy, human = _jobs(0.08, n_jobs=253, n_labelled=100)
    assert certify(proxy, human, flip_delta=_STABLE).decision == "SHIP"


def test_planned_looks_do_not_inflate_false_wins():
    rng = random.Random(11)
    false_wins = 0
    for _ in range(300):
        truth = {i: rng.gauss(0, 0.2) for i in range(300)}
        true_mean = sum(truth.values()) / 300
        truth = {i: t - true_mean for i, t in truth.items()}
        proxy = {i: t + rng.gauss(0.05, 0.1) for i, t in truth.items()}
        false_wins += any(ppi(proxy, {i: truth[i] for i in range(n)}, alpha=0.05 / PLANNED_LOOKS).low > 0
                          for n in (40, 80, 120, 160, 200))
    assert false_wins / 300 <= 0.05


def test_strict_mode_uses_the_distribution_free_interval():
    proxy, human = _jobs(0.08, n_jobs=253, n_labelled=100)
    strict = certify(proxy, human, flip_delta=_STABLE, strict=True)
    planned = certify(proxy, human, flip_delta=_STABLE)
    assert strict.estimate.high - strict.estimate.low > 3 * (planned.estimate.high - planned.estimate.low)
