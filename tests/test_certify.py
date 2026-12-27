import random

import pytest
from rubricon.core.schema import Verdict

from shortlist.certify import certify, coverage, ppi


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
    assert result["ppi"] >= (0.97 if anytime else 0.92)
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


def _jobs(effect, n_jobs=400, n_labelled=120, noise=0.05):
    rng = random.Random(4)
    truth = {f"j{i}": effect + rng.gauss(0, 0.1) for i in range(n_jobs)}
    proxy = {j: t + rng.gauss(0, noise) for j, t in truth.items()}
    return proxy, {j: truth[j] for j in list(truth)[:n_labelled]}


@pytest.mark.parametrize("effect,flip,expected", [
    (0.1, (0.0, -0.01, 0.01), "SHIP"),
    (-0.1, (0.0, -0.01, 0.01), "BLOCK"),
    (0.1, (0.2, 0.15, 0.25), "BLOCK"),
    (0.1, (0.0, -0.05, 0.2), "BLOCK"),
    (0.004, (0.0, -0.01, 0.01), "LABEL N MORE"),
])
def test_decision_table(effect, flip, expected):
    proxy, human = _jobs(effect, n_labelled=30 if expected == "LABEL N MORE" else 120)
    cert = certify(proxy, human, flip_delta=flip)
    assert cert.decision == expected
    assert cert.checks and all(isinstance(c.verdict, Verdict) for c in cert.checks)


def test_label_n_more_names_random_unlabelled_jobs():
    proxy, human = _jobs(0.004, n_labelled=30)
    cert = certify(proxy, human, flip_delta=(0.0, -0.01, 0.01))
    assert cert.more > 0 and cert.label_next
    assert not set(cert.label_next) & set(human)


def test_no_human_labels_can_never_ship():
    proxy, _ = _jobs(0.5)
    cert = certify(proxy, {}, flip_delta=(0.0, 0.0, 0.0))
    assert cert.decision == "LABEL N MORE"
    assert cert.estimate is None


def test_missing_fairness_evidence_blocks():
    proxy, human = _jobs(0.1)
    assert certify(proxy, human, flip_delta=None).decision == "BLOCK"
