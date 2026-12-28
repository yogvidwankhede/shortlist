import math

import pytest

from shortlist.metrics import bootstrap_ci, mde, mrr, ndcg, recall_at_k


def test_ndcg_matches_hand_computation():
    # gains 2^g-1 = [0, 7, 1]; ideal order [7, 1, 0]
    dcg = 7 / math.log2(3) + 1 / math.log2(4)
    ideal = 7 + 1 / math.log2(3)
    assert ndcg([0, 3, 1], k=10) == pytest.approx(dcg / ideal)


def test_ndcg_is_undefined_without_any_relevant_item():
    assert ndcg([0, 0], k=10) is None


def test_mrr_and_recall():
    assert mrr([0, 1, 2], threshold=2) == pytest.approx(1 / 3)
    assert recall_at_k(["a", "b", "c"], {"c", "z"}, k=3) == 0.5


def test_bootstrap_interval_contains_the_mean_and_is_deterministic():
    values = [0.1, 0.4, 0.5, 0.9, 0.3] * 8
    mean, lo, hi = bootstrap_ci(values)
    assert lo < mean < hi
    assert bootstrap_ci(values) == (mean, lo, hi)


def test_mde_shrinks_with_more_jobs():
    assert mde([0.1, -0.1] * 50) < mde([0.1, -0.1] * 10)
