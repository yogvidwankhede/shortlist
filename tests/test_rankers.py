import subprocess
import sys

import numpy as np

from shortlist.rankers import BM25, CrossEncoder, Dense, Hybrid, LambdaMART, cached, rank

JOB = "python search engineer"
RESUMES = ["registered nurse in a hospital", "python engineer who built search", "java developer"]


def fake_encode(texts):
    vocab = ["python", "search", "engineer", "nurse", "java"]
    m = np.array([[t.lower().split().count(w) for w in vocab] for t in texts], dtype=float)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def test_bm25_and_dense_put_the_matching_resume_first():
    for ranker in (BM25(RESUMES), Dense(fake_encode)):
        assert rank(ranker, JOB, RESUMES)[0] == 1


def test_hybrid_fuses_ranks_and_cross_encoder_uses_its_model():
    lengths = CrossEncoder(lambda pairs: [len(r) for _, r in pairs], name="len")
    assert rank(lengths, JOB, RESUMES)[0] == 1
    assert rank(Hybrid([BM25(RESUMES), Dense(fake_encode)]), JOB, RESUMES)[0] == 1


def test_ties_break_by_position_so_results_are_reproducible():
    flat = CrossEncoder(lambda pairs: [0.0] * len(pairs))
    assert rank(flat, JOB, RESUMES) == [0, 1, 2]


def test_lambdamart_learns_from_graded_groups():
    base = [BM25(RESUMES), Dense(fake_encode)]
    model = LambdaMART(base).fit([(JOB, RESUMES, [0, 3, 1])] * 30)
    assert rank(model, JOB, RESUMES)[0] == 1


def test_queries_and_unseen_texts_are_not_cached_forever():
    calls = []

    def encode(texts):
        calls.extend(texts)
        return fake_encode(texts)

    dense = Dense(cached(encode, ["python engineer"]))
    for _ in range(2):
        dense.score("a new query", ["python engineer"])
    assert calls.count("python engineer") == 1 and calls.count("a new query") == 2


def test_lightgbm_and_torch_can_train_in_one_process():
    """On macOS each ships its own OpenMP runtime; loading torch first segfaults LightGBM."""
    code = """
import shortlist.rankers
import torch, numpy as np, lightgbm as lgb
torch.randn(800, 800) @ torch.randn(800, 800)
rng = np.random.default_rng(0)
data = lgb.Dataset(rng.random((600, 4)), label=rng.integers(0, 4, 600), group=[30] * 20)
lgb.train({"objective": "lambdarank", "verbosity": -1, "num_threads": 4}, data, 20)
"""
    assert subprocess.run([sys.executable, "-c", code], check=False, timeout=200).returncode == 0
