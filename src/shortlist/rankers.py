"""Rankers share one method: score(job_text, resume_texts) -> one float per resume.

Heavy models are injected as callables so tests need no downloads; `load_*` build the real ones.
"""
import math
from collections import Counter
from collections.abc import Callable, Sequence

# Loaded before anything can import torch: on macOS the reverse order segfaults (two OpenMP runtimes).
import lightgbm as lgb

from shortlist.pool import K1, B, _tokens

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def order(scores: Sequence[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def rank(ranker, job: str, resumes: list[str]) -> list[int]:
    return order(ranker.score(job, resumes))


class BM25:
    name = "bm25"

    def __init__(self, corpus: list[str]):
        docs = [set(_tokens(t)) for t in corpus]
        self.n = len(docs)
        self.df = Counter(term for d in docs for term in d)
        self.avg = sum(len(_tokens(t)) for t in corpus) / max(self.n, 1) or 1

    def score(self, job: str, resumes: list[str]) -> list[float]:
        terms = sorted(set(_tokens(job)))
        out = []
        for text in resumes:
            tokens = _tokens(text)
            tf = Counter(tokens)
            norm = K1 * (1 - B + B * len(tokens) / self.avg)
            out.append(sum(
                math.log(1 + (self.n - self.df[t] + 0.5) / (self.df[t] + 0.5)) * tf[t] * (K1 + 1) / (tf[t] + norm)
                for t in terms if tf[t]))
        return out


class Dense:
    name = "dense"

    def __init__(self, encode: Callable):
        self.encode = encode  # list[str] -> array of unit vectors

    def score(self, job: str, resumes: list[str]) -> list[float]:
        return [float(x) for x in self.encode(resumes) @ self.encode([job])[0]]


class CrossEncoder:
    def __init__(self, predict: Callable, name: str = "cross-encoder"):
        self.predict, self.name = predict, name

    def score(self, job: str, resumes: list[str]) -> list[float]:
        return [float(x) for x in self.predict([(job, r) for r in resumes])]


class Hybrid:
    """Reciprocal rank fusion."""

    name = "hybrid"

    def __init__(self, rankers: list, k: int = 60):
        self.rankers, self.k = rankers, k

    def score(self, job: str, resumes: list[str]) -> list[float]:
        total = [0.0] * len(resumes)
        for ranker in self.rankers:
            for position, i in enumerate(rank(ranker, job, resumes)):
                total[i] += 1 / (self.k + position + 1)
        return total


class LambdaMART:
    """Gradient-boosted ranking over the base rankers' scores and two overlap features."""

    name = "lambdamart"

    def __init__(self, base: list):
        self.base, self.model = base, None

    def features(self, job: str, resumes: list[str]) -> list[list[float]]:
        columns = [r.score(job, resumes) for r in self.base]
        wanted = set(_tokens(job))
        rows = []
        for i, text in enumerate(resumes):
            tokens = _tokens(text)
            overlap = len(wanted & set(tokens)) / max(len(wanted), 1)
            rows.append([c[i] for c in columns] + [overlap, math.log1p(len(tokens))])
        return rows

    def fit(self, groups: list[tuple[str, list[str], list[int]]]) -> "LambdaMART":
        import numpy as np

        x = np.array([row for job, resumes, _ in groups for row in self.features(job, resumes)])
        y = [g for _, _, grades in groups for g in grades]
        self.model = lgb.train(
            {"objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 5,
             "seed": 13, "deterministic": True, "verbosity": -1, "num_threads": 4},
            lgb.Dataset(x, label=y, group=[len(r) for _, r, _ in groups]), num_boost_round=200)
        return self

    def score(self, job: str, resumes: list[str]) -> list[float]:
        import numpy as np

        return [float(x) for x in self.model.predict(np.array(self.features(job, resumes)))]


def cached(encode: Callable, corpus: list[str]) -> Callable:
    """Remember vectors for the corpus only; queries are encoded each time, so memory stays bounded."""
    import numpy as np

    keep = list(dict.fromkeys(corpus))
    known = dict(zip(keep, encode(keep))) if keep else {}

    def lookup(texts: list[str]):
        missing = list(dict.fromkeys(t for t in texts if t not in known))
        fresh = dict(zip(missing, encode(missing))) if missing else {}
        return np.stack([known[t] if t in known else fresh[t] for t in texts])

    return lookup


def load_dense(corpus: list[str] = (), model: str = DENSE_MODEL) -> Dense:
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model)
    def encode(texts: list[str]):
        return encoder.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)

    return Dense(cached(encode, list(corpus)))


def load_cross_encoder(model: str = CROSS_MODEL, name: str = "cross-encoder") -> CrossEncoder:
    from sentence_transformers import CrossEncoder as Model

    encoder = Model(model, max_length=512)
    return CrossEncoder(lambda pairs: encoder.predict(pairs, batch_size=32, show_progress_bar=False), name)
