import random

import pytest

from shortlist.schema import Corpus, Doc, Pair
from shortlist.split import assign, cluster, split

WORDS = [f"w{i}" for i in range(5000)]


def _text(rng, n=200):
    return " ".join(rng.choices(WORDS, k=n))


def _doc(i, kind, text, source="s"):
    return Doc(id=i, source=source, kind=kind, text=text)


def _corpus(n=200):
    rng = random.Random(1)
    docs = [_doc(f"j{i}", "job", _text(rng)) for i in range(n)]
    docs += [_doc(f"r{i}", "resume", _text(rng)) for i in range(n)]
    pairs = [Pair(job_id=f"j{i}", resume_id=f"r{rng.randrange(n)}") for i in range(n)]
    return Corpus(docs=docs, pairs=pairs)


def test_near_copies_share_a_cluster():
    words = _text(random.Random(2)).split()
    changed = words[:100] + ["different"] + words[101:]
    ids = cluster([_doc("a:1", "resume", " ".join(words), "a"), _doc("b:9", "resume", " ".join(changed), "b"),
                   _doc("b:2", "resume", _text(random.Random(3)), "b")])
    assert ids["a:1"] == ids["b:9"] != ids["b:2"]


def test_no_cluster_crosses_splits():
    corpus = _corpus()
    corpus.docs.append(_doc("r_copy", "resume", corpus.docs[200].text))
    corpus.pairs += [Pair(job_id=f"j{i}", resume_id="r_copy") for i in range(20)]
    clusters, parts = cluster(corpus.docs), split(corpus)
    for side in ("job_id", "resume_id"):
        seen = {name: {clusters[getattr(p, side)] for p in pairs} for name, pairs in parts.items()}
        assert all(seen.values())
        assert not (seen["train"] & seen["dev"] or seen["train"] & seen["test"] or seen["dev"] & seen["test"])


def test_split_is_deterministic():
    assert split(_corpus()) == split(_corpus())


def test_assignment_is_near_70_15_15():
    names = list(assign(_corpus(1000).docs).values())
    assert abs(names.count("train") / len(names) - 0.70) < 0.04
    assert abs(names.count("test") / len(names) - 0.15) < 0.04


def test_self_contained_groups_are_split_whole_so_nothing_is_discarded():
    rng = random.Random(4)
    docs, pairs = [], []
    for j in range(100):
        docs.append(_doc(f"j{j}", "job", _text(rng)))
        for k in range(4):
            docs.append(_doc(f"r{j}-{k}", "resume", _text(rng)))
            pairs.append(Pair(job_id=f"j{j}", resume_id=f"r{j}-{k}"))
    parts = split(Corpus(docs=docs, pairs=pairs))
    assert sum(map(len, parts.values())) == len(pairs)
    assert len(parts["test"]) > 30


def _edited(n_words, changed, appended=0, trials=60, seed=5):
    rng = random.Random(seed)
    docs = []
    for t in range(trials):
        words = _text(rng, n_words).split()
        other = list(words)
        for i in rng.sample(range(n_words), changed):
            other[i] = f"edit{rng.randrange(10**6)}"
        other += _text(rng, appended).split() if appended else []
        docs += [_doc(f"a:{t}", "resume", " ".join(words)), _doc(f"b:{t}", "resume", ". ".join(other).upper())]
    ids = cluster(docs)
    return sum(ids[f"a:{t}"] == ids[f"b:{t}"] for t in range(trials)) / trials


@pytest.mark.parametrize("n_words,changed,appended", [(40, 1, 0), (80, 3, 0), (200, 5, 0), (200, 0, 80)])
def test_edited_or_extended_copies_are_caught(n_words, changed, appended):
    assert _edited(n_words, changed, appended) >= 0.95


def test_a_dense_source_does_not_move_another_sources_documents():
    rng = random.Random(6)
    own, pairs = [], []
    for j in range(60):
        own.append(_doc(f"syn:j{j}", "job", _text(rng)))
        for k in range(4):
            own.append(_doc(f"syn:r{j}-{k}", "resume", _text(rng)))
            pairs.append(Pair(job_id=f"syn:j{j}", resume_id=f"syn:r{j}-{k}"))
    dense = [_doc(f"d:j{i}", "job", _text(rng)) for i in range(100)]
    dense += [_doc(f"d:r{i}", "resume", _text(rng)) for i in range(100)]
    crossed = [Pair(job_id=f"d:j{rng.randrange(100)}", resume_id=f"d:r{rng.randrange(100)}") for _ in range(800)]
    alone = assign(own, pairs=pairs)
    together = assign(own + dense, pairs=pairs + crossed)
    assert all(together[d.id] == alone[d.id] for d in own)
