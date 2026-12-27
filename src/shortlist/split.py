"""Near-duplicate clustering and splits in which no job or resume cluster crosses over."""
import hashlib
from collections import Counter

from datasketch import MinHash, MinHashLSH

from shortlist.schema import Corpus, Doc, Pair

NUM_PERM = 128


def _shingles(text: str) -> set[bytes]:
    words = text.lower().split()
    return {" ".join(words[i:i + 5]).encode() for i in range(max(len(words) - 4, 1))}


def cluster(docs: list[Doc], threshold: float = 0.8) -> dict[str, str]:
    """Map each doc id to its cluster id (the smallest doc id in the cluster)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    for doc in sorted(docs, key=lambda d: d.id):
        sketch = MinHash(num_perm=NUM_PERM)
        sketch.update_batch(list(_shingles(doc.text)))
        parent[doc.id] = doc.id
        for other in lsh.query(sketch):
            a, b = sorted((find(doc.id), find(other)))
            parent[b] = a
        lsh.insert(doc.id, sketch)
    return {doc_id: find(doc_id) for doc_id in parent}


def _bucket(cluster_id: str, seed: int) -> str:
    x = int.from_bytes(hashlib.sha256(f"{seed}:{cluster_id}".encode()).digest()[:8], "big") / 2**64
    return "train" if x < 0.70 else "dev" if x < 0.85 else "test"


def _group(clusters: dict[str, str], pairs: list[Pair], largest: float = 0.05) -> dict[str, str]:
    """Merge clusters linked by pairs, unless that chains more than `largest` of all docs together."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pair in pairs:
        a, b = sorted((find(clusters[pair.job_id]), find(clusters[pair.resume_id])))
        parent[b] = a
    grouped = {doc_id: find(c) for doc_id, c in clusters.items()}
    if grouped and max(Counter(grouped.values()).values()) > largest * len(grouped):
        return clusters
    return grouped


def assign(docs: list[Doc], seed: int = 13, pairs: list[Pair] = ()) -> dict[str, str]:
    groups = _group(cluster(docs), list(pairs))
    return {doc_id: _bucket(g, seed) for doc_id, g in groups.items()}


def partition(pairs: list[Pair], where: dict[str, str]) -> dict[str, list[Pair]]:
    """Keep a pair only when both of its documents landed in the same split."""
    parts: dict[str, list[Pair]] = {"train": [], "dev": [], "test": []}
    for pair in sorted(pairs, key=lambda p: (p.job_id, p.resume_id)):
        if where[pair.job_id] == where[pair.resume_id]:
            parts[where[pair.job_id]].append(pair)
    return parts


def split(corpus: Corpus, seed: int = 13) -> dict[str, list[Pair]]:
    return partition(corpus.pairs, assign(corpus.docs, seed, corpus.pairs))
