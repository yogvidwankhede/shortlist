"""Near-duplicate clustering and splits in which no job or resume cluster crosses over."""
import hashlib
import re
from collections import Counter

from datasketch import MinHash, MinHashLSH

from shortlist.schema import Corpus, Doc, Pair

NUM_PERM = 128


def _shingles(text: str) -> set[bytes]:
    words = re.findall(r"[a-z0-9+#]+", text.lower())
    k = 3 if len(words) < 100 else 5
    return {" ".join(words[i:i + k]).encode() for i in range(max(len(words) - k + 1, 1))}


def cluster(docs: list[Doc], threshold: float = 0.6, containment: float = 0.8) -> dict[str, str]:
    """Map each doc id to its cluster id (the smallest doc id in the cluster).

    MinHash finds candidates generously; each is then checked exactly: Jaccard of at least `threshold`,
    or the shorter document at least `containment` inside the longer one (an extended copy).
    """
    parent: dict[str, str] = {}
    seen: dict[str, set[int]] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    lsh = MinHashLSH(threshold=0.4, num_perm=NUM_PERM)
    for doc in sorted(docs, key=lambda d: d.id):
        shingles = _shingles(doc.text)
        sketch = MinHash(num_perm=NUM_PERM)
        sketch.update_batch(list(shingles))
        mine = {hash(s) for s in shingles}
        parent[doc.id] = doc.id
        for other in lsh.query(sketch):
            shared = len(mine & seen[other])
            jaccard = shared / (len(mine) + len(seen[other]) - shared)
            if jaccard >= threshold or shared / min(len(mine), len(seen[other])) >= containment:
                a, b = sorted((find(doc.id), find(other)))
                parent[b] = a
        lsh.insert(doc.id, sketch)
        seen[doc.id] = mine
    return {doc_id: find(doc_id) for doc_id in parent}


def _bucket(cluster_id: str, seed: int) -> str:
    x = int.from_bytes(hashlib.sha256(f"{seed}:{cluster_id}".encode()).digest()[:8], "big") / 2**64
    return "train" if x < 0.70 else "dev" if x < 0.85 else "test"


def _group(clusters: dict[str, str], pairs: list[Pair], largest: int = 50) -> dict[str, str]:
    """Merge clusters linked by pairs, except where that chains more than `largest` docs together.

    The decision is made per linked component, so adding a densely linked source cannot change how any
    other source is split.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pair in pairs:
        a, b = sorted((find(clusters[pair.job_id]), find(clusters[pair.resume_id])))
        parent[b] = a
    size = Counter(find(c) for c in clusters.values())
    return {doc_id: find(c) if size[find(c)] <= largest else c for doc_id, c in clusters.items()}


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
