"""Near-duplicate clustering and splits in which no job or resume cluster crosses over."""
import hashlib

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


def assign(docs: list[Doc], seed: int = 13) -> dict[str, str]:
    return {doc_id: _bucket(c, seed) for doc_id, c in cluster(docs).items()}


def split(corpus: Corpus, seed: int = 13) -> dict[str, list[Pair]]:
    where = assign(corpus.docs, seed)
    parts: dict[str, list[Pair]] = {"train": [], "dev": [], "test": []}
    for pair in sorted(corpus.pairs, key=lambda p: (p.job_id, p.resume_id)):
        if where[pair.job_id] == where[pair.resume_id]:
            parts[where[pair.job_id]].append(pair)
    return parts
