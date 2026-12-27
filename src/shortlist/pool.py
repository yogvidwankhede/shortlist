"""Candidate pairs for sources without any: the BM25 top matches plus random resumes, per job."""
import math
import random
import re
from collections import Counter, defaultdict
from heapq import nsmallest

from shortlist.schema import Doc, Pair

K1, B = 1.2, 0.75


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#.]*[a-z0-9+#]", text.lower())


def pool(docs: list[Doc], top_k: int = 20, n_random: int = 5, seed: int = 13) -> list[Pair]:
    jobs = sorted((d for d in docs if d.kind == "job"), key=lambda d: d.id)
    resumes = sorted((d for d in docs if d.kind == "resume"), key=lambda d: d.id)
    if not jobs or not resumes:
        return []
    index: dict[str, list[tuple[int, int]]] = defaultdict(list)
    lengths = []
    for i, doc in enumerate(resumes):
        counts = Counter(_tokens(doc.text))
        lengths.append(sum(counts.values()))
        for term, tf in counts.items():
            index[term].append((i, tf))
    avg, n = sum(lengths) / len(lengths) or 1, len(resumes)
    rng = random.Random(seed)
    pairs = []
    for job in jobs:
        scores: dict[int, float] = defaultdict(float)
        for term in sorted(set(_tokens(job.text))):
            postings = index.get(term, [])
            idf = math.log(1 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, tf in postings:
                scores[i] += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * lengths[i] / avg))
        top = nsmallest(top_k, scores, key=lambda i: (-scores[i], i))
        taken = set(top)
        rest = [i for i in range(n) if i not in taken]
        extra = rng.sample(rest, min(n_random, len(rest)))
        odds = {i: ("bm25", 1.0) for i in top} | {i: ("random", len(extra) / len(rest)) for i in extra}
        pairs += [Pair(job_id=job.id, resume_id=resumes[i].id, origin=odds[i][0], prob=odds[i][1])
                  for i in sorted(odds)]
    return pairs
