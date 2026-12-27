"""Blind human labelling of job-resume pairs, and agreement between two labellers.

    python -m shortlist.label NAME                 label (resumable; q quits)
    python -m shortlist.label --agreement A B      agreement between two labellers
"""
import json
import random
import sys
from collections import defaultdict
from collections.abc import Callable
from itertools import cycle
from pathlib import Path

from shortlist.schema import Doc, Pair

LABELS = Path("data/labels")
SAMPLE_SIZE = 500


def sample(pairs: list[Pair], docs: dict[str, Doc], n: int = 500, seed: int = 13) -> list[Pair]:
    """Take turns between sources, and between grades within a source, until n pairs are drawn."""
    rng = random.Random(seed)
    strata: dict[str, dict[str, list[Pair]]] = defaultdict(lambda: defaultdict(list))
    for pair in sorted(pairs, key=lambda p: (p.job_id, p.resume_id)):
        strata[docs[pair.resume_id].source][str(pair.grade)].append(pair)
    queues = {}
    for source, grades in sorted(strata.items()):
        piles = [grades[g] for g in sorted(grades)]
        for pile in piles:
            rng.shuffle(pile)
        queue = []
        for pile in cycle(piles):
            if not any(piles):
                break
            if pile:
                queue.append(pile.pop())
        queues[source] = queue[::-1]
    out: list[Pair] = []
    while len(out) < n and any(queues.values()):
        for queue in queues.values():
            if queue and len(out) < n:
                out.append(queue.pop())
    rng.shuffle(out)
    return out


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def label_cli(pairs: list[Pair], docs: dict[str, Doc], out: Path,
              ask: Callable[[], str] = input, show: Callable[[str], None] = print) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["job_id"], r["resume_id"]) for r in _read(out)}
    for number, pair in enumerate(pairs, start=1):
        if (pair.job_id, pair.resume_id) in done:
            continue
        show(f"\n=== {number} of {len(pairs)} ===\n\nJOB\n{docs[pair.job_id].text}\n\n"
             f"RESUME\n{docs[pair.resume_id].text}\n")
        while True:
            show("Grade 0-3 (see docs/rubric.md), q to quit")
            answer = ask().strip().lower()
            if answer == "q":
                return
            if answer in {"0", "1", "2", "3"}:
                break
        with out.open("a") as f:
            row = {"job_id": pair.job_id, "resume_id": pair.resume_id, "grade": int(answer)}
            f.write(json.dumps(row) + "\n")


def agreement(a: list[int], b: list[int]) -> float | None:
    """Krippendorff's alpha, ordinal, two labellers, no missing values. None when undefined."""
    if len(a) != len(b):
        raise ValueError("both labellers must grade the same items")
    values = sorted(set(a) | set(b))
    observed: dict[tuple[int, int], int] = defaultdict(int)
    totals: dict[int, int] = defaultdict(int)
    for x, y in zip(a, b):
        observed[x, y] += 1
        observed[y, x] += 1
        totals[x] += 1
        totals[y] += 1

    def distance(i: int, k: int) -> float:
        lo, hi = sorted((values.index(i), values.index(k)))
        between = sum(totals[v] for v in values[lo:hi + 1])
        return (between - (totals[i] + totals[k]) / 2) ** 2

    n = sum(totals.values())
    expected = sum(totals[i] * totals[k] * distance(i, k) for i in values for k in values)
    if not expected:
        return None
    return 1 - (n - 1) * sum(c * distance(i, k) for (i, k), c in observed.items()) / expected


def main(argv: list[str]) -> None:
    if argv[:1] == ["--agreement"]:
        first, second = ({(r["job_id"], r["resume_id"]): r["grade"] for r in _read(LABELS / f"{name}.jsonl")}
                         for name in argv[1:3])
        shared = sorted(first.keys() & second.keys())
        alpha = agreement([first[k] for k in shared], [second[k] for k in shared])
        print(f"{len(shared)} shared pairs, alpha = {'undefined' if alpha is None else round(alpha, 4)}")
        return
    docs = {d["id"]: Doc(**d) for d in _read(Path("out/docs.jsonl"))}
    frozen = LABELS / "sample.jsonl"
    if not frozen.exists():
        pairs = sample([Pair(**p) for p in _read(Path("out/test.jsonl"))], docs, SAMPLE_SIZE)
        if len(pairs) < SAMPLE_SIZE:
            raise SystemExit(f"only {len(pairs)} test pairs; need {SAMPLE_SIZE}. Add the missing sources, "
                             "run `make data`, then label. The sample is frozen once written.")
        frozen.parent.mkdir(parents=True, exist_ok=True)
        frozen.write_text("".join(json.dumps({"job_id": p.job_id, "resume_id": p.resume_id}) + "\n"
                                  for p in pairs))
    label_cli([Pair(**p) for p in _read(frozen)], docs, LABELS / f"{argv[0]}.jsonl")


if __name__ == "__main__":
    main(sys.argv[1:])
