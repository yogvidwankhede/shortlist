"""Blind human labelling of job-resume pairs, and agreement between two labellers.

    python -m shortlist.label NAME                 label the frozen 500 (resumable; q quits)
    python -m shortlist.label --pilot N NAME       pilot round N: 30 dev pairs, new ones each round
    python -m shortlist.label --jobs NAME ID...    those jobs, one whole job at a time (for certificates)
    python -m shortlist.label --agreement A B      agreement between two labellers, overall and by source
"""
import hashlib
import json
import random
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from shortlist.load import read_jsonl
from shortlist.schema import Doc, Pair

LABELS = Path("data/labels")
SAMPLE_SIZE = 500
POOL = Path("results/labels/qwen3.5-4b/test.jsonl")
PILOT_SIZE = 30
USAGE = "usage: python -m shortlist.label NAME | --pilot N NAME | --agreement A B (NAME cannot be 'sample')"


def _by_job(pairs: list[Pair]) -> dict[str, list[Pair]]:
    jobs: dict[str, list[Pair]] = defaultdict(list)
    for pair in sorted(pairs, key=lambda p: (p.job_id, p.resume_id)):
        jobs[pair.job_id].append(pair)
    return jobs


def sample(pairs: list[Pair], docs: dict[str, Doc], n: int = SAMPLE_SIZE, seed: int = 13,
           per_job: int = 10, check: int = 50) -> list[Pair]:
    """Real-text jobs with `per_job` resumes each (half BM25 matches, half random), plus `check`
    synthetic pairs. Each returned pair carries its probability of being in the sample."""
    rng = random.Random(seed)
    synthetic = [p for p in pairs if docs[p.resume_id].source == "synthetic"]
    real = [p for p in pairs if docs[p.resume_id].source != "synthetic"]
    out: list[Pair] = []

    jobs = {j: c for j, c in _by_job(real).items() if len(c) >= per_job}
    wanted = min((n - check) // per_job, len(jobs))
    for job in rng.sample(sorted(jobs), wanted):
        top = [p for p in jobs[job] if p.origin != "random"]
        other = [p for p in jobs[job] if p.origin == "random"]
        take_other = min(per_job // 2, len(other))
        take_top = min(per_job - take_other, len(top))
        take_other = min(per_job - take_top, len(other))
        for group, k in ((top, take_top), (other, take_other)):
            out += [p.model_copy(update={"prob": p.prob * wanted / len(jobs) * k / len(group)})
                    for p in rng.sample(group, k)]

    checks = _by_job(synthetic)
    order = rng.sample(sorted(checks), len(checks))
    picked: list[Pair] = []
    used = 0
    for job in order:
        if len(picked) >= check:
            break
        picked += checks[job]
        used += 1
    out += [p.model_copy(update={"prob": used / len(checks)}) for p in picked[:check]]
    rng.shuffle(out)
    return out[:n]


def _hash(pair: Pair, docs: dict[str, Doc]) -> str:
    text = docs[pair.job_id].text + "\0" + docs[pair.resume_id].text
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def freeze(path: Path, pairs: list[Pair], docs: dict[str, Doc]) -> None:
    """Write the chosen pairs with a hash of their text, so grades can never attach to other text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({
        "job_id": p.job_id, "resume_id": p.resume_id, "sha": _hash(p, docs),
        "source": docs[p.resume_id].source, "origin": p.origin, "prob": p.prob}) + "\n" for p in pairs))


def load_frozen(path: Path, docs: dict[str, Doc]) -> list[Pair]:
    pairs = []
    for row in _read(path):
        pair = Pair(job_id=row["job_id"], resume_id=row["resume_id"], origin=row["origin"], prob=row["prob"])
        if pair.job_id not in docs or pair.resume_id not in docs:
            raise SystemExit(f"{path}: a sampled document is missing from the build: {pair.resume_id}")
        if _hash(pair, docs) != row["sha"]:
            raise SystemExit(f"{path}: the text of {pair.resume_id} or its job changed since sampling")
        pairs.append(pair)
    return pairs


def _read(path: Path) -> list[dict]:
    return read_jsonl(path)


def label_cli(pairs: list[Pair], docs: dict[str, Doc], out: Path,
              ask: Callable[[], str] | None = None, show: Callable[[str], None] = print,
              rubric: str = "", heading: Callable[[int], str] | None = None) -> None:
    ask = ask or input
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["job_id"], r["resume_id"]) for r in _read(out)}
    for number, pair in enumerate(pairs, start=1):
        if (pair.job_id, pair.resume_id) in done:
            continue
        title = heading(number - 1) if heading else f"{number} of {len(pairs)}"
        show(f"\n=== {title} ===\n\nJOB\n{docs[pair.job_id].text}\n\n"
             f"RESUME\n{docs[pair.resume_id].text}\n")
        while True:
            show("Grade 0-3 (see docs/rubric.md), q to quit")
            answer = ask().strip().lower()
            if answer == "q":
                return
            if answer in {"0", "1", "2", "3"}:
                break
        with out.open("a") as f:
            row = {"job_id": pair.job_id, "resume_id": pair.resume_id, "grade": int(answer), "rubric": rubric}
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


def _agreement(first: str, second: str) -> None:
    a, b = ({(r["job_id"], r["resume_id"]): r["grade"] for r in _read(LABELS / f"{name}.jsonl")}
            for name in (first, second))
    shared = sorted(a.keys() & b.keys())
    if not shared:
        raise SystemExit(f"no pairs graded by both '{first}' and '{second}'; check the names")
    source = {(r["job_id"], r["resume_id"]): r["source"]
              for f in sorted(LABELS.glob("*.jsonl")) for r in _read(f) if "source" in r}
    groups = {"all": shared}
    for key in shared:
        groups.setdefault(source.get(key, "unknown"), []).append(key)
    for name, keys in groups.items():
        alpha = agreement([a[k] for k in keys], [b[k] for k in keys])
        print(f"{name}: {len(keys)} shared pairs, alpha = {'undefined' if alpha is None else round(alpha, 4)}")


def _label(split_name: str, frozen: Path, size: int, out: Path, exclude: set[tuple[str, str]]) -> None:
    docs = {d["id"]: Doc(**d) for d in _read(Path("out/docs.jsonl"))}
    if not frozen.exists():
        candidates = [Pair(**p) for p in _read(Path(f"out/{split_name}.jsonl"))]
        candidates = [p for p in candidates if (p.job_id, p.resume_id) not in exclude]
        if size == SAMPLE_SIZE:
            pairs = sample(candidates, docs, size)
        else:
            pairs = sample(candidates, docs, size, seed=size, per_job=5, check=5)
        if len(pairs) < size:
            raise SystemExit(f"only {len(pairs)} usable {split_name} pairs; need {size}. Add the missing "
                             "sources, run `make data`, then label. The sample is frozen once written.")
        freeze(frozen, pairs, docs)
    rubric = hashlib.sha256(Path("docs/rubric.md").read_bytes()).hexdigest()[:8]
    label_cli(load_frozen(frozen, docs), docs, out, rubric=rubric)


def _label_jobs(name: str, jobs: list[str]) -> None:
    """Grade job by job: only a fully graded job counts, so a stop loses at most one job."""
    pool = read_jsonl(POOL)
    rng = random.Random(13)
    jobs = list(dict.fromkeys(jobs))
    pairs, titles = [], []
    for number, job in enumerate(jobs, start=1):
        resumes = [r["resume_id"] for r in pool if r["job_id"] == job]
        if not resumes:
            raise SystemExit(f"not in the judged pool: {job}")
        rng.shuffle(resumes)
        for position, resume in enumerate(resumes, start=1):
            pairs.append(Pair(job_id=job, resume_id=resume))
            titles.append(f"job {number} of {len(jobs)}, resume {position} of {len(resumes)}")
    docs = {d["id"]: Doc(**d) for d in _read(Path("out/docs.jsonl"))}
    rubric = hashlib.sha256(Path("docs/rubric.md").read_bytes()).hexdigest()[:8]
    label_cli(pairs, docs, LABELS / f"jobs-{name}.jsonl", rubric=rubric, heading=titles.__getitem__)


def main(argv: list[str]) -> None:
    if len(argv) == 3 and argv[0] == "--agreement":
        _agreement(argv[1], argv[2])
    elif len(argv) == 3 and argv[0] == "--pilot" and argv[1].isdigit():
        number, name = int(argv[1]), argv[2]
        frozen = LABELS / f"pilot-{number}.jsonl"
        earlier = {(r["job_id"], r["resume_id"]) for n in range(1, number)
                   for r in _read(LABELS / f"pilot-{n}.jsonl")}
        _label("dev", frozen, PILOT_SIZE, LABELS / f"pilot-{number}-{name}.jsonl", earlier)
    elif len(argv) >= 3 and argv[0] == "--jobs":
        _label_jobs(argv[1], argv[2:])
    elif len(argv) == 1 and not argv[0].startswith("-") and argv[0] != "sample":
        _label("test", LABELS / "sample.jsonl", SAMPLE_SIZE, LABELS / f"{argv[0]}.jsonl", set())
    else:
        raise SystemExit(USAGE)


if __name__ == "__main__":
    main(sys.argv[1:])
