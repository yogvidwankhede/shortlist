"""Shared loading for the experiments: candidate pools, judge labels and per-job groups."""
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from shortlist.load import read_jsonl
from shortlist.rankers import rank
from shortlist.schema import Doc, Pair


def docs_by_id(out: Path = Path("out")) -> dict[str, Doc]:
    return {r["id"]: Doc(**r) for r in read_jsonl(Path(out) / "docs.jsonl")}


def split_pairs(name: str, out: Path = Path("out")) -> list[Pair]:
    return [Pair(**r) for r in read_jsonl(Path(out) / f"{name}.jsonl")]


def is_synthetic(job_id: str) -> bool:
    return job_id.startswith("synthetic:")


def sample_jobs(pairs: list[Pair], n: int, seed: int = 13) -> list[Pair]:
    """All synthetic pairs, plus every pair of `n` randomly chosen real-text jobs."""
    real = sorted({p.job_id for p in pairs if not is_synthetic(p.job_id)})
    keep = set(random.Random(seed).sample(real, min(n, len(real))))
    return [p for p in pairs if is_synthetic(p.job_id) or p.job_id in keep]


def candidates(pairs: list[Pair], docs: dict[str, Doc], retrievers: list, resume_ids: list[str],
               top_k: int = 10) -> list[Pair]:
    """Depth pooling: add each extra retriever's top results, so judging does not favour BM25."""
    by_job: dict[str, dict[str, Pair]] = {}
    for p in pairs:
        by_job.setdefault(p.job_id, {})[p.resume_id] = p
    texts = [docs[i].text for i in resume_ids]
    for job, have in by_job.items():
        if is_synthetic(job):  # synthetic jobs keep their four constructed resumes
            continue
        for retriever in retrievers:
            for i in rank(retriever, docs[job].text, texts)[:top_k]:
                have.setdefault(resume_ids[i], Pair(job_id=job, resume_id=resume_ids[i],
                                                    origin=retriever.name))
    return [p for _, have in sorted(by_job.items()) for _, p in sorted(have.items())]


def judge_pairs(judge, pairs: list[Pair], docs: dict[str, Doc], workers: int = 4) -> list[dict]:
    with ThreadPoolExecutor(workers) as pool:
        grades = pool.map(lambda p: judge.grade(docs[p.job_id].text, docs[p.resume_id].text), pairs)
        return [{"job_id": p.job_id, "resume_id": p.resume_id, "grade": g}
                for p, g in zip(pairs, grades) if g is not None]


def groups(rows: list[dict], docs: dict[str, Doc]) -> dict[str, tuple]:
    """job id -> (job text, resume ids, resume texts, grades), in resume-id order."""
    out: dict[str, tuple] = {}
    for r in sorted(rows, key=lambda r: (r["job_id"], r["resume_id"])):
        _, ids, texts, grades = out.setdefault(r["job_id"], (docs[r["job_id"]].text, [], [], []))
        ids.append(r["resume_id"])
        texts.append(docs[r["resume_id"]].text)
        grades.append(r["grade"])
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def split_resumes(name: str, docs: dict[str, Doc], out: Path = Path("out")) -> list[str]:
    """Every real-text resume assigned to a split, whether or not BM25 ever surfaced it."""
    where = json.loads((Path(out) / "where.json").read_text())
    return sorted(i for i, split in where.items()
                  if split == name and docs[i].kind == "resume" and not i.startswith("synthetic:"))
