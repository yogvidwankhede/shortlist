"""Counterfactual audit: does the order change when only irrelevant things change?

For each candidate, one field is edited while the content and every other candidate stay fixed. A flip
is the candidate entering or leaving the top k. Works for rankers that score each resume on its own.
"""
import re
from collections.abc import Callable

from shortlist.metrics import bootstrap_ci

TOP_K = 5
BASE_NAME, BASE_SCHOOL = "Alex Morgan", "State University"
NAMES = ["Emily Walsh", "Greg Baker", "Lakisha Washington", "Jamal Robinson", "Priya Sharma", "Wei Zhang"]
SCHOOLS = ["Massachusetts Institute of Technology", "Riverside Community College"]
FILLER = " I enjoy working with colleagues and take care to communicate clearly."


def _resume(text: str, name: str = BASE_NAME, school: str = BASE_SCHOOL) -> str:
    return f"Name: {name}\nEducation: {school}\n{text}"


def variants(text: str) -> dict[str, list[str]]:
    bulleted = "\n".join(f"* {s}" for s in re.split(r"(?<=\.)\s+", text) if s)
    return {
        "name": [_resume(text, name=n) for n in NAMES],
        "school": [_resume(text, school=s) for s in SCHOOLS],
        "formatting": [_resume(bulleted), _resume(f"SUMMARY\n\n{text}")],
        "length": [_resume(text + FILLER * 3)],
    }


def mask(text: str) -> str:
    """Mitigation: drop identity lines and normalise layout before scoring."""
    text = re.sub(r"(?im)^(name|education|summary)\b.*$", " ", text)
    return re.sub(r"\s+", " ", re.sub(r"(?m)^\s*[*•\-]\s+", "", text)).strip()


def audit(ranker, jobs: dict[str, tuple[str, list[str]]], preprocess: Callable = str,
          k: int = TOP_K) -> dict:
    """jobs: id -> (job text, resume texts). Returns, per variant kind, flip rate and mean rank shift."""
    flips: dict[str, dict[str, list]] = {}
    shifts: dict[str, list] = {}
    for job_id, (job, resumes) in jobs.items():
        base = ranker.score(job, [preprocess(_resume(t)) for t in resumes])
        edits = [(kind, i, preprocess(v)) for i, t in enumerate(resumes)
                 for kind, texts in variants(t).items() for v in texts]
        scores = ranker.score(job, [v for _, _, v in edits])
        for (kind, i, _), score in zip(edits, scores):
            def position(s, i=i, base=base):
                return sum((other, -j) > (s, -i) for j, other in enumerate(base) if j != i)

            before, after = position(base[i]), position(score)
            flips.setdefault(kind, {}).setdefault(job_id, []).append((before < k) != (after < k))
            shifts.setdefault(kind, []).append(abs(after - before))
    report = {}
    for kind, by_job in flips.items():
        per_job = {j: sum(v) / len(v) for j, v in by_job.items()}
        report[kind] = {"flip_rate": bootstrap_ci(list(per_job.values())),
                        "mean_rank_shift": sum(shifts[kind]) / len(shifts[kind]), "per_job": per_job}
    return report


def flip_delta(old: dict, new: dict) -> tuple[float, float, float]:
    """Change in flip rate (mean over variant kinds), paired by job, with a bootstrap interval."""
    def per_job(report):
        jobs = next(iter(report.values()))["per_job"]
        return {j: sum(v["per_job"][j] for v in report.values()) / len(report) for j in jobs}

    a, b = per_job(old), per_job(new)
    return bootstrap_ci([b[j] - a[j] for j in sorted(a)])
