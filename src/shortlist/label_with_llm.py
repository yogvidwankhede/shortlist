"""Build the evaluation pools and grade them with a local model.

    python -m shortlist.label_with_llm [MODEL]
Writes results/labels/<model>/{test,train}.jsonl (IDs and grades only, no text). Resumable.
"""
import sys
from pathlib import Path

from shortlist.data import candidates, docs_by_id, judge_pairs, sample_jobs, split_pairs, write_jsonl
from shortlist.judge import MODEL, Judge
from shortlist.rankers import load_dense

REAL_JOBS = {"test": 120, "train": 60}
SECOND_JUDGE_JOBS = 40


def main(argv: list[str]) -> None:
    model = argv[0] if argv else MODEL
    jobs = REAL_JOBS if model == MODEL else {"test": SECOND_JUDGE_JOBS}
    docs, dense, judge = docs_by_id(), load_dense(), Judge(model)
    for split, n in jobs.items():
        pairs = split_pairs(split)
        resume_ids = sorted({p.resume_id for p in pairs if not p.resume_id.startswith("synthetic:")})
        pool = candidates(sample_jobs(pairs, n), docs, [dense], resume_ids)
        print(f"{split}: {len(pool)} pairs", flush=True)
        rows = []
        for start in range(0, len(pool), 500):
            rows += judge_pairs(judge, pool[start:start + 500], docs, workers=2)
            print(f"{split}: {min(start + 500, len(pool))}/{len(pool)} invalid={judge.invalid}", flush=True)
        write_jsonl(Path("results/labels") / model.replace(":", "-") / f"{split}.jsonl", rows)


if __name__ == "__main__":
    main(sys.argv[1:])
