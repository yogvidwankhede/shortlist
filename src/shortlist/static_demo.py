"""Static demo for GitHub Pages: real searches over the synthetic corpus, computed ahead of time.

    uv run python -m shortlist.static_demo   # writes site/index.html
"""
import tempfile
from html import escape
from pathlib import Path

from fastapi.testclient import TestClient

from shortlist.load import read_jsonl
from shortlist.synth import FAMILIES, write

SITE = Path("site/index.html")
TOP = 8
REPO = "https://github.com/yogvidwankhede/shortlist"
STYLE = """body{font:16px/1.55 system-ui;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#1c1c1c}
details{border:1px solid #ddd;border-radius:8px;padding:.6rem 1rem;margin:.7rem 0}
summary{cursor:pointer;font-weight:600}li{margin:.9rem 0}small{display:block;color:#555}
@media(prefers-color-scheme:dark){body{background:#141414;color:#eee}details{border-color:#383838}
small{color:#aaa}a{color:#8ab4f8}}"""


def examples(rows: list[dict], app, job_ids: list[str]) -> list[dict]:
    """Ask the real service for each job, and note what each resume it returns was built with."""
    client = TestClient(app)
    built = {r["resume_id"]: r for r in rows}
    out = []
    for job_id in job_ids:
        job = next(r for r in rows if r["job_id"] == job_id)
        need = set(job["job_skills"])
        found = client.post("/search", json={"job": job["job_text"], "k": TOP}).json()["results"]
        out.append({"job": job["job_text"], "skills": job["job_skills"], "years": job["job_years"],
                    "results": [{"id": r["id"], "text": r["text"], "years": built[r["id"]]["resume_years"],
                                 "has": len(need & set(built[r["id"]]["resume_skills"]))} for r in found]})
    return out


def _result(r: dict, needed: int) -> str:
    note = f"By construction: has {r['has']} of {needed} required skills, {r['years']} years"
    return f"<li>{escape(r['text'])}<small>{note}</small></li>"


def page(found: list[dict]) -> str:
    blocks = []
    for n, e in enumerate(found):
        need = escape(f"{', '.join(e['skills'])}; {e['years']}+ years")
        blocks.append(f"<details{' open' if n == 0 else ''}><summary>{need}</summary><p>{escape(e['job'])}</p>"
                      f"<ol>{''.join(_result(r, len(e['skills'])) for r in e['results'])}</ol></details>")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Shortlist demo</title>
<style>{STYLE}</style></head><body><h1>Shortlist demo</h1>
<p>Job-to-resume search: BM25 and dense retrieval, then a cross-encoder reranker. These are real results
from the service, precomputed, so you cannot type your own job here.</p>
<p><strong>Synthetic jobs and resumes only.</strong> Under each result is what that resume really has, which the
ranker never sees. Resumes often name a skill only to say they lack it. Not a hiring tool.</p>
{''.join(blocks)}
<p><a href="{REPO}">Code</a> · <a href="{REPO}/blob/main/docs/report.md">Report</a></p></body></html>
"""


def main() -> None:
    from shortlist.serve import demo_app

    with tempfile.TemporaryDirectory() as tmp:
        write(Path(tmp) / "s.jsonl")
        rows = read_jsonl(Path(tmp) / "s.jsonl")
    # the first two jobs of each family, so every family appears
    chosen: dict[str, list[str]] = {}
    for r in rows:
        for family in FAMILIES:
            ids = chosen.setdefault(family, [])
            if r["grade"] == 3 and family in r["job_text"] and len(ids) < 2:
                ids.append(r["job_id"])
    SITE.parent.mkdir(exist_ok=True)
    SITE.write_text(page(examples(rows, demo_app(), [j for ids in chosen.values() for j in ids])))
    print(f"wrote {SITE}")


if __name__ == "__main__":
    main()
