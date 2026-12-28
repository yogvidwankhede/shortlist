"""Build the data and report page for the static app in site/ (GitHub Pages).

    uv run python -m shortlist.static_demo

The pages in site/ run the rankers in the visitor's browser; this writes what they load.
"""
import json
import re
import shutil
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt

from shortlist.audit import BASE_NAME, BASE_SCHOOL, CONTROL_NAME, NAMES, SCHOOLS
from shortlist.load import read_jsonl
from shortlist.pool import K1, B
from shortlist.synth import FAMILIES, write

SITE = Path("site")
REPO = "https://github.com/yogvidwankhede/shortlist"


def examples(rows: list[dict]) -> list[dict]:
    """The first two jobs of each family, so every family appears."""
    chosen: dict[str, dict] = {}
    for r in rows:
        for family in FAMILIES:
            mine = [c for c in chosen.values() if c["family"] == family]
            if family in r["job_text"] and len(mine) < 2 and r["job_id"] not in chosen:
                chosen[r["job_id"]] = {"family": family, "text": r["job_text"], "skills": r["job_skills"],
                                       "years": r["job_years"]}
    return sorted(chosen.values(), key=lambda j: j["family"])


def export(out: Path, rows: list[dict], encode, results: dict) -> None:
    """Write corpus.json, vectors.bin (float32, row order of corpus) and results.json."""
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    resumes = [{"id": r["resume_id"], "text": r["resume_text"], "skills": r["resume_skills"],
                "years": r["resume_years"]} for r in rows]
    vectors = np.asarray(encode([r["text"] for r in resumes]), dtype="<f4")
    vectors.tofile(out / "vectors.bin")
    corpus = {"dim": int(vectors.shape[1]), "bm25": {"k1": K1, "b": B}, "resumes": resumes,
              "jobs": examples(rows), "skills": sorted({s for v in FAMILIES.values() for s in v}),
              "names": NAMES, "schools": SCHOOLS, "control": CONTROL_NAME,
              "base": {"name": BASE_NAME, "school": BASE_SCHOOL}}
    (out / "corpus.json").write_text(json.dumps(corpus, separators=(",", ":")))
    (out / "results.json").write_text(json.dumps(results, separators=(",", ":")))


def report_html(markdown: str) -> str:
    body = MarkdownIt("commonmark", {"html": False}).enable("table").render(markdown)

    def anchor(m):
        return f'<h2 id="{re.sub(r"[^a-z0-9]+", "-", m[1].lower()).strip("-")}">{m[1]}</h2>'

    body = re.sub(r"<h2>(.*?)</h2>", anchor, body)
    body = body.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    body = body.replace("<div class=\"scroll\"><table>", '<div class="scroll"><table>')
    body = re.sub(r'href="([a-z-]+\.md)"', rf'href="{REPO}/blob/main/docs/\1"', body)
    toc = "".join(f'<a href="#{i}">{t}</a>' for i, t in re.findall(r'<h2 id="(.*?)">(.*?)</h2>', body))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Shortlist: report</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@600&family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&display=swap">
<meta name="theme-color" content="#f3ecdd">
<link rel="stylesheet" href="style.css"></head><body>
<header><a class="brand" href="./">Shortlist</a><nav><a href="./">Search</a><a href="dashboard.html">Dashboard</a>
<a href="report.html" aria-current="page">Report</a><a href="{REPO}">Code</a></nav></header>
<main class="doc"><nav class="toc" aria-label="Sections">{toc}</nav><article>{body}</article></main></body></html>
"""


def main() -> None:
    from shortlist.rankers import load_dense

    with tempfile.TemporaryDirectory() as tmp:
        write(Path(tmp) / "s.jsonl")
        rows = read_jsonl(Path(tmp) / "s.jsonl")
    results = {n: json.loads(Path(f"results/{n}.json").read_text())
               for n in ("ranking", "certificates", "audit", "agent", "bench", "human")}
    shutil.rmtree(SITE / "data", ignore_errors=True)
    export(SITE / "data", rows, load_dense().encode, results)
    (SITE / "report.html").write_text(report_html(Path("docs/report.md").read_text()))
    print(f"wrote {SITE}/data and {SITE}/report.html")


if __name__ == "__main__":
    main()
