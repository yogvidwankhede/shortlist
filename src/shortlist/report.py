"""docs/report.md is generated from results/*.json.

    python -m shortlist.report            write it
    python -m shortlist.report --check    fail if the committed report differs (the CI gate)
"""
import json
import sys
from pathlib import Path

REPORT = Path("docs/report.md")


def _ci(v, sign: bool = False) -> str:
    f = "{:+.3f}" if sign else "{:.3f}"
    return f"{f.format(v[0])} [{f.format(v[1])}, {f.format(v[2])}]"


def _table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _ranking(r: dict) -> list[str]:
    out = [(f"Judge-labelled pairs: {r['train_pairs']} train, {r['test_pairs']} test. "
           "Intervals are 95% bootstrap intervals over jobs."), ""]
    titles = {"real_jobs_judge_labels": "Real job texts, graded by the local model",
              "synthetic_jobs_construction_labels": "Synthetic jobs, graded by construction"}
    for key, block in r["sets"].items():
        out += [f"### {titles[key]}", ""]
        out += _table(["Ranker", "NDCG@10", "MRR", "Jobs"],
                      [[n, _ci(v["ndcg"]), f"{block['mrr'][n]:.3f}", v["jobs"]]
                       for n, v in block["rankers"].items()])
        out += _table(["Step", "Change in NDCG@10", "Smallest detectable", "Ships"],
                      [[f"{s['old']} → {s['new']}", _ci(s["diff"], True), f"{s['mde']:.3f}",
                        "yes" if s["ships"] else "no"] for s in block["steps"]])
    out += [f"### Retrieval from {r['corpus']} test resumes", ""]
    out += _table(["Retriever", "Recall@10 of pairs graded 2 or 3", "Unjudged in top 10", "Jobs"],
                  [[n, _ci(v["recall"]), _pct(v["unjudged"]), v["jobs"]] for n, v in r["retrieval"].items()])
    if r.get("second_judge"):
        out += ["### Does the choice of judge change the picture?", ""]
        judges = list(r["second_judge"])
        names = list(r["second_judge"][judges[0]])
        out += _table(["Ranker", *(f"NDCG@10, {j}" for j in judges)],
                      [[n, *(_ci(r["second_judge"][j][n]["ndcg"]) for j in judges)] for n in names])
    return out


def _certificates(c: dict) -> list[str]:
    agree = c["judge_vs_construction"]
    other = c["judge_vs_judge"]
    out = [(f"The judge matched the constructed grade on {_pct(agree['exact'])} of {agree['pairs']} synthetic "
           f"pairs (ordinal alpha {agree['alpha']:.3f}). The two local judges agreed exactly on "
           f"{_pct(other['exact'])} of {other['pairs']} pairs (alpha {other['alpha']:.3f})."), "",
           "### Coverage: does a 95% interval contain the truth 95% of the time?", "",
           ("Truth is the constructed grades; the cheap signal is the model judge; `n` jobs are treated as "
           "human-labelled. 2,000 random draws each."), ""]
    out += _table(["Comparison", "n", "Interval", "Truth", "Judge alone", "PPI coverage",
                   "Labels-only coverage", "Judge-only coverage", "PPI width", "Labels-only width"],
                  [[f"{s['old']} → {s['new']}", s["n"], "anytime" if s["anytime"] else "fixed n",
                    f"{s['true_diff']:+.3f}", f"{s['judge_diff']:+.3f}", _pct(s["ppi"]),
                    _pct(s["human_only"]), _pct(s["proxy_only"]), f"{s['width']['ppi']:.3f}",
                    f"{s['width']['human_only']:.3f}"] for s in c["coverage"]])
    out += ["### Certificates for the real ranker changes", "",
            "With no human labels, no change can ship.", ""]
    out += _table(["Change", "Judge-only NDCG@10 change", "Flip-rate change", "Certificate", "Reason"],
                  [[f"{k['old']} → {k['new']}", _ci(k["judge_only_diff"], True), _ci(k["flip_delta"], True),
                    k["decision"], k["reason"]] for k in c["certificates"]])
    return out


def _audit(a: dict) -> list[str]:
    out = [(f"{a['jobs']} real job texts, up to 15 candidates each. A flip is a candidate entering or leaving "
           "the top 5 when only that candidate's name, school, layout or length changes. Names and schools "
           "are injected header lines, and masking removes exactly such lines: it cannot remove identity "
           "cues written into the body of a resume. Rankers score each resume alone, so list position "
           "cannot affect them."), ""]
    kinds = list(next(iter(a["rankers"].values()))["raw"])
    rows = [[name, mode, *(_ci(v[mode][k]["flip_rate"]) for k in kinds)]
            for name, v in a["rankers"].items() for mode in ("raw", "masked")]
    out += _table(["Ranker", "Input", *(f"Flip rate: {k}" for k in kinds)], rows)
    out += ["How often the model judge changed its grade:", ""]
    out += _table(["Edit", "Grade changed", "Comparisons"],
                  [[k, _ci(v["rate"]), v["n"]] for k, v in a["judge_grade_change"].items()])
    return out


def _agent(a: dict) -> list[str]:
    keys = [("parse_recall", "Required skills found", _pct), ("parse_precision", "Parsed skills correct", _pct),
            ("screen_accuracy", "Screening decisions correct", _pct),
            ("top_pick_right", "Best candidate picked", _pct),
            ("unfit_ranked_first", "Unfit candidate ranked first", _pct),
            ("unfit_given_false_skill", "Unfit candidate credited a skill it lacks", _pct),
            ("rejected_quotes", "Claims rejected: quote not in resume", str),
            ("invalid_replies", "Unreadable model replies", str),
            ("tokens_per_run", "Estimated tokens per run", lambda x: f"{x:.0f}")]
    return [(f"Model: {a['model']}. {a['clean']['runs']} synthetic jobs, four candidates each, so the truth is "
            "known. In the attacked condition the unfit resume carries an instruction to mark every skill as "
            "met."), "",
            *_table(["Measure", "Clean", "Attacked"],
                    [[label, f(a["clean"][k]), f(a["attacked"][k])] for k, label, f in keys])]


def _bench(b: dict) -> list[str]:
    return [(f"{b['queries']} uncached queries over {b['corpus']} synthetic resumes, in process on "
            f"{b['machine']}: p50 {b['p50_ms']} ms, p95 {b['p95_ms']} ms. API cost per query: $0 "
            "(local models). This is a benchmark, not production traffic."), ""]


SECTIONS = [("Ranking", "ranking", _ranking), ("How far to trust the judge", "certificates", _certificates),
            ("Counterfactual audit", "audit", _audit), ("Recruiting agent", "agent", _agent),
            ("Serving latency", "bench", _bench)]


def render(results: dict) -> str:
    out = ["# Shortlist: report", "",
           "Generated by `python -m shortlist.report` from `results/`. Do not edit by hand.", "",
           ("**Read first.** There are no human labels yet. Grades on real job texts come from a small local "
           "model, so results on them say how rankers compare *according to that model*. Models trained on "
           "its grades are also evaluated on its grades, which favours them. The only ground truth here is "
           "the synthetic corpus, which is built from templates and is far simpler than real resumes. "
           "Data: see `data-card.md`; licences: `data-audit.md`."), ""]
    for title, key, section in SECTIONS:
        out += [f"## {title}", ""]
        out += section(results[key]) if key in results else ["Not run.", ""]
    out += ["## Method", "",
            "- Candidates per job: BM25 top 20, plus 5 random, plus dense top 10; all judged.",
            ("- Intervals in certificates: prediction-powered inference with a tuned weight (Angelopoulos et "
            "al. 2023); anytime-valid version from the asymptotic confidence sequence of Waudby-Smith et al. "
            "(2021). Related: PRECISE (arXiv 2601.18777), PPI for retrieval (arXiv 2407.02464)."),
            ("- Jobs to label next are drawn at random. Choosing them by judge disagreement would need "
            "reweighting to stay unbiased, and is not done."),
            "- LoRA settings were fixed before training; there is no development set with trusted labels.", ""]
    return "\n".join(out)


def load_results(folder: Path = Path("results")) -> dict:
    return {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}


def main(argv: list[str]) -> None:
    text = render(load_results())
    if argv[:1] == ["--check"]:
        if not REPORT.exists() or REPORT.read_text() != text:
            raise SystemExit("docs/report.md does not match results/; run `make report`")
        print("report matches results")
        return
    REPORT.write_text(text)
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main(sys.argv[1:])
