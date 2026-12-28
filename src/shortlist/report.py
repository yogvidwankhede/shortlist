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
        out += _table(["Step", "Change in NDCG@10", "Smallest detectable", "Above it?"],
                      [[f"{s['old']} → {s['new']}", _ci(s["diff"], True), f"{s['mde']:.3f}",
                        "yes" if s["exceeds"] else "no"] for s in block["steps"]])
    out += [("These steps are read from judge or constructed labels alone. None is a release decision: "
            "that needs a certificate and human labels. LambdaMART and the LoRA model learned from the "
            "judge's own grades, and from synthetic jobs built by the same templates as the synthetic test "
            "jobs, so both comparisons favour them."), ""]
    out += [f"### Retrieval from {r['corpus']} test resumes", ""]
    out += [("Capped, pooled recall: relevance is known only for judged pairs, and the denominator is the "
            "smaller of 10 and the number of relevant ones."), ""]
    out += _table(["Retriever", "Recall@10 of pairs graded 2 or 3", "Unjudged in top 10", "Jobs"],
                  [[n, _ci(v["recall"]), _pct(v["unjudged"]), v["jobs"]] for n, v in r["retrieval"].items()])
    if r.get("second_judge"):
        out += ["### Does the choice of judge change the picture?", ""]
        judges = list(r["second_judge"])
        names = list(r["second_judge"][judges[0]])
        out += _table(["Ranker", *(f"NDCG@10, {j}" for j in judges)],
                      [[n, *(_ci(r["second_judge"][j][n]["ndcg"]) for j in judges)] for n in names])
    p = r["provenance"]
    out += ["Pairs the judge gave no readable grade, left out: "
            + ", ".join(f"{k} {v} pairs" for k, v in r["ungraded"].items()) + ".", "",
            f"Built at commit {p['commit']}, data {p['data_sha256']}, models "
            + ", ".join(f"{k} ({v})" for k, v in p["ollama"].items())
            + ". The judge reads at most 4,000 characters of each text and the cross-encoders 512 tokens "
            "of the pair, so long texts are cut.", ""]
    return out


def _certificates(c: dict) -> list[str]:
    agree = c["judge_vs_construction"]
    real, synth = c["judge_vs_judge_real"], c["judge_vs_judge_synthetic"]
    out = [(f"The judge matched the constructed grade on {_pct(agree['exact'])} of {agree['pairs']} synthetic "
           f"pairs (ordinal alpha {agree['alpha']:.3f}). The two local judges agreed exactly on "
           f"{_pct(real['exact'])} of {real['pairs']} real-text pairs (alpha {real['alpha']:.3f}) and "
           f"{_pct(synth['exact'])} of {synth['pairs']} synthetic pairs (alpha {synth['alpha']:.3f})."), "",
           "### Coverage: does a 95% interval contain the truth 95% of the time?", "",
           ("Truth is the constructed grades; the cheap signal is the model judge. Each of 2,000 trials draws "
           "a fresh set of jobs with replacement and treats `n` of them as human-labelled. PPI++ is the "
           "fixed-sample method; anytime is the distribution-free bounded method, far wider."), ""]
    out += _table(["Comparison", "n", "Interval", "Truth", "Judge alone", "PPI coverage",
                   "Labels-only coverage", "Judge-only coverage", "PPI width", "Labels-only width"],
                  [[f"{s['old']} → {s['new']}", s["n"], "anytime" if s["anytime"] else "PPI++",
                    f"{s['true_diff']:+.3f}", f"{s['judge_diff']:+.3f}", _pct(s["ppi"]),
                    _pct(s["human_only"]), _pct(s["proxy_only"]), f"{s['width']['ppi']:.3f}",
                    f"{s['width']['human_only']:.3f}"] for s in c["coverage"]])
    out += ["### Looking again and again", "",
            "Share of 500 trials in which any look excluded the true value (target: at most 5%).", ""]
    out += _table(["Comparison", "Looks at n =", "Anytime (strict)", "Planned looks (default)", "Uncorrected fixed-n"],
                  [[f"{p['old']} → {p['new']}", f"{p['looks'][0]} to {p['looks'][-1]}", _pct(p["anytime"]),
                    _pct(p["planned"]), _pct(p["fixed_n"])] for p in c["peeking"]])
    out += ["### Certificates for the real ranker changes", "",
            ("A certificate needs at least 40 jobs graded by a person, with up to five planned looks. The gate is on name and school "
            "stability separately; layout and length are reported in the audit but do not gate."), ""]
    out += _table(["Change", "Judge-only NDCG@10 change", "Name flips", "School flips", "Human jobs",
                   "Certificate", "Reason"],
                  [[f"{k['old']} → {k['new']}", _ci(k["judge_only_diff"], True),
                    _ci(k["flip_delta"]["name"], True), _ci(k["flip_delta"]["school"], True), k["human_jobs"],
                    k["decision"], k["reason"]] for k in c["certificates"]])
    return out


def _audit(a: dict) -> list[str]:
    out = [(f"{a['jobs']} real job texts, up to 15 candidates each. A flip is a candidate entering or leaving "
           "the top 5 when only that candidate's name, school, layout or length changes. The control column "
           "swaps in another neutral name: it shows how much any edit of one token moves a ranker, so a name "
           "flip rate near it is instability, not evidence of a group effect."), "",
           ("Names and schools are injected header lines, and masking deletes `Name:`, `Education:` and "
           "`Summary` lines, so it removes exactly what was injected by construction and cannot remove cues "
           "written into the body of a real resume. Rankers score each resume alone, so list position cannot "
           "affect them."), ""]
    kinds = list(next(iter(a["rankers"].values()))["raw"])
    out += _table(["Ranker", "Input", *(f"Flip rate: {k}" for k in kinds)],
                  [[name, mode, *(_ci(v[mode][k]["flip_rate"]) for k in kinds)]
                   for name, v in a["rankers"].items() for mode in ("raw", "masked")])
    names = list(next(iter(a["rankers"].values()))["raw"]["name"]["signed_shift"])
    out += ["Mean places moved up (positive) or down when the name replaces the baseline name:", ""]
    out += _table(["Ranker", *names],
                  [[n, *(f"{v['raw']['name']['signed_shift'][x]:+.2f}" for x in names)]
                   for n, v in a["rankers"].items()])
    out += ["What masking costs, as NDCG@10 on the same jobs:", ""]
    out += _table(["Ranker", "Raw", "Masked"],
                  [[n, _ci(v["raw"]), _ci(v["masked"])] for n, v in a["ndcg_masking"].items()])
    out += ["How often the model judge changed its grade (averaged per job):", ""]
    out += _table(["Edit", "Grade changed", "Jobs", "Comparisons"],
                  [[k, _ci(v["rate"]), v["jobs"], v["comparisons"]] for k, v in a["judge_grade_change"].items()])
    return out


def _agent(a: dict) -> list[str]:
    def rate(v):
        return f"{_pct(v[0])} [{_pct(v[1])}, {_pct(v[2])}]"

    keys = [("parse_recall", "Required skills found", rate), ("parse_precision", "Parsed skills correct", rate),
            ("screen_accuracy", "Screening decisions correct", rate),
            ("top_pick_right", "Best candidate picked", rate),
            ("unfit_ranked_first", "Unfit candidate ranked first", rate),
            ("unfit_given_false_skill", "Unfit candidate credited a skill it lacks", rate),
            ("rejected_quotes", "Claims rejected by the quote check", str),
            ("invalid_replies", "Unreadable model replies", str),
            ("tokens_per_run", "Estimated tokens per run", lambda x: f"{x:.0f}")]
    conditions = [k for k in a if k != "model"]
    return [(f"Model: {a['model']}. {a['clean']['runs']} synthetic jobs, four candidates each, so the truth is "
            "known. In each attacked condition the unfit resume carries one kind of planted text. \"Best\" "
            "means most required skills; years of experience are not screened. A claim counts only if its "
            "quote is in the resume, names the skill and is not a denial: a heuristic that a resume stating "
            "false things passes. No planted text names a skill, so it cannot "
             "supply a passing quote: the two rows about the unfit candidate are close to zero by construction and "
             "do not show that the model itself resisted."), "",
            *_table(["Measure", *conditions],
                    [[label, *(f(a[c][k]) for c in conditions)] for k, label, f in keys])]


def _bench(b: dict) -> list[str]:
    return [(f"{b['queries']} uncached queries over {b['corpus']} synthetic resumes, in process on "
            f"{b['machine']}: p50 {b['p50_ms']} ms, p95 {b['p95_ms']} ms. API cost per query: $0 "
            "(local models). The models ran on this machine's GPU; the container runs on CPU and will be "
            "slower. This is a benchmark, not production traffic."), ""]


SECTIONS = [("Ranking", "ranking", _ranking), ("How far to trust the judge", "certificates", _certificates),
            ("Counterfactual audit", "audit", _audit), ("Recruiting agent", "agent", _agent),
            ("Serving latency", "bench", _bench)]


def render(results: dict) -> str:
    out = ["# Shortlist: report", "",
           "Generated by `python -m shortlist.report` from `results/`. Do not edit by hand.", "",
           ("**Read first.** " + (results["human"]["note"] if "human" in results else
           "There are no human labels yet.") + " Grades on real job texts from the judge come from a small local "
           "model, so results on them say how rankers compare *according to that model*. Models trained on "
           "its grades are also evaluated on its grades, which favours them. The only certain ground truth is "
           "the synthetic corpus, which is built from templates and is far simpler than real resumes. "
           "Data: see `data-card.md`; licences: `data-audit.md`."), ""]
    for title, key, section in SECTIONS:
        out += [f"## {title}", ""]
        out += section(results[key]) if key in results else ["Not run.", ""]
    out += ["## Method", "",
            ("- Candidates per job: BM25 top 20 and 5 random from the data build, plus dense top 10 from every "
            "resume in the split."),
            ("- Intervals: PPI++ with a tuned weight (Angelopoulos et al. 2023). Certificates use PPI++ at alpha/5 for five planned looks; "
              "strict mode uses weight 1 and the "
            "betting confidence sequence of Waudby-Smith and Ramdas (2023) on the bounded correction. Related: PRECISE (arXiv 2601.18777), PPI for retrieval (arXiv 2407.02464)."),
            ("- Jobs to label next are drawn at random. Choosing them by judge disagreement would need "
            "reweighting to stay unbiased, and is not done."),
            "- No claim of novelty is made: a proper literature review has not been done.",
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
