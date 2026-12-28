# Shortlist

[![ci](https://github.com/yogvidwankhede/shortlist/actions/workflows/ci.yml/badge.svg)](https://github.com/yogvidwankhede/shortlist/actions/workflows/ci.yml)

Job-to-resume ranking, built to answer one question: **how far can LLM-written relevance labels be trusted
when deciding which ranker is better?**

Full numbers, with intervals: [docs/report.md](docs/report.md).

[Static demo](https://yogvidwankhede.github.io/shortlist/): precomputed searches over synthetic resumes.

> **Read first.** 45 real jobs were graded by people: about 30 graders in about an hour, merged into one file that
> does not record who graded what. Treat the certificates that use these grades as provisional. All three ranker
> changes tested came out **BLOCK**, on name or school stability. Details are at the top of the report.

## What it found

- **The judge alone is not enough.** Over 2,000 trials, a 95% interval built from judge labels alone contained
  the truth as rarely as 76%. Prediction-powered intervals (PPI++) with 20 to 80 ground-truth jobs stayed
  between 93.5% and 95.2%, with one half to two thirds the width of using those jobs alone. Truth here is synthetic.
- **Two local judges disagree a lot** on real text: same grade on 42% of 1,283 pairs.
- **Peeking costs.** Re-testing five times at the usual level missed the truth in 12% to 14% of trials; the
  planned-looks correction kept it between 3.0% and 3.6%. The distribution-free interval never missed, and was too wide
  to decide anything.
- **Name edits move rankers**, but for dense retrieval and LambdaMART a swap between two neutral names moves
  them nearly as much: instability, which the data cannot separate from a group effect.

- **Agent, on synthetic jobs:** 81% of screening decisions correct, the best candidate picked in 93% of 30
  jobs, and 11 to 15 claims per run of 30 jobs rejected because the quoted evidence did not hold up. The attack
  tests are weak: none of the planted texts names a skill, so the quote check blocks them by construction.

## What is in it

- **Data:** licence gate, contact scrubbing, leak-free splits, pooled candidates, a blind labelling tool with a
  [rubric](docs/rubric.md). Current build: [data card](docs/data-card.md); licences: [audit](docs/data-audit.md).
- **Ranking:** BM25, dense retrieval, hybrid, cross-encoder, LambdaMART, a LoRA-tuned cross-encoder.
- **Decision certificates:** SHIP, BLOCK or LABEL N MORE for a ranker change, gating on quality and on name
  and school stability.
- **Counterfactual audit** of rankers and of the model judge.
- **Recruiting agent** that screens with quoted evidence and drafts outreach. It has no send tool.
- **Service:** FastAPI with metrics, a container, [Terraform for Cloud Run](infra/main.tf) (validated, never
  applied), a [runbook](docs/runbook.md) and CI.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Tests need no model and no data.

```bash
uv sync
make check   # lint and tests
make data    # docs, splits and docs/data-card.md
make serve   # demo on synthetic resumes, http://localhost:8080
```

To reproduce the report, install [Ollama](https://ollama.com), then:

```bash
ollama pull qwen3.5:4b
ollama pull llama3.2:3b
make labels experiments
```

Everything runs locally: no API key and no cost. CI checks that the report matches `results/`.

Without the Djinni files, `make data` builds the synthetic corpus only and reports the missing sources.
To include them, put each `train-00000-of-00001.parquet` under `data/raw/djinni-jobs-en/` and
`data/raw/djinni-cvs-en/`, from the Hugging Face datasets
[jobs](https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-english) and
[candidate profiles](https://huggingface.co/datasets/lang-uk/recruitment-dataset-candidate-profiles-english)
(revisions pinned in `data/sources.yaml`). Raw third-party text is never committed.

## Label

```bash
uv run python -m shortlist.label --pilot 1 NAME    # 30 practice pairs, then revise the rubric
uv run python -m shortlist.label NAME              # the frozen 500, resumable
uv run python -m shortlist.label --jobs NAME ID...  # whole jobs, which certificates need
uv run python -m shortlist.label --agreement A B   # agreement between two labellers
```

## Limits

- Scrubbing is pattern-based. Names and employers are not removed, and unusual contact formats can slip through.
- This is a research project, not a hiring tool. It has not been deployed and has served no real users.
- LambdaMART and LoRA train on the judge's grades and are then scored by them, which favours them.
- No vector index or request batching: the corpus is small enough to score in memory.
- No claim of novelty: no proper literature review has been done.

## Licence

[MIT](LICENSE) for the code. The datasets keep their own licences: see [the audit](docs/data-audit.md).
