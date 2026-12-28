# Shortlist

[![ci](https://github.com/yogvidwankhede/shortlist/actions/workflows/ci.yml/badge.svg)](https://github.com/yogvidwankhede/shortlist/actions/workflows/ci.yml)
[![pages](https://github.com/yogvidwankhede/shortlist/actions/workflows/pages.yml/badge.svg)](https://github.com/yogvidwankhede/shortlist/actions/workflows/pages.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Job-to-resume ranking, built to answer one question: **how far can LLM-written relevance labels be trusted
when deciding which ranker is better?**

### [Live search](https://yogvidwankhede.github.io/shortlist/) · [Dashboard](https://yogvidwankhede.github.io/shortlist/dashboard.html) · [Report](https://yogvidwankhede.github.io/shortlist/report.html)

The live search runs the rankers in your browser over 1,200 synthetic resumes. Type any job, switch between
ranking stages, and test whether changing only a candidate's name or school moves their place.

[![Dashboard: three ranker changes blocked, with coverage and certificate results](docs/img/dashboard.png)](https://yogvidwankhede.github.io/shortlist/dashboard.html)

## Results

| Finding | Number | Evidence |
|---|---|---|
| A 95% interval from LLM labels alone can miss badly | covered the truth as rarely as **76%** | synthetic, 2,000 trials |
| Adding a few known grades fixes it (PPI++) | **93.5% to 95.2%** coverage, 20 to 80 graded jobs | synthetic |
| Two local LLM judges disagree on real text | same grade on **42%** of 1,283 pairs | real job texts |
| Peeking breaks intervals | **12% to 14%** misses uncorrected, **3.0% to 3.6%** with planned looks | synthetic, 500 trials |
| Screening agent | **81%** of decisions correct, best candidate picked in **93%** of 30 jobs | synthetic |

### Ranking quality (NDCG@10)

| Ranker | Real job texts, graded by a small LLM (120 jobs) | Synthetic jobs, known grades (60 jobs) |
|---|---|---|
| BM25 | 0.552 | 0.943 |
| Dense (bge-small) | 0.542 | 0.910 |
| Hybrid | 0.625 | 0.936 |
| Cross-encoder | 0.573 | 0.870 |
| LambdaMART | 0.633 | **0.974** |
| LoRA cross-encoder | **0.670** | 0.939 |

The two sets disagree on which ranker is best, which is the problem this project is about. LambdaMART and LoRA
also learned from the judge's grades, which favours them on the first column.

### Release certificates

| Ranker change | Quality change (NDCG@10, 95% interval) | Decision | Why |
|---|---|---|---|
| BM25 → cross-encoder | +0.045 [-0.040, +0.131] | **BLOCK** | name stability not established |
| Cross-encoder → LoRA | +0.092 [+0.036, +0.148] | **BLOCK** | school stability not established |
| Cross-encoder → LambdaMART | +0.083 [+0.030, +0.137] | **BLOCK** | name flip rate got worse |

Two of the three raise quality and are still blocked.

> **These certificates are provisional.** Their 45 human-graded jobs came from about 30 people in about an hour,
> merged into one file that does not record who graded what, and they match Claude Opus 5.6 on 91% of pairs
> after the first job. See [data/labels](data/labels/README.md).

Full numbers with intervals: [docs/report.md](docs/report.md).

## How it works

```mermaid
flowchart LR
  J[Job text] --> B[BM25]
  J --> D[Dense retrieval]
  B --> H[Rank fusion]
  D --> H
  H --> R[Reranker]
  R --> S[Shortlist]
  R --> A[Counterfactual audit]
  L[LLM grades] --> P[PPI++ certificate]
  G[Human grades] --> P
  A --> P
  P --> V{SHIP / BLOCK / LABEL MORE}
```

## What is in it

- **Data:** licence gate, contact scrubbing, leak-free splits, pooled candidates, a blind labelling tool with a
  [rubric](docs/rubric.md). Current build: [data card](docs/data-card.md); licences: [audit](docs/data-audit.md).
- **Ranking:** BM25, dense retrieval, hybrid, cross-encoder, LambdaMART, a LoRA-tuned cross-encoder.
- **Decision certificates:** SHIP, BLOCK or LABEL N MORE for a ranker change, gating on quality and on name
  and school stability.
- **Counterfactual audit** of rankers and of the model judge.
- **Recruiting agent** that screens with quoted evidence and drafts outreach. It has no send tool.
- **Web app:** static pages in [site/](site/) that run BM25 and 8-bit copies of the two models in the browser.
  On four example jobs, 8 or 9 of its top 10 matched the Python service.
- **Service:** FastAPI with metrics, a container, [Terraform for Cloud Run](infra/main.tf) (validated, never
  applied), a [runbook](docs/runbook.md) and CI.

## A note on the name tests

Name edits move rankers, but for dense retrieval and LambdaMART a swap
between two neutral names moves them nearly as much, so instability cannot be separated from a group effect.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Tests need no model and no data.

```bash
uv sync
make check   # lint and tests
make data    # docs, splits and docs/data-card.md
make serve   # search service on synthetic resumes, http://localhost:8080
make demo    # rebuild the data and report page under site/
python3 -m http.server -d site 8000   # the web app, http://localhost:8000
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
