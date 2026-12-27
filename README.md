# Shortlist

[![ci](https://github.com/yogvidwankhede/shortlist/actions/workflows/ci.yml/badge.svg)](https://github.com/yogvidwankhede/shortlist/actions/workflows/ci.yml)

Job-to-resume ranking, built to answer one question: **how far can LLM-written relevance labels be trusted
when deciding which ranker is better?**

Work in progress. The data layer is built. There are no ranking results yet, and no human labels yet.

## Built so far

- **Licence gate.** A source loads only after its licence and provenance are recorded ([data audit](docs/data-audit.md)).
- **Contact scrubbing** of emails, phone numbers, links and handles before anything is written.
- **Leak-free splits.** Near-duplicate and extended copies are clustered (MinHash, then an exact check), so
  they never cross train, dev and test.
- **Candidate pooling.** BM25 matches plus random resumes, with each pair's sampling probability recorded.
- **Blind labelling tool** with a [rubric](docs/rubric.md), pilot rounds, labels tied to a hash of the graded
  text, and ordinal Krippendorff's alpha checked against the reference library.
- **Synthetic corpus** for testing the pipeline. Its grades come from templates, so it says nothing about
  ranking quality.

Current build: [data card](docs/data-card.md).

## Planned

Retrieval and ranking; a study of LLM labels against human labels, ending in ship / block / label-more
decisions with stated error; a counterfactual audit of an LLM ranker; serving; a recruiting agent.

## Run it

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make check   # lint and tests
make data    # docs, splits and docs/data-card.md
```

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
uv run python -m shortlist.label --agreement A B   # agreement between two labellers
```

## Limits

- Scrubbing is pattern-based. Names and employers are not removed, and unusual contact formats can slip through.
- This is a research project, not a hiring tool.
