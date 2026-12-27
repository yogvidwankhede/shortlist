# Shortlist

Job-to-resume search and ranking with evaluation you can check. Work in progress: stage 1, the data layer.

```bash
uv sync
make check   # lint and tests
make data    # build docs, leak-free splits and docs/data-card.md
uv run python -m shortlist.label --pilot 1 NAME     # 30 practice pairs; revise docs/rubric.md, then pilot 2
uv run python -m shortlist.label YOUR_NAME          # grade the frozen 500 (resumable)
uv run python -m shortlist.label --agreement A B    # agreement between two labellers
```

No ranking results yet. Sources and their licences: `docs/data-audit.md`.

The Djinni sources are read from `data/raw/djinni-jobs-en/` and `data/raw/djinni-cvs-en/` (parquet files
from the Hugging Face datasets and revisions pinned in `data/sources.yaml`). Raw third-party text is never committed.
