.PHONY: data check

data:
	uv run python -m shortlist.build data/sources.yaml out
	cp out/data-card.md docs/data-card.md

check:
	uv run ruff check
	uv run pytest -q
