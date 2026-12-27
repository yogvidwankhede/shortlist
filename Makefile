data:
	uv run python -m shortlist.build data/sources.yaml out

check:
	uv run ruff check
	uv run pytest -q
