.PHONY: data check labels experiments report gate serve

data:
	uv run python -m shortlist.build data/sources.yaml out
	cp out/data-card.md docs/data-card.md

check:
	uv run ruff check
	uv run pytest -q

labels:
	uv run python -m shortlist.label_with_llm
	uv run python -m shortlist.label_with_llm llama3.2:3b

experiments:
	uv run python -m shortlist.experiments
	uv run python -m shortlist.bench
	$(MAKE) report

report:
	uv run python -m shortlist.report

gate:
	uv run python -m shortlist.report --check

serve:
	uv run uvicorn --factory shortlist.serve:demo_app --port 8080

demo:
	uv run python -m shortlist.static_demo
