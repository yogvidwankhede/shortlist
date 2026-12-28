FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev
ENV HF_HOME=/app/models
# bake the two models in so the container starts without network access
RUN uv run --no-dev python -c "from shortlist.rankers import load_dense, load_cross_encoder; load_dense(); load_cross_encoder()"
ENV HF_HUB_OFFLINE=1
RUN useradd --system app && chown -R app /app
USER app
EXPOSE 8080
CMD [".venv/bin/uvicorn", "--factory", "shortlist.serve:demo_app", "--host", "0.0.0.0", "--port", "8080"]
