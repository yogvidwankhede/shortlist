"""Search service: retrieve, rerank, explain. The bundled demo serves synthetic resumes only.

    uvicorn --factory shortlist.serve:demo_app
"""
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from shortlist.load import read_jsonl
from shortlist.pool import _tokens
from shortlist.rankers import BM25, Hybrid, load_cross_encoder, load_dense, rank
from shortlist.synth import write

RETRIEVE = 50
PAGE = """<!doctype html><meta charset="utf-8"><title>Shortlist demo</title>
<style>body{font:16px/1.5 system-ui;max-width:44rem;margin:2rem auto;padding:0 1rem}
textarea{width:100%;height:7rem}li{margin:.75rem 0}</style>
<h1>Shortlist demo</h1><p>Synthetic resumes only. Not a hiring tool.</p>
<form><textarea id=job required>Backend engineer. Needs python and postgresql, 4 years.</textarea>
<button>Search</button></form><ol id=out></ol>
<script>document.querySelector("form").onsubmit=async e=>{e.preventDefault();
const r=await fetch("search",{method:"POST",headers:{"content-type":"application/json"},
body:JSON.stringify({job:document.getElementById("job").value})});const out=document.getElementById("out");
out.textContent="";for(const c of (await r.json()).results){const li=document.createElement("li");
li.textContent=c.text+" — matched: "+c.matched.join(", ");out.append(li)}}</script>"""


class Query(BaseModel):
    job: str = Field(min_length=1, max_length=20000)
    k: int = Field(default=10, ge=1, le=RETRIEVE)


def create_app(corpus: dict[str, str], retriever, reranker) -> FastAPI:
    ids, texts = list(corpus), list(corpus.values())
    registry = CollectorRegistry()
    requests = Counter("shortlist_requests", "Search requests", registry=registry)
    hits = Counter("shortlist_cache_hits", "Searches answered from cache", registry=registry)
    latency = Histogram("shortlist_search_seconds", "Search latency", registry=registry)
    top_score = Histogram("shortlist_top_score", "Best reranker score per search", registry=registry,
                          buckets=(-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10))

    @lru_cache(maxsize=1024)
    def search(job: str) -> tuple:
        first = rank(retriever, job, texts)[:RETRIEVE]
        scores = reranker.score(job, [texts[i] for i in first])
        best = sorted(zip(scores, first), key=lambda x: (-x[0], x[1]))
        return tuple((ids[i], float(s)) for s, i in best)

    app = FastAPI(title="Shortlist")

    @app.post("/search")
    def post_search(query: Query) -> dict:
        requests.inc()
        with latency.time():
            before = search.cache_info().hits
            found = search(query.job)[:query.k]
            cached = search.cache_info().hits > before
        if cached:
            hits.inc()
        if found:
            top_score.observe(found[0][1])
        wanted = set(_tokens(query.job))
        return {"cached": cached, "results": [
            {"id": i, "score": s, "text": corpus[i], "matched": sorted(wanted & set(_tokens(corpus[i])))}
            for i, s in found]}

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "resumes": len(ids)}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return PAGE

    return app


def demo_corpus() -> dict[str, str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "synthetic.jsonl"
        write(path)
        return {r["resume_id"]: r["resume_text"] for r in read_jsonl(path)}


def demo_app() -> FastAPI:
    corpus = demo_corpus()
    texts = list(corpus.values())
    dense = load_dense(texts)
    return create_app(corpus, Hybrid([BM25(texts), dense]), load_cross_encoder())
