from fastapi.testclient import TestClient

from shortlist.rankers import BM25, CrossEncoder
from shortlist.serve import create_app

CORPUS = {"r1": "registered nurse", "r2": "python search engineer", "r3": "java developer"}


def _client():
    overlap = CrossEncoder(lambda pairs: [len(set(j.split()) & set(r.split())) for j, r in pairs])
    return TestClient(create_app(CORPUS, BM25(list(CORPUS.values())), overlap))


def test_search_returns_ranked_candidates_with_the_matched_terms():
    body = _client().post("/search", json={"job": "python engineer", "k": 2}).json()
    assert body["results"][0]["id"] == "r2"
    assert body["results"][0]["matched"] == ["engineer", "python"]
    assert len(body["results"]) == 2


def test_repeat_queries_are_cached_and_counted():
    client = _client()
    first = client.post("/search", json={"job": "python"}).json()
    second = client.post("/search", json={"job": "python"}).json()
    assert (first["cached"], second["cached"]) == (False, True)
    metrics = client.get("/metrics").text
    assert "shortlist_requests_total 2.0" in metrics and "shortlist_cache_hits_total 1.0" in metrics


def test_bad_input_is_rejected():
    client = _client()
    for body in ({"job": ""}, {"job": "x" * 20001}, {"job": "a", "k": 0}, {"job": "a", "k": 1000}):
        assert client.post("/search", json=body).status_code == 422


def test_health_and_demo_page():
    client = _client()
    assert client.get("/healthz").json() == {"status": "ok", "resumes": 3}
    assert "<form" in client.get("/").text


def test_top_score_distribution_is_exposed_for_drift_checks():
    client = _client()
    client.post("/search", json={"job": "python engineer"})
    assert "shortlist_top_score_count 1.0" in client.get("/metrics").text
