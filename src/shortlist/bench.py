"""Latency of the demo service on this machine, in process (no network), cache off.

    python -m shortlist.bench      writes results/bench.json
"""
import json
import platform
import random
import time
from pathlib import Path

from fastapi.testclient import TestClient

from shortlist.serve import demo_app
from shortlist.synth import FAMILIES

QUERIES = 200


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(int(q * len(ordered)), len(ordered) - 1)]


def main() -> None:
    client, rng, times = TestClient(demo_app()), random.Random(13), []
    for n in range(QUERIES):
        skills = rng.sample(FAMILIES[rng.choice(sorted(FAMILIES))], 4)
        job = f"Opening {n}: engineer with {', '.join(skills)}."
        start = time.perf_counter()
        response = client.post("/search", json={"job": job})
        times.append((time.perf_counter() - start) * 1000)
        assert response.status_code == 200 and not response.json()["cached"]
    result = {"queries": QUERIES, "corpus": client.get("/healthz").json()["resumes"],
              "p50_ms": round(percentile(times, 0.5), 1), "p95_ms": round(percentile(times, 0.95), 1),
              "api_cost_usd": 0, "machine": f"{platform.system()} {platform.machine()}"}
    Path("results").mkdir(exist_ok=True)
    Path("results/bench.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
