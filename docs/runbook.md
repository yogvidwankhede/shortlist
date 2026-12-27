# Runbook

| Symptom | Check | Action |
|---|---|---|
| Container never becomes healthy | logs for model load errors | give it 4 GiB; models are baked into the image |
| p95 latency up | `shortlist_search_seconds` on `/metrics` | the cross-encoder dominates: lower `RETRIEVE` in `serve.py` or add CPU |
| Cache hit rate near zero | `shortlist_cache_hits_total` | expected when queries differ; the cache is per process, 1024 entries |
| 422 responses | request body | job text 1 to 20,000 characters, `k` 1 to 50 |
| Ranking changed after a model update | `make experiments` | ship only with a SHIP certificate |

Rollback: redeploy the previous image tag. The service holds no state.
Drift: compare the distribution of top scores week to week; a shift without a release means the queries changed.

## Decisions
1. Pointwise rerankers only, so scores do not depend on the other candidates and can be audited one at a time.
2. Local models for judge and agent: no API key, no cost, no resume text leaves the machine.
3. Human labels are sampled uniformly at random: choosing by disagreement without reweighting biases the estimate.
4. The job is the unit of every interval; pairs within a job are not independent.
