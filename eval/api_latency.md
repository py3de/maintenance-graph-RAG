# API latency (in-process, startup 210 ms; scripted agent, so no LLM time)

| Endpoint | Requests | Median | 95th percentile | Errors | Rate-limited |
|---|---|---|---|---|---|
| GET /health | 40 | 1.2 ms | 1.4 ms | 0 | 0 |
| POST /v1/search | 40 | 3.7 ms | 4.8 ms | 0 | 0 |
| POST /v1/diagnose | 40 | 2.1 ms | 2.5 ms | 0 | 0 |
| POST /v1/ask (extractive) | 40 | 3.9 ms | 4.4 ms | 0 | 0 |
| POST /v1/agent/runs | 40 | 17.5 ms | 19.7 ms | 0 | 0 |
