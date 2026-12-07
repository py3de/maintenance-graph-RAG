# Ablation (2026-12-07, Python 3.13.18, x86_64)

Hybrid = BM25 + dense + knowledge graph, fused with RRF + graph bonus (then reranked where noted).
"Dense only" shows the embedding model on its own, on the hard set.

| Configuration | Std Hit@1 | Std R@5 | Hard Hit@1 | Hard MRR | Hard R@5 | Dense-only hard R@5 | p95 ms | Index s |
|---|---|---|---|---|---|---|---|---|
| Baseline: BM25 + char TF-IDF + graph | 0.958 | 0.986 | 0.917 | 0.938 | 0.950 | 0.639 | 3 | 0.0 |
| Baseline without graph bonus (plain RRF) | 0.958 | 0.903 | 0.917 | 0.958 | 0.783 | 0.639 | 3 | 0.1 |
| Baseline without knowledge graph (BM25 + TF-IDF only) | 0.875 | 0.847 | 0.833 | 0.873 | 0.567 | 0.639 | 3 | 0.1 |
| Qdrant (local): sparse BM25 + LSA dense + graph | 0.958 | 0.986 | 0.917 | 0.938 | 0.950 | 0.639 | 4 | 1.3 |
