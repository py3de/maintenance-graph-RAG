# Embedding models, measured in the browser (7 Dec 2026)

Run with Transformers.js 3.5.1 (ONNX, 8-bit quantized, WebAssembly, 4 threads) inside Chrome, using the
JavaScript port of the retrievers from `web/engine.js` (same results as Python for the baseline:
hybrid hard Recall@5 0.950, dense hard Recall@5 0.639). The model replaces the char TF-IDF dense
retriever; BM25, the knowledge graph and fusion stay the same. Each cell: Hit@1 / MRR / Recall@5.

| Dense model | Dim | Dense only, standard | Dense only, hard | Hybrid, standard | Hybrid, hard | Query embed ms |
|---|---|---|---|---|---|---|
| char TF-IDF (baseline, Python) | sparse | 0.958 / 0.979 / 0.889 | 0.833 / 0.878 / 0.639 | 0.958 / 0.972 / 0.986 | 0.917 / 0.938 / 0.950 | <1 |
| paraphrase-multilingual-MiniLM-L12-v2 | 384 | 0.792 / 0.871 / 0.792 | 0.500 / 0.647 / 0.500 | **1.000 / 1.000** / 0.972 | 0.917 / 0.938 / 0.950 | 149 |
| multilingual-e5-small | 384 | 0.875 / 0.927 / 0.764 | **0.917 / 0.958** / **0.683** | 0.958 / 0.979 / **0.986** | 0.917 / 0.938 / 0.950 | 47 |
| multilingual-e5-base | 768 | 0.875 / 0.924 / 0.792 | **0.917 / 0.958** / 0.639 | 0.958 / 0.979 / **0.986** | 0.917 / 0.938 / 0.950 | 252 |

## What this shows

- **On hard questions, e5 ranks better than TF-IDF on its own:** Hit@1 0.833 → 0.917 and MRR 0.878 → 0.958.
  The German and synonym queries are where a multilingual model helps.
- **On the standard set, char TF-IDF is a strong dense baseline:** tickets and questions share vocabulary
  because they come from the same synthetic generator.
- **The hybrid's hard-set score doesn't move (0.950)** with any embedding: the knowledge graph already finds
  what the embeddings find, so the remaining misses need a different signal (e.g. a reranker).
- **e5-small is the best trade-off here:** same quality as e5-base at a fifth of the query time.
- **Caveat:** 103 documents and 36 questions are too few to separate the models reliably; real documents are
  the next step for a meaningful embedding comparison.

## Reranker (bge-reranker-v2-m3, 8-bit) on top of the e5-small hybrid

The cross-encoder re-scores the top 20 fused candidates. "Blend" mixes the min-max normalised reranker
score 50/50 with the fused score (`reranker.blend: 0.5` in `config.yaml`). Each cell: Hit@1 / MRR / Recall@5.

| Configuration | Standard | Hard |
|---|---|---|
| e5-small hybrid (no reranker) | 0.958 / 0.979 / 0.986 | 0.917 / 0.938 / 0.950 |
| + reranker, pure order | **1.000 / 1.000** / 0.958 | **1.000 / 1.000** / 0.889 |
| + reranker, blended 50/50 | **1.000 / 1.000** / 0.972 | **1.000 / 1.000 / 0.983** |

- **The reranker fixes the top rank:** the right ticket comes first for every question in both sets (Hit@1 1.000).
- **On its own it hurts recall** on the hard set (0.950 → 0.889): it reorders by text similarity and pushes some
  tickets that only the knowledge graph linked out of the top 5.
- **Blending keeps both:** perfect Hit@1 and MRR, and the best hard-set Recall@5 of any setup (0.983).
  That is why the blend option exists, and it is the recommended configuration.
- **Latency:** about 54 s per question in the browser (a 568M-parameter model on 4 WebAssembly threads,
  20 pairs per question). On a server with FastEmbed or a GPU this is typically a fraction of a second;
  measure it with `python -m eval.ablation e5-hybrid-rerank-blend`.
