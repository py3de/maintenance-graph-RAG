# Maintenance Graph RAG — hybrid retrieval for manufacturing

A working retrieval-augmented generation (RAG) system for **equipment maintenance on a production line**.
A technician describes a fault in English or German; the system finds similar past incidents and manual
entries, then answers with the most likely root cause and fix, **citing its sources**.

It follows the approach described in recent industrial research on Graph RAG for maintenance
(e.g. *SuSi-RAG: A Hybrid Graph RAG for Equipment Maintenance*): plain vector RAG misses vocabulary
gaps, German/English mixes and cause chains, so a **knowledge graph built from a maintenance ontology**
is fused with keyword and vector search.

> All data is synthetic (a fictional fuel-injector assembly line with stations ST10–ST60).
> It contains no real company information.

## Architecture

```
 tickets + manuals ──► entity extraction (ontology, EN/DE synonyms, error codes)
                              │
          ┌───────────────────┼────────────────────┐
          ▼                   ▼                    ▼
     BM25 index        vector index         knowledge graph (networkx)
   (exact terms,     (multilingual-e5 or    docs ↔ station / component /
    error codes)      char-n-gram TF-IDF)   symptom / cause / error code,
          │                   │             component→station, station→upstream
          └─────────┬─────────┘                    │
                    ▼                              ▼
         Reciprocal Rank Fusion  +  graph-confidence bonus (β · graph score)
                    │
                    ▼
     LLM answer with citations (Claude / OpenAI / local Ollama)
     — or a grounded extractive answer when no LLM is configured
                    │
                    ▼
     feedback loop (👍/👎 logged to data/feedback.jsonl for KG review)
```

**Graph scoring** (`src/kg.py`): the query is turned into entities, expanded one hop through the plant
topology (a component implies its station; a station implies its upstream station, which catches
"leaks at ST40 caused by welding at ST30"). Each document is scored by **expert-weighted entity overlap**
(error code 3.0 > component 2.0 > symptom/cause 1.5 > station 1.0), with a **penalty for partial matches**
(right symptom, wrong component).

## Results

`python -m eval.evaluate` — 103 documents, CPU only, TF-IDF dense backend:

| Standard set (24 q) | Hit@1 | Hit@3 | MRR | Recall@5 |
|---|---|---|---|---|
| BM25 | 0.917 | 1.000 | 0.951 | 0.806 |
| Dense | 0.958 | 1.000 | **0.979** | 0.889 |
| Graph | 0.875 | 1.000 | 0.931 | 0.931 |
| **Hybrid** | **0.958** | **1.000** | 0.972 | **0.986** |

| Hard set — German, symptom-only, cause chains (12 q) | Hit@1 | Hit@3 | MRR | Recall@5 |
|---|---|---|---|---|
| BM25 | 0.750 | 0.833 | 0.818 | 0.522 |
| Dense | 0.833 | 0.917 | 0.878 | 0.639 |
| Graph | **0.917** | **0.917** | **0.938** | **0.950** |
| **Hybrid** | **0.917** | **0.917** | **0.938** | **0.950** |

Takeaways: on easy, well-worded questions plain vector search is already strong. The graph pays off on
**hard** questions (German terms, synonyms, upstream causes): recall@5 goes from 0.52 (BM25) / 0.64
(dense) to 0.95. Hybrid matches the graph on hard questions and leads or ties on 3 of 4 metrics on
the standard set, so one pipeline covers both cases.

**Honest caveats:** the dataset is small and synthetic; the fusion weights (graph β = 0.12) were chosen on
these same 36 questions, so treat the numbers as a demonstration, not a benchmark. On real data, tune on a
separate validation set.

## Run it

```bash
pip install -r requirements.txt
python data/generate_data.py          # (re)creates incidents + manuals
python -m eval.evaluate               # benchmark
python ask.py "Schraube verklemmt"    # CLI
streamlit run app.py                  # web UI
```

**Interactive dashboard:** `streamlit run app.py` opens it by default (sidebar: *Dashboard*); the
older Python view with LLM answers and feedback buttons is under *Python engine + LLM*. You can also
open `dashboard.html` directly in any browser, no install needed. Both are built from the same template
(`web/dashboard_template.html` + `web/engine.js`) and the current data; after editing the data or the
template, run `python -m src.dashboard` to refresh `dashboard.html`, and restart Streamlit. It contains a JavaScript
port of the same retrievers (top-5 results match the Python version except for the order of ties),
an animated line diagram of the knowledge graph, live benchmarks and a ticket explorer.

**LLM answers** (optional — without a key you get a grounded extractive answer):

```bash
export ANTHROPIC_API_KEY=...           # or OPENAI_API_KEY=...
export LLM_PROVIDER=ollama LLM_MODEL=llama3.1   # fully local, data never leaves the machine
```

**Better embeddings** (optional): `pip install sentence-transformers` — the dense retriever then uses
`intfloat/multilingual-e5-small` automatically. Set `USE_TFIDF=1` to force the offline fallback.

## Project layout

```
data/ontology.json        entity types, EN/DE synonyms, type weights, plant topology
data/generate_data.py     synthetic incident + manual generator
data/incidents.jsonl      72 maintenance tickets
data/manuals/*.md         troubleshooting manuals (chunked per table row)
src/kg.py                 ontology, entity extraction, knowledge graph, graph scoring
src/retrievers.py         BM25, dense, graph, hybrid (RRF + graph bonus)
src/llm.py                prompt, providers, extractive fallback
src/pipeline.py           MaintenanceRAG: load → index → retrieve → answer
eval/                     labelled queries (standard + hard) and evaluation script
ask.py / app.py           CLI and Streamlit UI
src/dashboard.py          builds the dashboard from web/ + current data
web/                      dashboard template and JavaScript retrieval engine
dashboard.html            standalone build of the dashboard
```

## Using your own data

1. Export tickets to `data/incidents.jsonl` (`id, title, description, fix`; `pattern` only for evaluation).
2. Edit `data/ontology.json`: your stations, components, symptoms, causes and their synonyms. This is
   the highest-leverage step — sit with a maintenance expert for an hour.
3. Write 20–50 real questions with known correct tickets into `eval/queries.jsonl` and re-run the eval.

## Ideas to take it further

- **LLM-assisted ontology building:** extract candidate entities with an LLM, have an expert approve them
  (semi-automatic KG construction instead of hand-written synonyms).
- **Cross-encoder reranking** (e.g. `bge-reranker`) on the top-20 fused results.
- **Vector database** (Qdrant, pgvector) and **Neo4j** for the graph once data grows past a few thousand docs.
- **RAGAS** metrics for answer faithfulness, not just retrieval.
- **Close the feedback loop:** turn 👎 answers into new synonyms / corrected links in the ontology.
- **Time-aware retrieval:** weight recent incidents higher; detect recurring faults per station.
