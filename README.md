# Maintenance Graph RAG — hybrid retrieval for manufacturing

![CI](https://github.com/py3de/maintenance-graph-RAG/actions/workflows/ci.yml/badge.svg)

<p align="center">
  <a href="https://maintenance-graph-rag-app.onrender.com"><img alt="Open the app with the agent" src="https://img.shields.io/badge/Live_app-Diagnosis_agent-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"></a>
  <a href="https://huggingface.co/spaces/labelHugg23/maintenance-graph-RAG"><img alt="Open the dashboard on Hugging Face" src="https://img.shields.io/badge/Dashboard-Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"></a>
  <a href="https://maintenance-graph-rag.onrender.com/docs"><img alt="Try the API" src="https://img.shields.io/badge/REST_API-Interactive_docs-009688?style=for-the-badge&logo=fastapi&logoColor=white"></a>
</p>

<p align="center"><sub>No sign-up or key needed. The app and API run on a free server and may take about a minute to wake up.</sub></p>

A working retrieval-augmented generation (RAG) system for **equipment maintenance on a production line**.
A technician describes a fault in English or German; the system finds similar past incidents and manual
entries, then answers with the most likely root cause and fix, **citing its sources**.

It follows the approach described in recent industrial research on Graph RAG for maintenance
(e.g. *SuSi-RAG: A Hybrid Graph RAG for Equipment Maintenance*): plain vector RAG misses vocabulary
gaps, German/English mixes and cause chains, so a **knowledge graph built from a maintenance ontology**
is fused with keyword and vector search.

> Tickets and manuals are synthetic (a fictional fuel-injector assembly line with stations ST10–ST60); the machine data is the real AI4I 2020 dataset (UCI, CC BY 4.0).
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

## Retrieval upgrade: Qdrant, real embeddings, reranker, CI

Everything is configured in `config.yaml`; **presets** switch whole setups, so each step can be measured.

- **Vector database:** Qdrant (in-process, a local folder, or a server) with a named dense vector and a
  sparse BM25 vector per document. Qdrant applies IDF itself (`Modifier.IDF`), so the index stays correct
  when documents are added. Qdrant's own dense + sparse fusion is available as the `qdrant_hybrid` retriever.
- **Embeddings** (via FastEmbed/ONNX, no PyTorch): multilingual-e5-large, jina-embeddings-v3,
  multilingual MiniLM; any SentenceTransformer model; or offline TF-IDF / LSA.
- **Two-stage retrieval:** a cross-encoder (`bge-reranker-v2-m3`) re-scores the top-20 fused candidates,
  optionally blended with the fused score so the knowledge graph's signal is not thrown away.
- **Ablation** (`python -m eval.ablation`): every preset, both question sets, p95 latency and index time.
- **CI** (GitHub Actions): unit tests, a quality gate that fails the build if hybrid Hit@1, Hit@3, MRR or
  Recall@5 drops more than 0.02 below `eval/baseline.json`, and a Qdrant parity check. A second workflow
  (`Model benchmark`, run by hand or weekly) downloads the real models and posts the full ablation table.

### Ablation (offline presets)

| Configuration | Std Hit@1 | Std R@5 | Hard Hit@1 | Hard MRR | Hard R@5 | p95 ms |
|---|---|---|---|---|---|---|
| Baseline: BM25 + char TF-IDF + graph | 0.958 | 0.986 | 0.917 | 0.938 | **0.950** | 3 |
| without graph bonus (plain RRF) | 0.958 | 0.903 | 0.917 | 0.958 | 0.783 | 3 |
| without knowledge graph | 0.875 | 0.847 | 0.833 | 0.873 | 0.567 | 3 |
| Qdrant (local): sparse BM25 + LSA dense + graph | 0.958 | 0.986 | 0.917 | 0.938 | **0.950** | 4 |

- The knowledge graph is the biggest lever on hard questions: Recall@5 0.567 → 0.950.
- The graph bonus trades a little ranking precision (hard MRR 0.958 → 0.938) for much higher recall.
- Moving to Qdrant keeps quality identical (parity), the precondition for swapping in real embeddings.

**Real embedding models** (measured in the browser with Transformers.js, see `eval/ablation_browser.md`):
on hard questions, multilingual-e5 lifts dense-only Hit@1 from 0.833 to 0.917 and MRR from 0.878 to 0.958,
but the hybrid stays at Recall@5 0.950 because the knowledge graph already covers those cases. e5-small
matches e5-base at a fifth of the query time. **Reranker:** bge-reranker-v2-m3 blended 50/50 with the fused score gives Hit@1 and MRR of 1.000 on both
sets and the best hard-set Recall@5 so far (0.983). Used on its own it lowers hard-set recall to 0.889,
because it overrides links only the knowledge graph found; blending keeps both. Browser latency was high
(~54 s per question on 4 CPU threads); the Python numbers come from `python -m eval.ablation` or the
*Model benchmark* workflow.

## Knowledge graph 2.0: model-based extraction, expert review, causal graph

The graph used to depend entirely on a hand-written synonym list. Phase 3 adds the pieces to build and
maintain it semi-automatically, and measures how far that gets.

- **Entity extraction** (`src/extraction.py`): GLiNER zero-shot NER finds components, symptoms, causes and
  stations; spans are linked to ontology entities exactly, through a multilingual embedding model, or by
  character similarity. Unknown surface forms become **candidates**: proposed synonyms or new entities.
- **Expert review** (`src/review.py`, *Graph review* view in the app): approve, re-point or reject each
  candidate; only approved synonyms enter the ontology. Decisions are time-stamped (audit trail).
- **Causal graph** (`src/relations.py`): `Component → HAS_SYMPTOM → Symptom → CAUSED_BY → Cause → FIXED_BY →
  Action`, plus `ORIGINATES_AT` for causes found at another station. Filled by rules or by an LLM (cached).
- **Multi-hop answers** (`rag.diagnose()`, *Diagnose* view): likely causes of a symptom with fixes and supporting
  tickets, causes that originate upstream, and **recurring faults** per station and time window.
- **Neo4j** (`src/graphdb.py`): Cypher export and loader, with ready-made multi-hop queries.

### Experiment: can the model replace the hand-written synonyms?

`python -m eval.kg_experiment` removes all synonyms (265 → 54 names) and lets the model propose them back.
Extraction here ran **in the browser** (GLiNER small, English, int8, plus multilingual-e5-small for linking),
because the multilingual GLiNER did not fit in browser memory.

| Graph built from | Names | Hard hybrid R@5 | Graph-only R@5 | Diagnose recall@3 EN / DE |
|---|---|---|---|---|
| Hand-written ontology | 265 | **0.950** | **0.950** | **1.00 / 1.00** |
| Synonyms removed | 54 | 0.594 | 0.056 | 0.22 / 0.07 |
| + model candidates, accepted automatically | 85 | 0.594 | 0.139 | 0.17 / 0.07 |
| + model candidates, expert-reviewed | 83 | 0.594 | 0.139 | 0.22 / 0.15 |

- **The browser models recover only a little.** GLiNER small finds components well but rarely symptoms or
  causes, and e5-small links only 39% of proposed synonyms to the right entity.
- **Review matters:** accepting everything lowers standard-set recall (0.819 → 0.764); review avoids that,
  re-pointing 17 wrong links and rejecting 70 of 99 candidates.
- **The hand-written ontology still wins on this data.** In practice the model is a way to *grow* an existing
  ontology with expert approval, not a replacement for one.
- Caveats: the "expert" is simulated with the hand-written ontology as answer key; the multi-hop questions
  (`eval/multihop.jsonl`) are generated from the data generator's ground truth.

Next step for better numbers: `pip install gliner` and run `python -m eval.kg_experiment --extractor gliner`
on a computer (multilingual GLiNER plus multilingual-e5-large linking), and `graph.relations: llm` with an
API key or Ollama for relation extraction.

## Agents and machine data

A LangGraph diagnosis agent combines the RAG, the causal graph and **machine data**, and drafts a
maintenance ticket that is saved **only after a person approves it**.

- **Machine data** (`data/sensor_data.py`, `src/agents/sensors.py`): the AI4I 2020 Predictive Maintenance
  dataset (10,000 records: temperatures, speed, torque, tool wear, five failure modes) mapped onto stations
  ST10–ST60 and loaded into DuckDB. `python data/sensor_data.py --download` fetches the real CSV from UCI;
  without it, records are generated from the dataset's documented failure rules (used in CI).
- **Tools** (`src/agents/tools.py`): ticket search, causal-graph diagnosis, failure indicators around a time,
  failure lists, station summaries, and **read-only text-to-SQL** (one SELECT; writes and file access are
  blocked, DuckDB's configuration is locked).
- **Agent** (`src/agents/graph.py`): the model decides which tools to call (max 6 steps), answers in a fixed
  JSON format, drafts a ticket, and **pauses** with LangGraph's `interrupt()` until Approve or Reject.
  Every model turn, tool call and decision goes to an audit log (`data/agent_audit.jsonl`).
- **LLMs** (`src/agents/llm.py`): **Gemini** (default, free tier), Claude, OpenAI, Ollama, or a scripted
  stand-in for tests; automatic retry with backoff on rate limits.
- **App:** *Agent* view with audit trail and Approve / Reject buttons.

### Results (scripted stand-in)

`python -m eval.agent_eval`: 24 machine stops where only the sensor data reveals the cause, plus 16 text questions.

| Agent | Machine stops | Text questions | Tool calls / question |
|---|---|---|---|
| Text and graph only | 0.083 | 0.875 | 2.0 |
| With machine-data tools | **1.000** | 0.875 | 2.6 |

Measured on the real AI4I 2020 data (10,000 records; 339 failures: TWF 46, HDF 115, PWF 95, OSF 98, RNF 19).
The scripted agent follows a fixed procedure, so this is an upper bound. The real test is whether an LLM chooses the right tools by itself. A first run with **Gemini Flash** (free tier,
agent with machine data, 3 machine-stop and 3 text questions):

| Agent | Machine stops | Text questions | Model steps | Tool calls | Median time / question |
|---|---|---|---|---|---|
| Gemini Flash, with machine-data tools | 3/3 | 3/3 | 3.8 | 4.3 | 149 s |

Six questions are too few for a firm accuracy figure. Gemini uses more steps than the scripted procedure
(3.8 vs 2.0) because it checks more evidence before answering. The time is mostly free-tier rate-limit waits,
not model speed. To run it yourself:

```bash
cp .env.example .env        # add GEMINI_API_KEY from Google AI Studio
python -m src.agents.llm --list               # models your key can use; the newest Flash one is picked
python -m eval.agent_eval --llm gemini --agents sensors --limit 3 --no-sql   # ~20 requests: fits one day's free tier
python -m eval.agent_eval --llm gemini --limit 8   # small run to save free-tier quota
python -m eval.agent_eval --llm gemini             # full run, plus 12 text-to-SQL questions (needs a paid key)

The free tier allows about 20 requests per model per day; when it runs out the evaluation stops and saves what it has.
```

## Production: API, Docker, tracing, answer quality

The project runs as a **service**: a REST API that other tools can call, packaged with Docker, with
access control, rate limits, tracing and answer-quality checks.

- **API** (`src/api/main.py`, FastAPI): `/v1/search`, `/v1/ask`, `/v1/diagnose`, `/v1/agent/runs` and
  `/v1/agent/runs/{id}/decision`; interactive docs at `/docs`. `/health` and `/ready` for monitoring.
- **Access:** every `/v1` call needs an `X-API-Key`. Keys have a role: a **technician** can search and run
  the agent, only a **reviewer** can approve or reject a ticket (the approver's name is stored on the ticket).
  Inputs are length-checked, and each key is rate-limited (60 requests and 10 agent runs per minute).
- **Docker:** `docker compose up --build` starts the API, the Streamlit app (now a client of the API),
  Qdrant as a server, and optionally Neo4j (`--profile graph`). The container runs as a non-root user and
  has a health check.
- **Tracing** (`src/tracing.py`): every request, model call and tool call becomes a span with time, tokens
  and errors. With `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` set, the spans go to **Langfuse**; otherwise
  to `data/traces.jsonl`. Each response carries an `X-Trace-Id` header to find its trace.
- **Answer quality** (`eval/answer_quality.py`): faithfulness (share of answer statements supported by the
  retrieved records) and answer relevancy, following the RAGAS definitions with an LLM as judge, plus
  citation checks that need no LLM.
- **CI:** a second workflow builds the image, starts it, smoke-tests keys, roles, search and the agent,
  measures latency against the container, and publishes the image to GitHub's container registry on `main`.

### Results

| Endpoint (in-process, scripted agent) | Median | 95th percentile |
|---|---|---|
| `/v1/search` | 3.7 ms | 4.8 ms |
| `/v1/diagnose` | 2.1 ms | 2.5 ms |
| `/v1/ask` (extractive answer) | 3.9 ms | 4.4 ms |
| `/v1/agent/runs` | 17.5 ms | 19.7 ms |

The service loads in about 0.2 s with the default config. With a real LLM the agent's time is dominated
by the model and, on the free tier, by its rate limits (Phase 4 measured about 2.5 minutes per question).

Answers without an LLM (36 questions): **every citation points to a retrieved record (1.000)** and
**97% cite a ticket of the correct fault** (0.972). Faithfulness and relevancy need an LLM judge:

```bash
python -m eval.answer_quality --llm gemini --limit 8   # 2 requests per question: fits the free tier
```

### Run the stack

```bash
cp .env.example .env                 # set API_KEYS (and GEMINI_API_KEY for a real agent)
docker compose up --build            # API :8000/docs · app :8501 · Qdrant :6333
curl -X POST localhost:8000/v1/search -H "X-API-Key: <technician key>" \
     -H "Content-Type: application/json" -d '{"question": "Leak at ST40 after seal change"}'
python -m eval.api_latency --url http://localhost:8000 --key <technician key>
```

Without Docker: `uvicorn src.api.main:app --port 8000` (API_KEYS must be set).

### Public demo

| What | Where | Cost |
|---|---|---|
| Dashboard (search and knowledge graph run in the browser) | Hugging Face Static Space: [huggingface.co/spaces/labelHugg23/maintenance-graph-RAG](https://huggingface.co/spaces/labelHugg23/maintenance-graph-RAG) | free, always on |
| App with the agent (Streamlit, a client of the API) | Render: [maintenance-graph-rag-app.onrender.com](https://maintenance-graph-rag-app.onrender.com) | free; sleeps after 15 min without visitors |
| Live API with interactive docs | Render: [maintenance-graph-rag.onrender.com/docs](https://maintenance-graph-rag.onrender.com/docs) | free; sleeps after 15 min without visitors |

The API runs with `DEMO_MODE=1`:
- **Visitors need no key.** They act as technicians (30 requests and 5 agent runs per minute each) and get the
  **scripted agent**, so the public page never uses an LLM key. Tickets live in a temporary sandbox.
- **Demo keys unlock the real LLM.** A key marked `llm` in `API_KEYS` (`key:role:name:llm`) gets the **Gemini
  agent**, at most 3 runs per minute. If Gemini's quota runs out, the run is answered by the scripted agent and
  says so (`engine_note`), so a live demo never stops on an error. Each run reports its `engine`.
- **Approving needs a reviewer key.**

Set-up (once): Render → *New → Blueprint* → this repository (`render.yaml` builds both services and redeploys
after the checks on `main` pass). Then, in the Render dashboard → *maintenance-graph-rag → Environment*, set the
secrets `API_KEYS` and `GEMINI_API_KEY`; they are never in the repository.

**Keeping the demo awake:** `.github/workflows/keep-awake.yml` pings both services every 10 minutes while a
window set in GitHub repository variables is open:
- `KEEP_AWAKE_DAILY`: every day in Berlin time, e.g. `09:00-15:00` or `Mon-Fri 09:00-15:00`
- `KEEP_AWAKE_UNTIL`: once, until a UTC date/time, e.g. `2026-12-12T14:00`

Render's free tier has 750 instance hours per workspace and month: a 6-hour daily window for both services uses
about 390, a 12-hour one would use them all and Render would suspend both services until the next month.

## Run it

```bash
pip install -r requirements.txt
python data/generate_data.py          # (re)creates incidents + manuals
python -m eval.evaluate               # benchmark (add --preset NAME for any preset)
pytest -q                             # tests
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
The answer card shows the **causal chain** from the knowledge graph (symptom → causes, with upstream
origins). A **Model results** section shows each phase's headline numbers from `eval/results_summary.json`,
which is extended after every phase. **Live model** switches vector search to multilingual-e5-small running
in the browser (about 120 MB, cached); it works when `dashboard.html` is opened locally with internet access,
not on the published page, which blocks model downloads.

**LLM answers** (optional — without a key you get a grounded extractive answer):

```bash
export ANTHROPIC_API_KEY=...           # or OPENAI_API_KEY=...
export LLM_PROVIDER=ollama LLM_MODEL=llama3.1   # fully local, data never leaves the machine
```

**Real embeddings and reranker** (optional, models download on first use):

```bash
pip install -r requirements-models.txt
python -m eval.evaluate --preset e5-hybrid-rerank
python -m eval.ablation                     # all presets -> eval/ablation.md
```

**Qdrant server** instead of in-process (optional):

```bash
docker run -p 6333:6333 qdrant/qdrant
RAG_VECTOR_STORE__LOCATION=http://localhost:6333 python -m eval.evaluate --preset e5-hybrid
```

Any setting can be overridden the same way: `RAG_<SECTION>__<KEY>=value` (e.g. `RAG_FUSION__GRAPH_BETA=0`).
On Windows PowerShell: `$env:RAG_FUSION__GRAPH_BETA="0"`.

## Project layout

```
data/ontology.json        entity types, EN/DE synonyms, type weights, plant topology
data/generate_data.py     synthetic incident + manual generator
data/incidents.jsonl      72 maintenance tickets
data/manuals/*.md         troubleshooting manuals (chunked per table row)
src/kg.py                 ontology, entity extraction, knowledge graph, graph scoring
src/retrievers.py         BM25, dense, graph, hybrid (RRF + graph bonus), Qdrant, reranked
src/config.py             config.yaml + presets + RAG_* environment overrides
src/embeddings.py         TF-IDF, LSA, FastEmbed and SentenceTransformer embedders
src/vectorstore.py        in-memory store, Qdrant store, BM25 sparse encoder
src/reranker.py           cross-encoder rerankers and score blending
src/extraction.py         GLiNER / precomputed extraction, entity linking, graph candidates
src/review.py             expert review queue for candidates (approve / re-point / reject)
src/relations.py          relation extraction (rules or LLM) and the causal graph (multi-hop, recurring)
src/graphdb.py            Neo4j Cypher export, loader and queries
src/agents/               LLM layer (Gemini default), tools, DuckDB sensor tools, LangGraph agent
data/sensor_data.py       AI4I 2020 download / rule-based generation, mapped onto stations
data/extractions/         GLiNER spans and e5 link table computed in the browser
src/llm.py                prompt, providers (Gemini, Claude, OpenAI, Ollama), extractive fallback
src/api/                  FastAPI service (keys, roles, rate limits) and the HTTP client the app uses
src/tracing.py            spans for requests, model and tool calls → Langfuse or data/traces.jsonl
Dockerfile, docker-compose.yml   container image and the full stack
render.yaml               public demo on Render (free): the API and the Streamlit app
.github/workflows/keep-awake.yml   keeps the demo awake during a set time window
scripts/publish_hf_space.py      publishes the dashboard to a Hugging Face Static Space
src/pipeline.py           MaintenanceRAG: load → index → retrieve → answer
eval/                     labelled queries, evaluate.py (quality gate), ablation.py, baseline.json
tests/                    unit and pipeline tests (pytest)
.github/workflows/        CI and the model benchmark workflow
config.yaml               retrieval settings and presets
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
- **Close the feedback loop:** turn 👎 answers into new synonyms / corrected links in the ontology.
- **Time-aware retrieval:** weight recent incidents higher; detect recurring faults per station.
