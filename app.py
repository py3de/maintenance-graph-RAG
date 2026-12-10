"""Streamlit UI:  streamlit run app.py

Views (sidebar):
  * Dashboard           - the interactive dashboard (same as dashboard.html), built from the current data
  * Diagnose            - multi-hop answers from the causal graph, upstream causes, recurring faults
  * Graph review        - approve, re-point or reject model-proposed synonyms and entities
  * Agent               - diagnosis agent with machine data; tickets are saved only after approval
  * Python engine + LLM - runs the Python pipeline, can use real embeddings and an LLM, logs feedback
"""
import json
from datetime import datetime
from pathlib import Path

import streamlit as st

from src.dashboard import build_dashboard
from src.pipeline import MaintenanceRAG

st.set_page_config(page_title="Maintenance Graph RAG", layout="wide")
FEEDBACK = Path(__file__).parent / "data" / "feedback.jsonl"

view = st.sidebar.radio("View", ["Dashboard", "Diagnose", "Graph review", "Agent", "Python engine + LLM"], index=0)

if view == "Dashboard":
    @st.cache_data
    def dashboard_html():
        return build_dashboard()

    # Let the dashboard use the full width of the page.
    st.markdown("<style>.block-container{padding:0.5rem 0.5rem 0;max-width:100%}"
                "header[data-testid=stHeader]{height:0}</style>", unsafe_allow_html=True)
    if hasattr(st, "iframe"):  # Streamlit >= 1.5x
        st.iframe(dashboard_html(), height=4300)
    else:  # older Streamlit
        import streamlit.components.v1 as components

        components.html(dashboard_html(), height=4300, scrolling=True)
    st.stop()


@st.cache_resource
def load():
    return MaintenanceRAG()


rag = load()
ROOT = Path(__file__).parent


def dot_chain(result: dict) -> str:
    """Graphviz picture: symptom -> causes -> fixes, with upstream origins."""
    lines = ['digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f3f3f3", fontname="Helvetica"];']
    syms = result["symptoms"] or result["components"] or ["question"]
    for s_ in syms:
        lines.append(f'"{s_}" [fillcolor="#ffe600"];')
    for c in result["causes"]:
        for s_ in syms:
            lines.append(f'"{s_}" -> "{c["label"]}" [label="{len(c["tickets"])} tickets"];')
        for f in c["fixes"][:1]:
            fix = f["action"][:48] + ("…" if len(f["action"]) > 48 else "")
            lines.append(f'"{c["label"]}" -> "{fix}" [label="fixed by"]; "{fix}" [fillcolor="#ffffff"];')
        for o in c["originates_at"]:
            lines.append(f'"{c["label"]}" -> "{o}" [label="originates at", style=dashed]; "{o}" [shape=ellipse];')
    lines.append("}")
    return "\n".join(lines)


if view == "Diagnose":
    st.title("Diagnose a fault")
    st.caption("Multi-hop answers from the causal graph: symptom → likely causes → fixes, counted over past tickets.")
    q = st.text_input("Fault (English or German)", "leak rate too high at the leak test station")
    if q:
        res = rag.diagnose(q, k=4)
        st.markdown("**Recognised:** " + (", ".join(res["symptoms"] + res["components"]) or "no symptom or part found"))
        if res["causes"]:
            st.graphviz_chart(dot_chain(res))
            for c in res["causes"]:
                with st.expander(f"{c['label']} · score {c['score']} · {len(c['tickets'])} tickets"):
                    for f in c["fixes"]:
                        st.write(f"**Fix:** {f['action']}  ({', '.join(f['tickets'])})")
                    if c["originates_at"]:
                        st.warning("Cause originates upstream at " + ", ".join(c["originates_at"]))
        else:
            st.info("No causal path found. Try naming the symptom, e.g. 'torque too low'.")
        if res["upstream"]:
            st.subheader("Upstream causes")
            st.table(res["upstream"])
    st.subheader("Recurring faults")
    c1, c2 = st.columns(2)
    window = c1.slider("Window (days)", 14, 365, 90)
    minimum = c2.slider("Minimum occurrences", 2, 5, 2)
    st.dataframe(rag.causal.recurring(window, minimum), width="stretch")
    st.caption(f"Causal graph: {rag.causal.stats()}")
    st.stop()

if view == "Graph review":
    from src.extraction import PrecomputedExtractor, SpanLinker, build_candidates, load_link_table
    from src.review import ReviewStore

    st.title("Graph review")
    st.caption("Model-proposed synonyms and entities. Only approved items change the knowledge graph.")
    store = ReviewStore(rag.review.path)
    counts = store.counts()
    m1, m2, m3 = st.columns(3)
    m1.metric("Pending", counts["pending"]); m2.metric("Approved", counts["approved"]); m3.metric("Rejected", counts["rejected"])
    if st.button("Propose candidates from the stored GLiNER extractions"):
        ext = PrecomputedExtractor(ROOT / "data/extractions/gliner_small_browser.jsonl", threshold=0.2)
        linker = SpanLinker(rag.ont, threshold=0.85, table=load_link_table(ROOT / "data/extractions/links_e5_browser.json"))
        cands, _ = build_candidates(rag.docs, ext, linker)
        n = store.merge(cands)
        store.save()
        st.success(f"{n} new candidates added to the queue.")
        st.rerun()
    status = st.radio("Show", ["pending", "approved", "rejected"], horizontal=True)
    items = store.by_status(status)
    if not items:
        st.info("Nothing here.")
    for rec in items[:40]:
        etype = rec["type"]
        keys = sorted(rag.ont.entities.get(etype, {}))
        label = (rec["entity_key"] and rag.ont.entities[etype].get(rec["entity_key"], [rec["entity_key"]])[0]) or "new entity"
        with st.container(border=True):
            a, b = st.columns([3, 2])
            a.markdown(f"**{rec['surface']}** → *{label}*  ·  {etype}  ·  score {rec['score']:.2f}  ·  {len(rec['doc_ids'])} tickets")
            with a.expander("Show tickets"):
                for did in rec["doc_ids"][:5]:
                    a.write(f"{did}: {rag.by_id[did]['text'][:220]}")
            target = b.selectbox("Link to", keys, index=keys.index(rec["entity_key"]) if rec["entity_key"] in keys else 0,
                                 key=f"t{rec['id']}")
            c1, c2 = b.columns(2)
            if c1.button("Approve", key=f"a{rec['id']}"):
                store.decide(rec["id"], "approved", entity_key=target); store.save(); st.rerun()
            if c2.button("Reject", key=f"r{rec['id']}"):
                store.decide(rec["id"], "rejected"); store.save(); st.rerun()
    st.caption("Approved synonyms are applied the next time the pipeline loads: use 'Clear cache' in the ⋮ menu, or restart.")
    st.stop()

if view == "Agent":
    import os

    from src.agents.graph import DiagnosisAgent, TicketStore
    from src.agents.llm import load_dotenv, make_chat
    from src.agents.sensors import SensorDB
    from src.agents.tools import Toolbox

    load_dotenv()
    acfg = rag.settings.get("agent", {})
    has_key = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY"))
    options = ["gemini", "anthropic", "openai", "ollama", "scripted"]
    default = acfg.get("llm", "gemini") if has_key or acfg.get("llm") == "ollama" else "scripted"
    api_url = os.getenv("API_URL")
    if api_url:  # the app is a client of the API service (docker compose)
        api_key = st.sidebar.text_input("Your API key", os.getenv("API_KEY", ""), type="password",
                                        help="A technician key can run the agent; approving needs a reviewer key. "
                                             "In the public demo you can leave it empty; a demo key unlocks the real LLM.")
    else:
        provider = st.sidebar.selectbox("Agent LLM", options, index=options.index(default))
        use_sensors = st.sidebar.checkbox("Machine-data tools", value=acfg.get("sensors", True))

    @st.cache_resource
    def get_agent(provider: str, sensors: bool):
        llm = make_chat(provider, acfg.get("model") if provider == "gemini" else None)
        return DiagnosisAgent(llm, Toolbox(rag, SensorDB() if sensors else None), max_steps=acfg.get("max_steps", 6))

    st.title("Diagnosis agent")
    if api_url:
        from src.api.client import APIError, RemoteAgent

        try:
            agent = RemoteAgent(api_url, api_key.strip())
        except Exception as exc:
            st.error(f"API at {api_url} not reachable: {exc}")
            st.stop()
        if not api_key.strip() and not agent.info.get("demo"):
            st.info("Enter your API key in the sidebar: a technician key runs the agent, a reviewer key can also "
                    "approve tickets. Keys are set in API_KEYS in the .env file.")
            st.stop()
        if agent.info.get("demo"):
            st.info("Public demo: without a key you are a visitor and the agent is the scripted stand-in. "
                    + (f"A demo key from the owner switches it to the real LLM ({agent.info['demo_llm']}) "
                       "and lets you approve tickets." if agent.info.get("demo_llm") else
                       "Approving tickets needs a reviewer key."))
    else:
        if provider != "scripted" and not has_key and provider != "ollama":
            st.warning("No API key found. Put GEMINI_API_KEY=... in a .env file in the project folder, or choose 'scripted'.")
        try:
            agent = get_agent(provider, use_sensors)
        except Exception as exc:
            st.error(f"Could not start the {provider} model: {exc}")
            st.stop()
    APIErr = APIError if api_url else RuntimeError
    st.caption(f"Model: {agent.llm.name} · tools: {', '.join(t['name'] for t in agent.tools.specs)}")
    db_hint = SensorDB().failures("ST40", limit=2)
    example = f"ST40 stopped with a machine failure on {db_hint[1]['ts']}. What is the most likely cause?" if len(db_hint) > 1 else ""
    q = st.text_input("Question", example)
    if st.button("Run agent", type="primary") and q:
        with st.spinner("Agent working…"):
            try:
                st.session_state.agent_state = agent.start(q)
            except APIErr as exc:
                st.error(f"API: {exc}")
    s = st.session_state.get("agent_state")
    if s:
        r = s["result"]
        st.subheader("Diagnosis")
        c1, c2, c3 = st.columns(3)
        c1.metric("Cause", (r.get("cause") or "not determined").replace("_", " "))
        c2.metric("Station", r.get("station") or "–")
        c3.metric("Confidence", f"{r.get('confidence') or 0:.0%}")
        st.write(r.get("answer", ""))
        if r.get("evidence"):
            st.markdown("**Evidence**\n" + "\n".join(f"- {e}" for e in r["evidence"]))
        st.caption(f"{r.get('steps')} model steps · {r.get('tool_calls')} tool calls"
                   + (f" · answered by **{s['engine']}**" if s.get("engine") else ""))
        if s.get("engine_note"):
            st.warning(s["engine_note"])
        with st.expander("Audit trail: every step the agent took", expanded=False):
            for e in s["audit"]:
                if e["type"] == "tool":
                    st.markdown(f"**Tool `{e['tool']}`** {json.dumps(e['args'], ensure_ascii=False)} · {e['ms']} ms" + (f" · error: {e['error']}" if e["error"] else ""))
                    st.code(e["result"][:400], language="json")
                elif e["type"] == "model":
                    st.markdown(f"**Model** ({e['ms']} ms): " + (", ".join(c["name"] for c in e["tool_calls"]) or "final answer"))
                else:
                    st.markdown(f"**{e['type'].replace('_', ' ')}**")
        if s.get("waiting_for_approval"):
            t = s["ticket"]
            st.subheader("Ticket draft: needs your approval")
            title = st.text_input("Title", t["title"])
            action = st.text_area("Recommended action", t["recommended_action"])
            a1, a2 = st.columns(2)
            try:
                if a1.button("Approve and save", type="primary"):
                    st.session_state.agent_state = agent.resume(s["thread_id"], {"decision": "approve", "edits": {"title": title, "recommended_action": action}})
                    st.rerun()
                if a2.button("Reject"):
                    st.session_state.agent_state = agent.resume(s["thread_id"], "reject")
                    st.rerun()
            except APIErr as exc:
                st.error(f"API: {exc}")
        elif s.get("decision"):
            (st.success if s["decision"] == "approve" else st.info)(
                f"Ticket {s['ticket']['id']} " + (("saved by the API." if api_url else "saved to data/tickets_out.jsonl.") if s["decision"] == "approve" else "discarded."))
    try:
        saved = agent.tickets() if api_url else TicketStore().all()
    except APIErr as exc:
        saved = []
        st.error(f"API: {exc}. Check the key in the sidebar.")
    if saved:
        st.subheader("Approved tickets")
        st.dataframe([{k: t[k] for k in ("id", "station", "cause", "title", "approved_at")} for t in saved], width="stretch")
    st.stop()

st.title("Python engine + LLM")
st.caption(f"{len(rag.docs)} documents indexed · knowledge graph: {rag.kg.g.number_of_nodes()} nodes, "
           f"{rag.kg.g.number_of_edges()} edges · dense backend: {rag.dense.backend}")

with st.sidebar:
    method = st.radio("Retriever", ["hybrid", "graph", "dense", "bm25"], index=0)
    k = st.slider("Documents to retrieve", 3, 12, 6)
    st.markdown("**Try:**")
    examples = ["parts leaking after they pass the welding station", "Schraube verklemmt",
                "E6103 bus error on robot cell", "camera image unscharf, mount seems loose"]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.q = ex

q = st.text_input("Describe the fault (English or German, error code if known)", key="q")

if q:
    res = rag.ask(q, k=k, method=method)
    st.markdown("**Recognised entities:** " + (" · ".join(f"`{e}`" for e in res["entities"]) or "none"))
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Answer")
        st.markdown(res["answer"])
        st.caption(f"Generated by: {res['provider']}")
        fb1, fb2 = st.columns(2)
        for col, label, val in ((fb1, "👍 Helpful", 1), (fb2, "👎 Wrong", 0)):
            if col.button(label):
                with open(FEEDBACK, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"ts": datetime.now().isoformat(), "query": q, "method": method,
                                        "helpful": val, "sources": [d["id"] for d in res["sources"]]}) + "\n")
                st.success("Feedback saved - flagged answers are reviewed to fix the knowledge graph.")
    with c2:
        st.subheader("Sources")
        for d in res["sources"]:
            cited = "✅ " if d["id"] in res["cited"] else ""
            with st.expander(f"{cited}{d['id']} · {d['score']:.3f} · {d['title'][:50]}"):
                st.write(d["text"])
                if d.get("matched_entities"):
                    st.caption("Graph matches: " + ", ".join(d["matched_entities"]))
                if d.get("meta"):
                    st.caption(" · ".join(f"{k}: {v}" for k, v in d["meta"].items()))

    with st.expander("Knowledge-graph neighbourhood of the top result"):
        top = res["sources"][0]["id"] if res["sources"] else None
        if top:
            sub = rag.kg.g.subgraph([top] + list(rag.kg.g.neighbors(top)))
            st.write({n: [m for m in sub.neighbors(n)] for n in sub.nodes if n == top})
            st.caption(f"Entities linked to {top}; documents sharing these entities are graph neighbours.")
            shared = {}
            for ent in rag.kg.g.neighbors(top):
                for other in rag.kg.g.neighbors(ent):
                    if other != top and rag.kg.g.nodes[other].get("kind") == "document":
                        shared[other] = shared.get(other, 0) + 1
            st.write("Most related documents:", sorted(shared.items(), key=lambda x: -x[1])[:5])
