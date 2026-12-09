"""Answer generation. Pluggable: Anthropic, OpenAI, Ollama (local) or no LLM.

Pick with env var LLM_PROVIDER = gemini | anthropic | openai | ollama | none
(default: gemini if GEMINI_API_KEY is set, else anthropic, else openai, else none).
Model via LLM_MODEL. Without an LLM an extractive, fully grounded answer is built.
"""
from __future__ import annotations

import json
import os
import urllib.request
from collections import defaultdict

SYSTEM_PROMPT = """You are a maintenance assistant on a manufacturing line.
Answer ONLY from the maintenance records provided. For every claim, cite the record id in square
brackets, e.g. [INC-0012]. Structure the answer as:
1. Most likely root cause
2. Recommended action (step by step)
3. Other possible causes to check
If the records do not cover the problem, say so plainly and suggest which data to collect.
Answer in the language of the question."""


def _provider() -> str:
    p = os.getenv("LLM_PROVIDER")
    if p:
        return p.lower()
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "none"


def build_context(docs: list[dict]) -> str:
    blocks = []
    for d in docs:
        blocks.append(f"[{d['id']}] ({d['type']}) {d['title']}\n{d['text']}")
    return "\n\n".join(blocks)


def generate(question: str, docs: list[dict]) -> tuple[str, str]:
    """Return (answer, provider_used)."""
    from . import tracing

    with tracing.span("answer.generate", kind="generation", input=question, docs=[d["id"] for d in docs]) as sp:
        answer, provider = _generate(question, docs)
        sp.update(output=answer, model=provider)
    return answer, provider


def _generate(question: str, docs: list[dict]) -> tuple[str, str]:
    provider = _provider()
    context = build_context(docs)
    user = f"Maintenance records:\n\n{context}\n\nQuestion: {question}"
    try:
        if provider == "gemini":
            from .agents.llm import GeminiChat

            turn = GeminiChat(os.getenv("LLM_MODEL") or None).chat(SYSTEM_PROMPT, [{"role": "user", "content": user}], [])
            return turn.text, provider
        if provider == "anthropic":
            import anthropic

            client = anthropic.Anthropic()
            msg = client.messages.create(
                model=os.getenv("LLM_MODEL", "claude-sonnet-5-5"),
                max_tokens=800,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user}],
            )
            return msg.content[0].text, provider
        if provider == "openai":
            from openai import OpenAI

            client = OpenAI()
            r = client.chat.completions.create(
                model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
            )
            return r.choices[0].message.content, provider
        if provider == "ollama":
            body = json.dumps({
                "model": os.getenv("LLM_MODEL", "llama3.1"),
                "stream": False,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
            }).encode()
            req = urllib.request.Request(os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/chat",
                                         data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read())["message"]["content"], provider
    except Exception as exc:  # fall back rather than fail the whole request
        if type(exc).__name__ == "QuotaExhausted":
            raise  # a used-up daily quota must be visible, not hidden behind a fallback answer
        return extractive_answer(docs) + f"\n\n_(LLM call failed: {exc}; showing extractive answer)_", "none"
    return extractive_answer(docs), "none"


def extractive_answer(docs: list[dict]) -> str:
    """Group retrieved tickets by their fix and rank fixes by fused retrieval score."""
    incidents = [d for d in docs if d["type"] == "incident"]
    if not incidents:
        return "No matching maintenance history found. Collect error code, station and symptom, then retry."
    groups: dict[str, dict] = defaultdict(lambda: {"score": 0.0, "ids": [], "causes": set()})
    for d in incidents:
        g = groups[d["fix"]]
        g["score"] += d.get("score", 0.0)
        g["ids"].append(d["id"])
        g["causes"].update(d.get("causes", []))
    ranked = sorted(groups.items(), key=lambda x: -x[1]["score"])
    fix, best = ranked[0]
    cause = ", ".join(sorted(best["causes"])) or "see records"
    lines = [
        f"**Most likely root cause:** {cause} " + " ".join(f"[{i}]" for i in best["ids"]),
        f"**Recommended action:** {fix}",
    ]
    others = [x for x in ranked[1:4] if x[1]["score"] >= 0.4 * best["score"]]
    if others:
        lines.append("**Other causes to check:**")
        for fx, g in [x for x in ranked[1:4] if x[1]["score"] >= 0.4 * best["score"]][:2]:
            c = ", ".join(sorted(g["causes"])) or "unknown"
            lines.append(f"- {c}: {fx} " + " ".join(f"[{i}]" for i in g["ids"]))
    manuals = [d for d in docs if d["type"] == "manual"][:1]
    for m in manuals:
        lines.append(f"**Manual reference:** {m['title']} [{m['id']}]")
    return "\n".join(lines)
