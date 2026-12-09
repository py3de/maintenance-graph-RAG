"""Tool-calling chat models for the agents.

One interface, five backends:
  gemini    - Google Gemini via google-genai (default; free tier with rate limits). Key: GEMINI_API_KEY
  anthropic - Claude. Key: ANTHROPIC_API_KEY
  openai    - OpenAI. Key: OPENAI_API_KEY
  ollama    - a local model through Ollama's /api/chat (needs a tool-capable model)
  scripted  - a deterministic stand-in that follows a fixed diagnostic procedure; used for tests,
              CI and as a no-LLM baseline

Messages use one neutral format:
  {"role": "user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "args"}]}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str}
Keys are read from the environment (or a .env file); they are never written anywhere.
"""
from __future__ import annotations

import base64
import json
import os
import re
import random
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Turn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    raw: list | None = None  # provider data to send back unchanged (Gemini thought signatures)


def load_dotenv(path: Path | None = None) -> None:
    """Read KEY=VALUE lines from .env into the environment (existing variables win)."""
    p = path or Path(__file__).resolve().parents[2] / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class QuotaExhausted(RuntimeError):
    """A daily quota is used up; retrying before it resets only wastes time."""


def with_retry(fn, tries: int = 6, base: float = 2.0):
    """Exponential backoff for rate limits (HTTP 429) and transient server errors."""
    for i in range(tries):
        try:
            return fn()
        except Exception as exc:  # provider SDKs raise different types
            code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            text = str(exc).lower()
            if code == 429 and ("perday" in text or "per day" in text):
                raise QuotaExhausted(str(exc)[:400]) from exc
            transient = code in (429, 500, 502, 503, 504) or "resource_exhausted" in text or "rate limit" in text
            if not transient or i == tries - 1:
                raise
            wait = base * (2 ** i) + random.random()
            print(f"  rate limited ({code}), retry {i + 1}/{tries - 1} in {wait:.0f}s", flush=True)
            time.sleep(wait)


class ChatModel:
    name = "base"

    def chat(self, system: str, messages: list[dict], tools: list[dict]) -> Turn:
        raise NotImplementedError


# ----------------------------------------------------------------------------- Gemini
_SKIP = ("lite", "live", "tts", "image", "audio", "transcribe", "embedding", "thinking", "robotics", "omni")


def gemini_models(client) -> list[str]:
    """Model ids this API key may call with generateContent."""
    out = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if actions and "generateContent" not in actions:
            continue
        out.append(m.name.removeprefix("models/"))
    return out


def _version(name: str) -> tuple:
    nums = re.findall(r"\d+(?:\.\d+)?", name)
    return tuple(float(n) for n in nums[:1]) or (0.0,)


def pick_gemini_flash(client) -> str:
    """Newest Flash text model available to the key; stable before preview."""
    flash = [n for n in gemini_models(client) if "flash" in n and not any(k in n for k in _SKIP)]
    if not flash:
        raise RuntimeError("No Gemini Flash model is available for this key; set GEMINI_MODEL in .env "
                           "(list: python -m src.agents.llm --list)")
    return max(flash, key=lambda n: ("preview" not in n and "exp" not in n, _version(n), -len(n)))


class GeminiChat(ChatModel):
    def __init__(self, model: str | None = None, temperature: float = 0.0, client=None):
        from google import genai
        from google.genai import types

        self.types = types
        self.temperature = temperature
        self.client = client or genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        self.model = model or os.getenv("GEMINI_MODEL") or pick_gemini_flash(self.client)
        self.name = f"gemini:{self.model}"

    def to_contents(self, messages: list[dict]):
        t = self.types
        out = []
        for m in messages:
            if m["role"] == "user":
                out.append(t.Content(role="user", parts=[t.Part(text=m["content"])]))
            elif m["role"] == "assistant" and m.get("raw"):
                out.append(t.Content(role="model", parts=[self._part(r) for r in m["raw"]]))
            elif m["role"] == "assistant":
                parts = [t.Part(text=m["content"])] if m.get("content") else []
                parts += [t.Part(function_call=t.FunctionCall(name=c["name"], args=c["args"])) for c in m.get("tool_calls", [])]
                out.append(t.Content(role="model", parts=parts))
            elif m["role"] == "tool":
                part = t.Part.from_function_response(name=m["name"], response={"result": m["content"]})
                if out and out[-1].role == "user" and out[-1].parts and out[-1].parts[0].function_response:
                    out[-1].parts.append(part)  # several tool results answer one model turn together
                else:
                    out.append(t.Content(role="user", parts=[part]))
        return out

    def _part(self, r: dict):
        """Rebuild a model part exactly as Gemini sent it, thought signature included."""
        t = self.types
        sig = base64.b64decode(r["sig"]) if r.get("sig") else None
        if "fc" in r:
            return t.Part(function_call=t.FunctionCall(name=r["fc"]["name"], args=r["fc"]["args"], id=r["fc"].get("id")),
                          thought_signature=sig)
        return t.Part(text=r.get("text", ""), thought=r.get("thought"), thought_signature=sig)

    def to_tools(self, tools: list[dict]):
        t = self.types
        return [t.Tool(function_declarations=[t.FunctionDeclaration(name=x["name"], description=x["description"],
                                                                     parameters_json_schema=x["parameters"]) for x in tools])]

    def chat(self, system, messages, tools):
        t = self.types
        cfg = t.GenerateContentConfig(system_instruction=system, temperature=self.temperature,
                                      tools=self.to_tools(tools) if tools else None,
                                      automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True))
        resp = with_retry(lambda: self.client.models.generate_content(model=self.model, contents=self.to_contents(messages), config=cfg))
        calls, texts, raw = [], [], []
        for cand in (resp.candidates or [])[:1]:
            for i, p in enumerate((cand.content.parts if cand.content else None) or []):
                sig = getattr(p, "thought_signature", None)
                r = {"sig": base64.b64encode(sig).decode()} if isinstance(sig, bytes) and sig else {}
                if p.function_call:
                    args = dict(p.function_call.args or {})
                    calls.append(ToolCall(p.function_call.id or f"call_{len(messages)}_{i}", p.function_call.name, args))
                    raw.append({**r, "fc": {"name": p.function_call.name, "args": args, "id": p.function_call.id}})
                elif p.text is not None or r:
                    if p.text and not getattr(p, "thought", None):
                        texts.append(p.text)
                    raw.append({**r, "text": p.text or "", "thought": getattr(p, "thought", None)})
        u = resp.usage_metadata
        usage = {"input_tokens": getattr(u, "prompt_token_count", None), "output_tokens": getattr(u, "candidates_token_count", None)} if u else {}
        return Turn("".join(texts), calls, usage, raw or None)


# ----------------------------------------------------------------------------- Anthropic
class AnthropicChat(ChatModel):
    def __init__(self, model: str | None = None):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or os.getenv("LLM_MODEL", "claude-sonnet-5-5")
        self.name = f"anthropic:{self.model}"

    def chat(self, system, messages, tools):
        msgs = []
        for m in messages:
            if m["role"] == "user":
                msgs.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]} for c in m.get("tool_calls", [])]
                msgs.append({"role": "assistant", "content": blocks})
            else:
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], list):
                    msgs[-1]["content"].append(block)
                else:
                    msgs.append({"role": "user", "content": [block]})
        r = with_retry(lambda: self.client.messages.create(
            model=self.model, max_tokens=1500, system=system, messages=msgs,
            tools=[{"name": x["name"], "description": x["description"], "input_schema": x["parameters"]} for x in tools]))
        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in r.content if b.type == "tool_use"]
        return Turn(text, calls, {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens})


# ----------------------------------------------------------------------------- OpenAI-compatible (OpenAI, Ollama)
def _oa_messages(system, messages):
    out = [{"role": "system", "content": system}]
    for m in messages:
        if m["role"] == "assistant":
            out.append({"role": "assistant", "content": m.get("content") or "",
                        "tool_calls": [{"id": c["id"], "type": "function",
                                        "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                                       for c in m.get("tool_calls", [])] or None})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": "user", "content": m["content"]})
    return out


def _oa_tools(tools):
    return [{"type": "function", "function": {"name": x["name"], "description": x["description"], "parameters": x["parameters"]}}
            for x in tools]


class OpenAIChat(ChatModel):
    def __init__(self, model: str | None = None):
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.name = f"openai:{self.model}"

    def chat(self, system, messages, tools):
        r = with_retry(lambda: self.client.chat.completions.create(model=self.model, messages=_oa_messages(system, messages),
                                                                    tools=_oa_tools(tools) or None, temperature=0))
        msg = r.choices[0].message
        calls = [ToolCall(c.id, c.function.name, json.loads(c.function.arguments or "{}")) for c in (msg.tool_calls or [])]
        return Turn(msg.content or "", calls, {"input_tokens": r.usage.prompt_tokens, "output_tokens": r.usage.completion_tokens})


class OllamaChat(ChatModel):
    def __init__(self, model: str | None = None, url: str | None = None):
        self.model = model or os.getenv("LLM_MODEL", "llama3.1")
        self.url = (url or os.getenv("OLLAMA_URL", "http://localhost:11434")) + "/api/chat"
        self.name = f"ollama:{self.model}"

    def chat(self, system, messages, tools):
        msgs = _oa_messages(system, messages)
        for m in msgs:  # Ollama expects arguments as objects
            for c in m.get("tool_calls") or []:
                c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        body = json.dumps({"model": self.model, "stream": False, "messages": msgs, "tools": _oa_tools(tools),
                           "options": {"temperature": 0}}).encode()

        def call():
            req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read())

        r = with_retry(call)["message"]
        calls = [ToolCall(f"call_{i}", c["function"]["name"], c["function"].get("arguments") or {})
                 for i, c in enumerate(r.get("tool_calls") or [])]
        return Turn(r.get("content") or "", calls)


# ----------------------------------------------------------------------------- factory
def make_chat(provider: str | None = None, model: str | None = None) -> ChatModel:
    load_dotenv()
    provider = (provider or os.getenv("AGENT_LLM") or "").lower()
    if not provider:
        provider = ("gemini" if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
                    else "anthropic" if os.getenv("ANTHROPIC_API_KEY")
                    else "openai" if os.getenv("OPENAI_API_KEY") else "scripted")
    if provider == "gemini":
        return GeminiChat(model)
    if provider == "anthropic":
        return AnthropicChat(model)
    if provider == "openai":
        return OpenAIChat(model)
    if provider == "ollama":
        return OllamaChat(model)
    if provider == "scripted":
        from .scripted import ScriptedChat

        return ScriptedChat()
    raise ValueError(f"Unknown LLM provider: {provider}")


if __name__ == "__main__":  # python -m src.agents.llm --list
    import sys
    from google import genai

    load_dotenv()
    c = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    if "--list" in sys.argv:
        print("\n".join(sorted(gemini_models(c))))
    print("picked:", pick_gemini_flash(c))
