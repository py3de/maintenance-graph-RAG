import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Keep test traces out of data/traces.jsonl and never send them to Langfuse.
os.environ.setdefault("TRACE_FILE", os.path.join(tempfile.mkdtemp(), "traces.jsonl"))
os.environ["TRACING"] = "local"
# Tests never call a real LLM, even when .env holds a key: no network, no quota used.
os.environ["LLM_PROVIDER"] = "none"
os.environ["AGENT_LLM"] = "scripted"
for _k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
    os.environ[_k] = ""



@pytest.fixture(scope="session")
def rag():
    from src.pipeline import MaintenanceRAG

    return MaintenanceRAG(preset="baseline")
