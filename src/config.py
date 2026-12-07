"""Load config.yaml, apply a preset and environment overrides.

Environment overrides use RAG_<SECTION>__<KEY>, e.g.
  RAG_EMBEDDER__BACKEND=fastembed  RAG_EMBEDDER__MODEL=intfloat/multilingual-e5-large
  RAG_VECTOR_STORE__LOCATION=http://localhost:6333
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config.yaml"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse(value: str):
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def load_settings(preset: str | None = None, path: Path = CONFIG, env: bool = True) -> dict:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    presets = raw.pop("presets", {}) or {}
    settings = raw
    if preset:
        if preset not in presets:
            raise KeyError(f"Unknown preset '{preset}'. Available: {', '.join(presets)}")
        p = {k: v for k, v in presets[preset].items() if k not in ("ablation", "label")}
        settings = _merge(settings, p)
        settings["preset"] = preset
        settings["label"] = presets[preset].get("label", preset)
    else:
        settings["preset"] = "default"
        settings["label"] = "Default (config.yaml)"
    if env:
        for key, value in os.environ.items():
            if key.startswith("RAG_") and "__" in key:
                section, field = key[4:].lower().split("__", 1)
                if isinstance(settings.get(section), dict):
                    settings[section][field] = _parse(value)
    return settings


def list_presets(path: Path = CONFIG, ablation_only: bool = False) -> dict[str, str]:
    presets = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("presets", {}) or {}
    return {k: v.get("label", k) for k, v in presets.items() if not ablation_only or v.get("ablation")}
