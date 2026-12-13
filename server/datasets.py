"""Scope datasets for ArkForge.

Offline-first: every scope has a bundled seed pack under data/scopes/. When the
caller asks for online mode, we try the Hugging Face datasets-server rows API
with urllib only. Any network failure falls back silently to the bundled pack.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCOPE_DIR = ROOT / "data" / "scopes"

SCOPES = {
    "reasoning": {
        "id": "reasoning",
        "label": "Reasoning & Logic",
        "icon": "🧠",
        "blurb": "Step-by-step deduction, arithmetic, and chain-of-thought.",
        "file": "reasoning.txt",
        "hf": ("openai/gsm8k", "main", "train"),
    },
    "coding": {
        "id": "coding",
        "label": "Coding & Algorithms",
        "icon": "💻",
        "blurb": "Python, C, JavaScript, clean functions, and debugging.",
        "file": "coding.txt",
        "hf": ("codeparrot/codeparrot-clean", "default", "train"),
    },
    "uiux": {
        "id": "uiux",
        "label": "UI/UX & Web Design",
        "icon": "🎨",
        "blurb": "Semantic HTML, modern CSS, layouts, and accessibility.",
        "file": "uiux.txt",
        "hf": ("HuggingFaceH4/design2code", "default", "train"),
    },
    "web3d": {
        "id": "web3d",
        "label": "3D Web & Shaders",
        "icon": "🧊",
        "blurb": "Three.js, WebGL, spatial math, and CSS 3D transforms.",
        "file": "web3d.txt",
        "hf": ("HuggingFaceM4/WebSight", "default", "train"),
    },
    "agentic": {
        "id": "agentic",
        "label": "Agentic Tool-Use",
        "icon": "🤖",
        "blurb": "Planning, JSON tool calls, and multi-step task decomposition.",
        "file": "agentic.txt",
        "hf": ("Salesforce/xlam-function-calling-60k", "default", "train"),
    },
    "general": {
        "id": "general",
        "label": "General Knowledge & Language",
        "icon": "📚",
        "blurb": "Clear writing, explanations, and reading comprehension.",
        "file": "general.txt",
        "hf": ("wikitext", "wikitext-2-raw-v1", "train"),
    },
}

TEXT_FIELDS = ("text", "content", "question", "answer", "prompt", "response",
               "query", "output", "completion", "code", "instruction")


def scope_list() -> list[dict]:
    out = []
    for spec in SCOPES.values():
        item = dict(spec)
        path = SCOPE_DIR / spec["file"]
        item["available"] = path.is_file()
        item["bytes"] = path.stat().st_size if path.is_file() else 0
        out.append(item)
    return out


def normalize_scopes(scopes) -> list[str]:
    if isinstance(scopes, str):
        scopes = [s.strip() for s in re.split(r"[, ]+", scopes) if s.strip()]
    out = []
    for s in scopes or []:
        s = str(s).strip().lower()
        if s in SCOPES and s not in out:
            out.append(s)
    return out


def read_scope(scope_id: str) -> str:
    spec = SCOPES.get(scope_id)
    if not spec:
        return ""
    p = SCOPE_DIR / spec["file"]
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _rows_to_text(rows: list[dict], limit: int) -> str:
    chunks = []
    used = 0
    for row in rows:
        pieces = []
        for k, v in row.items():
            if k in TEXT_FIELDS and isinstance(v, str) and v.strip():
                pieces.append(v.strip())
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        pieces.append(json.dumps(item, ensure_ascii=True))
                    elif isinstance(item, str) and item.strip():
                        pieces.append(item.strip())
        if not pieces:
            continue
        chunk = "\n".join(pieces)
        if len(chunk) > 5000:
            chunk = chunk[:5000]
        if used + len(chunk) > limit:
            break
        chunks.append(chunk)
        used += len(chunk)
    return "\n\n".join(chunks)


def fetch_online(scope_id: str, cache_dir: Path | None = None,
                 limit: int = 12000, timeout: float = 7.0) -> str:
    """Fetch a few clean rows from the HF datasets-server API.

    No pip packages, no Hugging Face token. Returns "" on any failure.
    """
    spec = SCOPES.get(scope_id)
    if not spec or not spec.get("hf"):
        return ""
    dataset, config, split = spec["hf"]
    url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode({
        "dataset": dataset, "config": config, "split": split,
        "offset": 0, "length": 4,
    })
    req = urllib.request.Request(url, headers={"User-Agent": "ArkForge/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        rows = [r.get("row", {}) for r in data.get("rows", []) if isinstance(r, dict)]
        text = _rows_to_text(rows, limit)
    except Exception:
        return ""
    if not text.strip():
        return ""
    text = f"\n\n### FRESH EXAMPLES: {spec['label']} ({time.strftime('%Y-%m-%d')})\n\n{text}\n"
    if cache_dir:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            p = cache_dir / f"{scope_id}_web.txt"
            old = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
            combined = (old + text)[-240_000:]
            p.write_text(combined, encoding="utf-8")
        except Exception:
            pass
    return text


def build_corpus(scopes, custom_text: str = "", online: bool = False,
                 cache_dir: Path | None = None) -> tuple[str, dict]:
    scopes = normalize_scopes(scopes)
    parts: list[str] = []
    sources: dict[str, dict] = {}
    for sid in scopes:
        spec = SCOPES[sid]
        local = read_scope(sid)
        web = fetch_online(sid, cache_dir) if online else ""
        text = (local + web).strip()
        sources[sid] = {
            "label": spec["label"],
            "chars": len(text),
            "online_chars": len(web),
            "source": "bundled+online" if web else "bundled",
        }
        if text:
            parts.append(f"\n\n### SCOPE: {spec['label']}\n\n{text}\n")
    if custom_text and custom_text.strip():
        custom_text = custom_text.strip()
        parts.append(f"\n\n### SCOPE: Custom Text\n\n{custom_text}\n")
        sources["custom"] = {"label": "Custom Text", "chars": len(custom_text),
                             "online_chars": 0, "source": "upload"}
    text = "".join(parts).strip()
    return text, {
        "scopes": scopes,
        "chars": len(text),
        "sources": sources,
        "online": bool(online),
    }
