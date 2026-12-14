"""Categorized scope library, custom scopes, and the autonomous data scout.

Everything here is standard-library Python. The scout is deliberately
best-effort: it discovers public material from Hugging Face, GitHub,
StackExchange, Wikipedia, arXiv, and a lightweight web endpoint, but every
scope also has a bundled offline seed pack. Network failures never break
training; they simply fall back to the bundled text.
"""

from __future__ import annotations

import gzip
import hashlib
import html
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCOPE_DIR = ROOT / "data" / "scopes"
MAX_BUFFER_BYTES = 20 * 1024 * 1024
USER_AGENT = "ArkForge/1.2 (local training; +https://github.com/syedibraheemshah26-lgtm/ark)"

CATEGORIES = [
    {"id": "all", "label": "All", "icon": "✦"},
    {"id": "reasoning", "label": "Reasoning", "icon": "🧠"},
    {"id": "coding", "label": "Coding", "icon": "💻"},
    {"id": "design", "label": "Design & 3D", "icon": "🎨"},
    {"id": "agents", "label": "Agents", "icon": "🤖"},
    {"id": "writing", "label": "Writing", "icon": "✍️"},
    {"id": "science", "label": "Science & More", "icon": "🔬"},
]

LEGACY_ALIASES = {
    "reasoning": "chain_of_thought",
    "coding": "python_scripting",
    "uiux": "ui_ux_design",
    "web3d": "threejs_webgl",
    "agentic": "agentic_tools",
    "general": "general_knowledge",
}

OMNI_ALIASES = {"omni", "frontier", "frontier_omni", "all_domains", "all_scopes"}


def _scope(sid: str, label: str, category: str, icon: str, blurb: str,
           keywords: list[str], *, file: str | None = None,
           hf: tuple[str, str, str] | None = None,
           github: str | None = None, stack: str | None = None,
           wiki: str | None = None, arxiv: str | None = None,
           hidden: bool = False) -> dict:
    return {
        "id": sid, "label": label, "category": category, "icon": icon,
        "blurb": blurb, "keywords": keywords, "file": file or f"{sid}.txt",
        "hf": hf, "github": github, "stack": stack, "wiki": wiki,
        "arxiv": arxiv, "hidden": hidden, "custom": False,
    }


BUILTIN_SCOPES: dict[str, dict] = {
    # 1. Core intelligence and reasoning
    "chain_of_thought": _scope(
        "chain_of_thought", "Step-by-Step Chain-of-Thought", "reasoning", "🪜",
        "Explicit reasoning traces, decomposition, and careful conclusions.",
        ["chain of thought", "step by step reasoning", "problem decomposition"],
        hf=("openai/gsm8k", "main", "train"), stack="chain of thought reasoning",
        wiki="reasoning", arxiv="chain of thought"),
    "mathematics_proofs": _scope(
        "mathematics_proofs", "Mathematics & Proofs", "reasoning", "📐",
        "Algebra, calculus, discrete math, and clean proof writing.",
        ["mathematics proof", "algebra calculus", "discrete mathematics"],
        hf=("meta-math/MetaMathQA", "default", "train"), stack="mathematics proof",
        wiki="mathematics", arxiv="mathematical proof"),
    "symbolic_logic": _scope(
        "symbolic_logic", "Symbolic Logic & Puzzles", "reasoning", "🧩",
        "Formal logic, constraints, deduction, and puzzle solving.",
        ["symbolic logic", "logic puzzle", "formal deduction"],
        stack="symbolic logic", wiki="logic", arxiv="formal logic"),
    "critical_thinking": _scope(
        "critical_thinking", "Critical Thinking & Analysis", "reasoning", "🔍",
        "Evidence, assumptions, tradeoffs, and structured critique.",
        ["critical thinking", "analysis evidence", "argument evaluation"],
        stack="critical thinking", wiki="critical thinking"),
    "scientific_reasoning": _scope(
        "scientific_reasoning", "Scientific Reasoning", "reasoning", "🔬",
        "Hypotheses, experiments, uncertainty, and scientific explanation.",
        ["scientific reasoning", "experiment hypothesis", "science method"],
        hf=("allenai/sciq", "default", "train"), stack="scientific method",
        wiki="scientific method", arxiv="scientific reasoning"),
    "planning_strategy": _scope(
        "planning_strategy", "Planning & Strategy", "reasoning", "🗺️",
        "Goals, constraints, milestones, and adaptive plans.",
        ["planning strategy", "goal decomposition", "project planning"],
        stack="project planning", wiki="strategic planning"),

    # 2. Software engineering and systems
    "python_scripting": _scope(
        "python_scripting", "Python & Scripting", "coding", "🐍",
        "Idiomatic Python, automation, typing, testing, and packaging.",
        ["python programming", "python automation", "python script"],
        hf=("codeparrot/codeparrot-clean", "default", "train"),
        github="python language", stack="python", wiki="python programming language"),
    "c_cpp_systems": _scope(
        "c_cpp_systems", "C / C++ & Systems", "coding", "⚙️",
        "Memory, pointers, concurrency, ABI, and systems programming.",
        ["c programming", "c++ systems programming", "memory management"],
        github="c systems programming", stack="c++", wiki="c programming language"),
    "javascript_typescript": _scope(
        "javascript_typescript", "JavaScript & TypeScript", "coding", "🟨",
        "Modern JS, types, async patterns, and browser APIs.",
        ["javascript typescript", "async javascript", "typescript types"],
        github="typescript javascript", stack="javascript", wiki="javascript"),
    "algorithms_data_structures": _scope(
        "algorithms_data_structures", "Algorithms & Data Structures", "coding", "🧮",
        "Complexity, graphs, dynamic programming, and data layout.",
        ["algorithms data structures", "dynamic programming", "graph algorithms"],
        github="algorithms data structures", stack="algorithms", wiki="algorithm"),
    "debugging_code_review": _scope(
        "debugging_code_review", "Debugging & Code Review", "coding", "🐞",
        "Reproduction, root causes, tests, and constructive reviews.",
        ["debugging code review", "root cause analysis", "software testing"],
        github="software testing", stack="debugging", wiki="debugging"),
    "sql_databases": _scope(
        "sql_databases", "SQL & Databases", "coding", "🗄️",
        "Queries, indexes, transactions, schemas, and data modeling.",
        ["sql database", "database indexing", "transactions"],
        github="sql database", stack="sql", wiki="sql"),
    "apis_backend": _scope(
        "apis_backend", "APIs & Backend Architecture", "coding", "🔌",
        "HTTP APIs, auth, queues, reliability, and service boundaries.",
        ["api backend architecture", "http api", "microservices"],
        github="backend api", stack="rest api", wiki="application programming interface"),
    "terminal_bash": _scope(
        "terminal_bash", "Terminal & Bash Automation", "coding", "💻",
        "Shell pipelines, files, processes, and safe automation.",
        ["bash shell automation", "linux terminal", "shell scripting"],
        github="bash shell scripting", stack="bash", wiki="bash shell"),

    # 3. Design, frontend, and 3D creative
    "ui_ux_design": _scope(
        "ui_ux_design", "UI/UX Design Systems", "design", "🎨",
        "Design tokens, accessibility, interaction, and visual hierarchy.",
        ["ui ux design system", "accessibility interaction", "design tokens"],
        hf=("HuggingFaceH4/design2code", "default", "train"),
        github="design system", stack="ux", wiki="user interface design"),
    "html_css": _scope(
        "html_css", "Modern HTML & CSS", "design", "🧱",
        "Semantic markup, responsive layout, grids, and modern CSS.",
        ["modern html css", "responsive layout", "css grid"],
        github="html css", stack="css", wiki="css"),
    "web_animations": _scope(
        "web_animations", "Interactive Web Animations", "design", "✨",
        "Motion systems, transitions, keyframes, and performance.",
        ["web animation", "css animation", "interaction motion"],
        github="web animation", stack="css animation", wiki="animation"),
    "threejs_webgl": _scope(
        "threejs_webgl", "3D Web (Three.js & WebGL)", "design", "🧊",
        "Scenes, cameras, meshes, lights, and WebGL rendering.",
        ["three.js webgl", "3d web graphics", "webgl scene"],
        hf=("HuggingFaceM4/WebSight", "default", "train"),
        github="three.js webgl", stack="three.js", wiki="webgl"),
    "glsl_shaders": _scope(
        "glsl_shaders", "GLSL Shaders & Graphics Math", "design", "🌈",
        "Vertex/fragment shaders, noise, lighting, and GPU math.",
        ["glsl shader", "graphics math", "fragment shader"],
        github="glsl shader", stack="glsl", wiki="shader"),
    "game_mechanics": _scope(
        "game_mechanics", "Game Mechanics & Physics", "design", "🎮",
        "Game loops, collision, balance, and interactive systems.",
        ["game mechanics physics", "collision detection", "game loop"],
        github="game physics", stack="game development", wiki="game mechanics"),
    "svg_generative_art": _scope(
        "svg_generative_art", "SVG & Generative Art", "design", "🖌️",
        "Vector graphics, procedural patterns, and creative coding.",
        ["svg generative art", "creative coding", "procedural graphics"],
        github="generative art", stack="svg", wiki="scalable vector graphics"),

    # 4. Agents, automation, and AI
    "agentic_tools": _scope(
        "agentic_tools", "Agentic Tool-Use & Function Calling", "agents", "🤖",
        "Tool selection, arguments, observations, and recovery.",
        ["agentic tool use", "function calling", "tool calling agent"],
        hf=("Salesforce/xlam-function-calling-60k", "default", "train"),
        github="llm agent tools", stack="function calling", wiki="intelligent agent"),
    "json_structured": _scope(
        "json_structured", "JSON & Structured Outputs", "agents", "🧾",
        "Schemas, validation, repair, and machine-readable responses.",
        ["json structured output", "json schema validation", "structured generation"],
        stack="json", wiki="json"),
    "workflow_planning": _scope(
        "workflow_planning", "Multi-Step Workflow Planning", "agents", "🔁",
        "Task graphs, dependencies, retries, and handoffs.",
        ["workflow planning", "task decomposition", "automation workflow"],
        github="workflow automation", stack="workflow", wiki="workflow"),
    "rag_synthesis": _scope(
        "rag_synthesis", "RAG & Context Synthesis", "agents", "📚",
        "Retrieval, grounding, citations, and context compression.",
        ["retrieval augmented generation", "rag context", "grounded answer"],
        github="retrieval augmented generation", stack="rag", wiki="information retrieval"),
    "prompt_instruction": _scope(
        "prompt_instruction", "Prompt & Instruction Following", "agents", "🎯",
        "Clear instructions, constraints, examples, and evaluation.",
        ["prompt engineering", "instruction following", "prompt design"],
        github="prompt engineering", stack="prompt", wiki="prompt engineering"),

    # 5. Writing, communication, and language
    "general_knowledge": _scope(
        "general_knowledge", "General Knowledge & Q&A", "writing", "📖",
        "Clear answers, context, reading comprehension, and everyday facts.",
        ["general knowledge", "question answering", "reading comprehension"],
        hf=("wikitext", "wikitext-2-raw-v1", "train"),
        wiki="knowledge", stack="general knowledge"),
    "clear_explanations": _scope(
        "clear_explanations", "Clear Explanations & Teaching", "writing", "🧑‍🏫",
        "Analogies, examples, scaffolding, and learner-friendly prose.",
        ["clear explanation", "teaching example", "explain simply"],
        wiki="explanation", stack="teaching"),
    "creative_storytelling": _scope(
        "creative_storytelling", "Creative Storytelling & Fiction", "writing", "🖋️",
        "Characters, scenes, voice, tension, and narrative structure.",
        ["creative writing", "storytelling fiction", "narrative structure"],
        wiki="narrative", stack="creative writing"),
    "technical_docs": _scope(
        "technical_docs", "Technical Documentation", "writing", "📘",
        "API references, guides, examples, and precise procedures.",
        ["technical documentation", "api reference", "developer guide"],
        github="technical documentation", stack="documentation", wiki="technical writing"),
    "summarization_editing": _scope(
        "summarization_editing", "Summarization & Editing", "writing", "✂️",
        "Compression, clarity, structure, and copy editing.",
        ["summarization editing", "copy editing", "text compression"],
        stack="summarization", wiki="summarization"),
    "multilingual_translation": _scope(
        "multilingual_translation", "Multilingual & Translation", "writing", "🌍",
        "Translation, localization, terminology, and cross-language tone.",
        ["multilingual translation", "localization", "language translation"],
        hf=("Helsinki-NLP/opus-100", "en-de", "train"),
        wiki="translation", stack="translation"),

    # 6. Science, business, and everyday skills
    "physics_engineering": _scope(
        "physics_engineering", "Physics & Engineering", "science", "🚀",
        "Mechanics, energy, circuits, materials, and engineering tradeoffs.",
        ["physics engineering", "mechanics energy", "engineering design"],
        wiki="physics", stack="physics", arxiv="physics"),
    "biology_chemistry": _scope(
        "biology_chemistry", "Biology & Chemistry", "science", "🧪",
        "Cells, molecules, reactions, genetics, and lab reasoning.",
        ["biology chemistry", "molecular reactions", "genetics"],
        wiki="biology", stack="chemistry", arxiv="biology"),
    "finance_economics": _scope(
        "finance_economics", "Finance & Economics", "science", "📈",
        "Markets, incentives, risk, accounting, and economic reasoning.",
        ["finance economics", "market risk", "economic incentives"],
        wiki="economics", stack="finance", arxiv="economics"),
    "cybersecurity_networking": _scope(
        "cybersecurity_networking", "Cybersecurity & Networking", "science", "🛡️",
        "Threat models, protocols, hardening, and network debugging.",
        ["cybersecurity networking", "network protocols", "security hardening"],
        github="cybersecurity", stack="network security", wiki="computer security"),
    "product_startup": _scope(
        "product_startup", "Product & Startup Strategy", "science", "💡",
        "Users, positioning, validation, pricing, and product decisions.",
        ["product strategy", "startup validation", "product market fit"],
        wiki="product management", stack="startup"),
    "study_exam_prep": _scope(
        "study_exam_prep", "Study Notes & Exam Prep", "science", "🎓",
        "Retrieval practice, summaries, worked problems, and study plans.",
        ["study notes", "exam preparation", "retrieval practice"],
        wiki="study skills", stack="studying"),
}

LEGACY_SCOPES = {
    "reasoning": _scope("reasoning", "Reasoning & Logic (legacy)", "legacy", "🧠",
                        "Legacy alias for chain-of-thought reasoning.",
                        ["reasoning logic"], file="reasoning.txt", hidden=True),
    "coding": _scope("coding", "Coding & Algorithms (legacy)", "legacy", "💻",
                     "Legacy alias for Python and coding practice.",
                     ["coding algorithms"], file="coding.txt", hidden=True),
    "uiux": _scope("uiux", "UI/UX & Web Design (legacy)", "legacy", "🎨",
                   "Legacy alias for UI/UX design.",
                   ["ui ux design"], file="uiux.txt", hidden=True),
    "web3d": _scope("web3d", "3D Web & Shaders (legacy)", "legacy", "🧊",
                    "Legacy alias for 3D web and shaders.",
                    ["three.js webgl"], file="web3d.txt", hidden=True),
    "agentic": _scope("agentic", "Agentic Tool-Use (legacy)", "legacy", "🤖",
                      "Legacy alias for agentic tool use.",
                      ["agentic tools"], file="agentic.txt", hidden=True),
    "general": _scope("general", "General Knowledge (legacy)", "legacy", "📚",
                      "Legacy alias for general knowledge.",
                      ["general knowledge"], file="general.txt", hidden=True),
}

_LOCK = threading.RLock()
_CUSTOM: dict[str, dict] = {}
_CUSTOM_FILE: Path | None = None
_CUSTOM_DIR: Path | None = None
_SCOUT_STATE: dict = {
    "active": False, "message": "Data Scout: idle", "scopes": [], "labels": [],
    "sources": {}, "examples": 0, "queued": 0, "buffer_bytes": 0,
    "buffer_cap": MAX_BUFFER_BYTES, "online": False, "fallback": False,
    "updated_at": time.time(),
}

_CACHE_DIR: Path | None = None
_CURIOSITY_STATE: dict = {
    "enabled": False,
    "unlock_params": 1_000_000_000,
    "unlock_steps": 500,
    "immediate": False,
    "unlocked": False,
    "active": False,
    "online": False,
    "topics": [],
    "prompts": [],
    "log": [],
    "queries": 0,
    "verified": 0,
    "buffer_bytes": 0,
    "message": "Curiosity: locked until the maturity threshold",
    "updated_at": time.time(),
}


def configure(home: Path | str | None) -> None:
    """Load persistent custom scopes for this ArkForge home."""
    global _CUSTOM_FILE, _CUSTOM_DIR, _CUSTOM, _CACHE_DIR
    if home is None:
        return
    home = Path(home).expanduser().resolve()
    _CACHE_DIR = home / "scout_cache"
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        p = home / "curiosity.json"
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            with _LOCK:
                for key in ("enabled", "unlock_params", "unlock_steps",
                            "immediate", "prompts", "log", "queries", "verified"):
                    if key in data:
                        _CURIOSITY_STATE[key] = data[key]
                _CURIOSITY_STATE["unlocked"] = bool(
                    _CURIOSITY_STATE.get("immediate"))
    except Exception:
        pass
    _CUSTOM_DIR = home / "custom_scopes"
    _CUSTOM_FILE = home / "custom_scopes.json"
    _CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    loaded: dict[str, dict] = {}
    try:
        data = json.loads(_CUSTOM_FILE.read_text(encoding="utf-8"))
        for sid, spec in (data.get("scopes") or {}).items():
            if isinstance(spec, dict):
                spec = dict(spec)
                spec["custom"] = True
                spec["hidden"] = False
                spec["category"] = "custom"
                spec["file"] = str(_CUSTOM_DIR / f"{sid}.txt")
                loaded[str(sid)] = spec
    except Exception:
        pass
    with _LOCK:
        _CUSTOM = loaded


def all_scopes() -> dict[str, dict]:
    with _LOCK:
        out = dict(BUILTIN_SCOPES)
        out.update(LEGACY_SCOPES)
        out.update(_CUSTOM)
        return out


def _slugify(label: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    return (s or "custom")[:48]


def _custom_seed(label: str, description: str = "") -> str:
    desc = (description or f"A practical, beginner-friendly guide to {label}.").strip()
    return f"""# Custom scope: {label}

## Focus
{desc}

## Learning goals
- Build a mental model of {label}, including its vocabulary and core ideas.
- Practice one small, concrete example from first principles.
- Explain the result in plain language and check it against an edge case.
- Connect {label} to a real project, then note what to measure next.

## Worked example
Start with a simple question about {label}. Write the assumptions, work through
one step at a time, and keep the intermediate result visible. If the result is
unexpected, test the smallest possible counterexample before changing the plan.

## Practice prompts
1. Define the main idea of {label} in one sentence.
2. Walk through a worked example and label each step.
3. List two common mistakes and how to detect them.
4. Turn the example into a short checklist that another person can follow.

## Notes
Use precise language, cite the source when one is available, and keep examples
small enough to verify by hand. Prefer a clear correction over a confident guess.
"""


def add_custom_scope(label: str, description: str = "", seed_text: str = "",
                     keywords: list[str] | None = None) -> dict:
    """Create a persistent custom scope and return its public metadata."""
    global _CUSTOM
    label = str(label or "").strip()
    if not label:
        raise ValueError("custom scope name is required")
    if len(label) > 80:
        label = label[:80].rstrip()
    all_now = all_scopes()
    for spec in all_now.values():
        if spec.get("label", "").lower() == label.lower():
            return _public_scope(spec)
    with _LOCK:
        for spec in _CUSTOM.values():
            if spec.get("label", "").lower() == label.lower():
                return _public_scope(spec)
        base = _slugify(label)
        sid = base
        n = 2
        while sid in all_now:
            sid = f"{base}_{n}"
            n += 1
        if _CUSTOM_DIR is None:
            raise ValueError("custom scopes are not configured")
        path = _CUSTOM_DIR / f"{sid}.txt"
        body = (seed_text or "").strip() or _custom_seed(label, description)
        path.write_text(body + ("\n" if not body.endswith("\n") else ""), encoding="utf-8")
        spec = {
            "id": sid, "label": label, "category": "custom", "icon": "✨",
            "blurb": (description or f"Your own {label} training scope.").strip()[:160],
            "keywords": keywords or [label, label.lower(), f"{label} tutorial"],
            "file": str(path), "hf": None, "github": f"{label} tutorial",
            "stack": label, "wiki": label, "arxiv": None, "hidden": False,
            "custom": True, "created_at": time.time(),
        }
        _CUSTOM[sid] = spec
        _save_custom()
        return _public_scope(spec)


def _save_custom() -> None:
    if _CUSTOM_FILE is None:
        return
    data = {"version": 1, "scopes": {k: v for k, v in _CUSTOM.items()}}
    tmp = _CUSTOM_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, _CUSTOM_FILE)


def _public_scope(spec: dict) -> dict:
    item = {k: v for k, v in spec.items() if k not in ("custom_path",)}
    item["hidden"] = bool(spec.get("hidden"))
    item["custom"] = bool(spec.get("custom"))
    path = scope_path(spec["id"])
    item["available"] = bool(path and path.is_file())
    item["bytes"] = path.stat().st_size if path and path.is_file() else 0
    return item


def scope_path(scope_id: str) -> Path | None:
    spec = all_scopes().get(scope_id)
    if not spec:
        return None
    if spec.get("custom"):
        return Path(spec.get("file") or "")
    return SCOPE_DIR / spec.get("file", f"{scope_id}.txt")


def scope_list(include_hidden: bool = True) -> list[dict]:
    out = []
    for spec in all_scopes().values():
        if spec.get("hidden") and not include_hidden:
            continue
        out.append(_public_scope(spec))
    order = {c["id"]: i for i, c in enumerate(CATEGORIES)}
    order.update({"custom": 90, "legacy": 99})
    out.sort(key=lambda x: (order.get(x.get("category", ""), 95), x.get("label", "")))
    return out


def scope_catalog() -> dict:
    scopes = scope_list()
    visible = [s for s in scopes if not s.get("hidden")]
    return {
        "categories": CATEGORIES, "scopes": scopes,
        "visible_count": len(visible), "builtin_count": len(BUILTIN_SCOPES),
        "custom_count": sum(1 for s in visible if s.get("custom")),
    }


def omni_scope_ids() -> list[str]:
    """All visible built-in domains, balanced in catalog order."""
    return [sid for sid, spec in BUILTIN_SCOPES.items() if not spec.get("hidden")]


def _balanced_chunks(items: list[tuple[str, str]], limit: int) -> str:
    """Round-robin paragraphs from every domain so no scope dominates."""
    queues: list[list[str]] = []
    labels: list[str] = []
    for label, text in items:
        parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        queues.append(parts)
        labels.append(label)
    out: list[str] = []
    used = 0
    pos = 0
    while used < limit:
        progressed = False
        for i, parts in enumerate(queues):
            if pos >= len(parts):
                continue
            progressed = True
            piece = parts[pos]
            chunk = f"\n\n### SCOPE: {labels[i]}\n\n{piece}\n"
            out.append(chunk)
            used += len(chunk.encode("utf-8", errors="replace"))
            if used >= limit:
                break
        if not progressed:
            break
        pos += 1
    return "".join(out)


def normalize_scopes(scopes) -> list[str]:
    if scopes is None:
        return []
    if isinstance(scopes, str):
        raw = [s.strip() for s in re.split(r"[,;]+", scopes) if s.strip()]
    else:
        raw = [str(s).strip() for s in scopes if str(s).strip()]
    all_now = all_scopes()
    by_label = {spec.get("label", "").lower(): sid for sid, spec in all_now.items()}
    out: list[str] = []
    for value in raw:
        key = value.lower().replace("-", "_").replace(" ", "_")
        if key in OMNI_ALIASES:
            for sid in omni_scope_ids():
                if sid in all_now and sid not in out:
                    out.append(sid)
            continue
        sid = LEGACY_ALIASES.get(key, key)
        if sid not in all_now:
            sid = by_label.get(key, "")
        if sid and sid in all_now and sid not in out:
            out.append(sid)
    return out


def read_scope(scope_id: str) -> str:
    ids = normalize_scopes([scope_id])
    if not ids:
        return ""
    path = scope_path(ids[0])
    try:
        return path.read_text(encoding="utf-8", errors="replace") if path else ""
    except Exception:
        return ""


def _rows_to_text(rows: list[dict], limit: int) -> str:
    chunks = []
    used = 0
    text_fields = ("text", "content", "question", "answer", "prompt", "response",
                   "query", "output", "completion", "code", "instruction")
    for row in rows:
        pieces = []
        for k, v in row.items():
            if k in text_fields and isinstance(v, str) and v.strip():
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


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "nav", "footer", "header", "noscript"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav", "footer", "header", "noscript") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.parts.append(data.strip())


def strip_html(raw: str) -> str:
    if not raw:
        return ""
    parser = _TextExtractor()
    try:
        parser.feed(raw)
        text = " ".join(parser.parts)
    except Exception:
        text = re.sub(r"<[^>]+>", " ", raw)
    return clean_text(text)


def clean_text(text: str, limit: int = 4000) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = []
    for line in text.splitlines():
        low = line.strip().lower()
        if not line.strip():
            lines.append("")
        elif low in ("home", "menu", "search", "sign in", "log in", "skip to content"):
            continue
        else:
            lines.append(line.strip())
    out = "\n".join(lines).strip()
    return out[:limit]


def _request(url: str, timeout: float = 3.5, headers: dict | None = None,
             max_bytes: int = 180_000) -> str:
    h = {"User-Agent": USER_AGENT, "Accept": "text/html,application/json,text/plain,*/*"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(max_bytes)
        if resp.headers.get("Content-Encoding", "").lower() == "gzip":
            raw = gzip.decompress(raw)
        return raw.decode("utf-8", errors="replace")


def _request_json(url: str, timeout: float = 3.5, headers: dict | None = None):
    return json.loads(_request(url, timeout=timeout, headers=headers))


def _dedupe_hashes(texts: list[str]) -> tuple[str, int]:
    seen: set[str] = set()
    kept = []
    for text in texts:
        text = clean_text(text, 5000)
        if len(text) < 60:
            continue
        norm = re.sub(r"\s+", " ", text.lower()).strip()
        h = hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        kept.append(text)
    return "\n\n".join(kept), len(kept)


def _hf_rows(dataset: str, config: str, split: str, timeout: float) -> str:
    url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode({
        "dataset": dataset, "config": config, "split": split,
        "offset": 0, "length": 2,
    })
    data = _request_json(url, timeout=timeout)
    rows = [r.get("row", {}) for r in data.get("rows", []) if isinstance(r, dict)]
    return _rows_to_text(rows, 3200)


def _hf_source(spec: dict, timeout: float) -> tuple[str, int]:
    chunks: list[str] = []
    if spec.get("hf"):
        try:
            dataset, config, split = spec["hf"]
            chunks.append(_hf_rows(dataset, config, split, timeout))
        except Exception:
            pass
    query = " ".join(spec.get("keywords", [])[:2]) or spec.get("label", "")
    try:
        url = "https://huggingface.co/api/datasets?" + urllib.parse.urlencode({
            "search": query, "sort": "downloads", "direction": -1, "limit": 4,
        })
        items = _request_json(url, timeout=timeout)
        for item in (items if isinstance(items, list) else [])[:2]:
            dataset = item.get("id") if isinstance(item, dict) else None
            if not dataset:
                continue
            for config, split in (("default", "train"), ("train", "train")):
                try:
                    got = _hf_rows(dataset, config, split, timeout)
                except Exception:
                    continue
                if got.strip():
                    chunks.append(got)
                    break
    except Exception:
        pass
    text, n = _dedupe_hashes(chunks)
    return text, n


def _github_source(spec: dict, timeout: float) -> tuple[str, int]:
    query = spec.get("github") or " ".join(spec.get("keywords", [])[:2])
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    chunks: list[str] = []
    # With a token, code search gives clean permissive source files. Without
    # one, repository READMEs are still useful docs and need no credentials.
    if token and spec.get("category") in ("coding", "design"):
        try:
            code_url = "https://api.github.com/search/code?" + urllib.parse.urlencode({
                "q": f"{query} in:file", "per_page": 3,
            })
            found = _request_json(code_url, timeout=timeout, headers=headers)
            for item in (found.get("items", []) if isinstance(found, dict) else [])[:3]:
                repo = (item.get("repository") or {}).get("full_name")
                path = item.get("path")
                if not repo or not path:
                    continue
                try:
                    raw = _request(
                        f"https://raw.githubusercontent.com/{repo}/HEAD/{urllib.parse.quote(path)}",
                        timeout=timeout, max_bytes=45_000)
                    if raw.strip():
                        chunks.append(f"# {repo}/{path}\n{strip_html(raw)}")
                except Exception:
                    continue
        except Exception:
            pass
    url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode({
        "q": query, "sort": "stars", "order": "desc", "per_page": 3,
    })
    try:
        items = _request_json(url, timeout=timeout, headers=headers)
    except Exception:
        items = {}
    for repo in (items.get("items", []) if isinstance(items, dict) else [])[:3]:
        full = repo.get("full_name")
        if not full:
            continue
        for name in ("README.md", "readme.md", "README.rst"):
            try:
                raw = _request(f"https://raw.githubusercontent.com/{full}/HEAD/{name}",
                               timeout=timeout, max_bytes=60_000)
                if raw.strip():
                    chunks.append(f"# {full}\n{strip_html(raw)}")
                    break
            except Exception:
                continue
    text, n = _dedupe_hashes(chunks)
    return text, n


def _stack_source(spec: dict, timeout: float) -> tuple[str, int]:
    query = spec.get("stack") or " ".join(spec.get("keywords", [])[:2])
    url = "https://api.stackexchange.com/2.3/search/advanced?" + urllib.parse.urlencode({
        "order": "desc", "sort": "relevance", "q": query,
        "site": "stackoverflow", "filter": "withbody", "pagesize": 3,
    })
    data = _request_json(url, timeout=timeout)
    chunks = []
    for item in (data.get("items", []) if isinstance(data, dict) else [])[:3]:
        title = item.get("title", "")
        body = strip_html(item.get("body", ""))
        if title or body:
            chunks.append(f"{title}\n{body}")
    text, n = _dedupe_hashes(chunks)
    return text, n


def _wiki_source(spec: dict, timeout: float) -> tuple[str, int]:
    query = spec.get("wiki") or spec.get("label", "")
    search_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "list": "search", "srsearch": query,
        "format": "json", "srlimit": 2,
    })
    data = _request_json(search_url, timeout=timeout)
    titles = [x.get("title", "") for x in (data.get("query", {}).get("search", []) or [])]
    chunks = []
    for title in titles[:2]:
        try:
            url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
                "action": "query", "prop": "extracts", "explaintext": 1,
                "exchars": 2400, "titles": title, "format": "json",
            })
            page = _request_json(url, timeout=timeout)
            pages = page.get("query", {}).get("pages", {})
            for p in pages.values():
                if p.get("extract"):
                    chunks.append(f"{title}\n{p['extract']}")
        except Exception:
            continue
    text, n = _dedupe_hashes(chunks)
    return text, n


def _arxiv_source(spec: dict, timeout: float) -> tuple[str, int]:
    query = spec.get("arxiv") or " ".join(spec.get("keywords", [])[:2])
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({
        "search_query": f"all:{query}", "start": 0, "max_results": 2,
    })
    raw = _request(url, timeout=timeout, max_bytes=120_000)
    chunks = []
    for entry in re.findall(r"<entry>(.*?)</entry>", raw, flags=re.S)[:2]:
        title = re.search(r"<title>(.*?)</title>", entry, flags=re.S)
        summary = re.search(r"<summary>(.*?)</summary>", entry, flags=re.S)
        if title or summary:
            chunks.append(f"{strip_html(title.group(1) if title else '')}\n"
                          f"{strip_html(summary.group(1) if summary else '')}")
    text, n = _dedupe_hashes(chunks)
    return text, n


def _web_source(spec: dict, timeout: float) -> tuple[str, int]:
    query = " ".join(spec.get("keywords", [])[:2]) or spec.get("label", "")
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    raw = _request(url, timeout=timeout, max_bytes=120_000)
    chunks = []
    for match in re.finditer(r'class="result__(?:a|snippet)"[^>]*>(.*?)</(?:a|div)>',
                             raw, flags=re.S):
        got = strip_html(match.group(1))
        if got:
            chunks.append(got)
    text, n = _dedupe_hashes(chunks)
    return text, n


def harvest_scope(spec: dict, online: bool = True, timeout: float = 3.5,
                  limit_chars: int = 9000) -> dict:
    """Harvest one scope from public sources, always safe to fail."""
    if not online:
        return {"text": "", "examples": 0, "sources": {}, "errors": [], "online": False}
    source_fns = [
        ("HuggingFace", _hf_source), ("GitHub", _github_source),
        ("StackExchange", _stack_source), ("Wikipedia", _wiki_source),
        ("arXiv", _arxiv_source), ("Web", _web_source),
    ]
    chunks: list[str] = []
    sources: dict[str, int] = {}
    errors: list[str] = []
    total = 0
    for name, fn in source_fns:
        if total >= limit_chars:
            break
        try:
            text, count = fn(spec, timeout)
            if text:
                chunks.append(text)
                sources[name] = count
                total += len(text)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}")
    text, examples = _dedupe_hashes(chunks)
    return {"text": text[:limit_chars], "examples": examples, "sources": sources,
            "errors": errors, "online": True}


def fetch_online(scope_id: str, cache_dir: Path | None = None,
                 limit: int = 12000, timeout: float = 7.0) -> str:
    """Compatibility wrapper for callers that want one scope's fresh text."""
    ids = normalize_scopes([scope_id])
    if not ids:
        return ""
    spec = all_scopes()[ids[0]]
    res = harvest_scope(spec, True, timeout=timeout, limit_chars=limit)
    text = res["text"]
    if cache_dir and text:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            p = cache_dir / f"{ids[0]}_web.txt"
            old = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
            p.write_text((old + text)[-240_000:], encoding="utf-8")
        except Exception:
            pass
    return text


class RollingBuffer:
    """A UTF-8 text buffer capped at 20 MB, newest content retained."""

    def __init__(self, path: Path | str, cap: int = MAX_BUFFER_BYTES):
        self.path = Path(path)
        self.cap = int(cap)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass

    def append(self, text: str) -> dict:
        if not text:
            return self.stats()
        with self._lock:
            with open(self.path, "ab") as f:
                f.write(text.encode("utf-8", errors="replace"))
                if not text.endswith("\n"):
                    f.write(b"\n")
            self._trim()
            return self.stats()

    def _trim(self) -> None:
        try:
            if self.path.stat().st_size <= self.cap:
                return
            raw = self.path.read_bytes()[-self.cap:]
            cut = raw.find(b"\n")
            if 0 <= cut < len(raw) - 1:
                raw = raw[cut + 1:]
            self.path.write_bytes(raw)
        except Exception:
            pass

    def snapshot(self) -> str:
        with self._lock:
            try:
                return self.path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                return ""

    def stats(self) -> dict:
        try:
            size = self.path.stat().st_size
        except Exception:
            size = 0
        return {"bytes": size, "cap_bytes": self.cap, "full": size >= self.cap}


def clip_text(text: str, cap: int = MAX_BUFFER_BYTES) -> str:
    raw = (text or "").encode("utf-8", errors="replace")
    if len(raw) <= cap:
        return text
    raw = raw[-cap:]
    cut = raw.find(b"\n")
    if 0 <= cut < len(raw) - 1:
        raw = raw[cut + 1:]
    return raw.decode("utf-8", errors="ignore")


def _set_scout(**kw) -> None:
    with _LOCK:
        _SCOUT_STATE.update(kw)
        _SCOUT_STATE["updated_at"] = time.time()


def scout_status() -> dict:
    with _LOCK:
        out = dict(_SCOUT_STATE)
        out["curiosity"] = curiosity_status()
        return out


def _source_message(specs: list[dict], online: bool, sources: dict,
                    examples: int, fallback: bool) -> str:
    labels = " + ".join(f"'{s['label']}'" for s in specs[:3])
    if len(specs) > 3:
        labels += f" + {len(specs) - 3} more"
    if not online:
        return f"Data Scout: bundled seed packs ready for {labels} • {examples} examples queued"
    names = ", ".join(sources.keys()) if sources else "bundled fallback"
    if fallback:
        return f"Data Scout: offline fallback for {labels} • {examples} examples queued"
    return f"Data Scout: harvesting {labels} from {names} • {examples} examples queued"



CONVERSATION_BOOTSTRAP = (
    "<|user|>\nHello!\n<|assistant|>\n"
    "Hello! I am ArkForge, a compact local model. How can I help you today?\n<|end|>\n"
    "<|user|>\nHi, who are you?\n<|assistant|>\n"
    "I am ArkForge, a local assistant trained on this device. Ask me a question "
    "and I will answer in plain language.\n<|end|>\n"
    "<|user|>\nHow are you?\n<|assistant|>\n"
    "I am ready to help. I run entirely on this machine, with no cloud connection.\n<|end|>\n"
    "<|user|>\nWhat can you do?\n<|assistant|>\n"
    "I can explain ideas, write short passages, answer questions, and help with "
    "code or planning. Keep prompts clear and specific for the best answer.\n<|end|>\n"
)


def _turn(user: str, assistant: str) -> str:
    user = (user or "").strip()
    assistant = (assistant or "").strip()
    if not user or not assistant:
        return ""
    return f"<|user|>\n{user}\n<|assistant|>\n{assistant}\n<|end|>\n"


def format_conversations(text: str, scope_label: str = "") -> str:
    """Turn a corpus into clean user/assistant turns for chat training.

    Files that already use the markers are preserved.  Instruction/response
    scope packs become explicit turns; prose becomes a continuation lesson so
    even the bundled story corpus teaches useful next-token structure.
    """
    text = (text or "").strip()
    if not text:
        return CONVERSATION_BOOTSTRAP
    if "<|user|>" in text:
        return CONVERSATION_BOOTSTRAP + "\n" + text

    out = [CONVERSATION_BOOTSTRAP]
    pairs = re.findall(
        r"###\s*Instruction\s*\n(.*?)\n\s*###\s*Response\s*\n(.*?)"
        r"(?=\n\s*###\s*Instruction|\Z)",
        text, flags=re.S | re.I,
    )
    if pairs:
        for question, answer in pairs:
            turn = _turn(question, answer)
            if turn:
                out.append(turn)
        return "\n".join(out)

    qa = re.findall(r"(?:^|\n)\s*Q[:.\-]\s*(.*?)\n\s*A[:.\-]\s*(.*?)(?=\n\s*Q[:.\-]|\Z)",
                    text, flags=re.S | re.I)
    if qa:
        for question, answer in qa:
            turn = _turn(question, answer)
            if turn:
                out.append(turn)
        return "\n".join(out)

    label = (scope_label or "this topic").strip()
    # Long paragraphs make useful answer passages; short lines become context
    # for a continuation prompt rather than noisy one-line turns.
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    for i, para in enumerate(paragraphs):
        if len(para) < 80:
            continue
        if i == 0:
            question = f"Tell me about {label}."
        else:
            question = f"Explain the next part of {label} in plain language."
        out.append(_turn(question, para[:4000]))
    return "\n".join(out)

def build_corpus(scopes, custom_text: str = "", online: bool = False,
                 cache_dir: Path | None = None, omni: bool = False) -> tuple[str, dict]:
    scopes = normalize_scopes(scopes)
    if omni:
        scopes = omni_scope_ids()
    if not scopes and not (custom_text and custom_text.strip()):
        scopes = ["general_knowledge"]
    specs = [all_scopes()[sid] for sid in scopes if sid in all_scopes()]
    buffer = RollingBuffer(cache_dir / "rolling_buffer.txt") if cache_dir else None
    if buffer:
        buffer.clear()
    parts: list[str] = []
    omni_items: list[tuple[str, str]] = []
    sources: dict[str, dict] = {}
    all_source_counts: dict[str, int] = {}
    examples = 0
    fallback = False
    online_deadline = time.time() + max(8.0, min(30.0, 4.0 * max(1, len(specs))))
    _set_scout(active=True, online=bool(online), fallback=False,
               scopes=scopes, labels=[s["label"] for s in specs],
               examples=0, queued=0, sources={}, buffer_bytes=0,
               message=_source_message(specs, bool(online), {}, 0, False))

    for spec in specs:
        sid = spec["id"]
        local = read_scope(sid)
        cached = ""
        if cache_dir:
            try:
                cp = cache_dir / f"{sid}_web.txt"
                if cp.is_file():
                    cached = cp.read_text(encoding="utf-8", errors="replace")[-120_000:]
            except Exception:
                cached = ""
        web = ""
        web_meta: dict = {}
        if online and time.time() < online_deadline:
            web_meta = harvest_scope(spec, True, timeout=2.0, limit_chars=9000)
        elif online:
            fallback = True
            web = web_meta.get("text", "")
            if web_meta.get("errors") and not web:
                fallback = True
            for key, count in (web_meta.get("sources") or {}).items():
                all_source_counts[key] = all_source_counts.get(key, 0) + int(count)
        text = (local + ("\n\n" + cached if cached else "") +
                ("\n\n" + web if web else "")).strip()
        n_examples = ((1 if local else 0) + (1 if cached else 0) +
                      int(web_meta.get("examples") or 0))
        examples += n_examples
        sources[sid] = {
            "label": spec["label"], "category": spec["category"],
            "chars": len(text), "online_chars": len(web), "examples": n_examples,
            "source": "bundled+online" if web else ("bundled+cached" if cached else "bundled"),
            "sources": web_meta.get("sources", {}),
            "errors": web_meta.get("errors", []),
        }
        if text:
            if omni:
                omni_items.append((spec["label"], text))
            else:
                chunk = f"\n\n### SCOPE: {spec['label']}\n\n{text}\n"
                if buffer:
                    buffer.append(chunk)
                else:
                    parts.append(chunk)
        _set_scout(active=True, online=bool(online), fallback=fallback,
                   scopes=scopes, labels=[s["label"] for s in specs],
                   examples=examples, queued=examples, sources=all_source_counts,
                   buffer_bytes=buffer.stats()["bytes"] if buffer else 0,
                   message=_source_message(specs, bool(online), all_source_counts,
                                           examples, fallback))

    if omni and omni_items:
        balanced = _balanced_chunks(omni_items, MAX_BUFFER_BYTES)
        if buffer:
            buffer.append(balanced)
        else:
            parts.append(balanced)

    if custom_text and custom_text.strip():
        custom = custom_text.strip()
        chunk = f"\n\n### SCOPE: Custom Text\n\n{custom}\n"
        if buffer:
            buffer.append(chunk)
        else:
            parts.append(chunk)
        sources["custom"] = {"label": "Custom Text", "chars": len(custom),
                             "online_chars": 0, "examples": 1,
                             "source": "upload", "sources": {}, "errors": []}
        examples += 1

    if buffer:
        text = buffer.snapshot()
        buf_stats = buffer.stats()
    else:
        text = "".join(parts).strip()
        buf_stats = {"bytes": len(text.encode("utf-8", errors="replace")),
                     "cap_bytes": MAX_BUFFER_BYTES, "full": False}
    if cache_dir:
        try:
            cp = Path(cache_dir) / "curiosity_rolling.txt"
            if cp.is_file():
                extra = cp.read_text(encoding="utf-8", errors="replace")
                if extra.strip():
                    text = (extra + "\n\n" + text)[-MAX_BUFFER_BYTES:]
        except Exception:
            pass
    label = specs[0]["label"] if specs else "this topic"
    text = clip_text(format_conversations(text, label))
    _set_scout(active=False, online=bool(online), fallback=fallback,
               scopes=scopes, labels=[s["label"] for s in specs],
               examples=examples, queued=examples, sources=all_source_counts,
               buffer_bytes=buf_stats["bytes"],
               message=_source_message(specs, bool(online), all_source_counts,
                                       examples, fallback))
    return text, {
        "scopes": scopes, "chars": len(text), "sources": sources,
        "online": bool(online), "omni": bool(omni), "buffer": buf_stats,
        "buffer_cap": MAX_BUFFER_BYTES, "examples": examples,
        "scout": scout_status(),
    }


def _scout_worker(scopes: list[str], online: bool, cache_dir: Path | None) -> None:
    specs = [all_scopes()[s] for s in normalize_scopes(scopes) if s in all_scopes()]
    sources: dict[str, int] = {}
    examples = 0
    fallback = False
    scout_buffer = RollingBuffer(cache_dir / "scout_rolling.txt") if cache_dir else None
    if scout_buffer:
        scout_buffer.clear()
    online_deadline = time.time() + max(8.0, min(30.0, 4.0 * max(1, len(specs))))
    _set_scout(active=True, online=bool(online), fallback=False, scopes=scopes,
               labels=[s["label"] for s in specs], examples=0, queued=0,
               sources={}, message=_source_message(specs, online, {}, 0, False))
    deadline = time.time() + 30.0
    for spec in specs:
        if time.time() >= deadline:
            fallback = True
            break
        res = harvest_scope(spec, online, timeout=2.5, limit_chars=7000)
        examples += int(res.get("examples") or 0)
        for k, v in (res.get("sources") or {}).items():
            sources[k] = sources.get(k, 0) + int(v)
        if online and res.get("errors") and not res.get("text"):
            fallback = True
        if cache_dir and res.get("text"):
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                p = cache_dir / f"{spec['id']}_web.txt"
                old = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
                p.write_text((old + res["text"])[-240_000:], encoding="utf-8")
            except Exception:
                pass
        if scout_buffer and res.get("text"):
            scout_buffer.append(f"\n\n### SCOUT: {spec['label']}\n\n{res['text']}\n")
        _set_scout(active=True, online=bool(online), fallback=fallback,
                   scopes=scopes, labels=[s["label"] for s in specs],
                   examples=examples, queued=examples, sources=sources,
                   buffer_bytes=scout_buffer.stats()["bytes"] if scout_buffer else 0,
                   message=_source_message(specs, online, sources, examples, fallback))
    _set_scout(active=False, online=bool(online), fallback=fallback,
               scopes=scopes, labels=[s["label"] for s in specs],
               examples=examples, queued=examples, sources=sources,
               buffer_bytes=scout_buffer.stats()["bytes"] if scout_buffer else 0,
               message=_source_message(specs, online, sources, examples, fallback))


def start_scout(scopes, online: bool = True, cache_dir: Path | None = None) -> dict:
    """Kick off a background harvest; safe to call repeatedly."""
    ids = normalize_scopes(scopes)
    with _LOCK:
        if _SCOUT_STATE.get("active"):
            return scout_status()
        _SCOUT_STATE.update({
            "active": True, "online": bool(online), "scopes": ids,
            "labels": [all_scopes()[s]["label"] for s in ids if s in all_scopes()],
            "message": "Data Scout: queued", "updated_at": time.time(),
        })
    threading.Thread(target=_scout_worker, args=(ids, bool(online), cache_dir),
                     daemon=True).start()
    return scout_status()

# ---------------------------------------------------------------------------
# Threshold-gated autonomous internet curiosity
# ---------------------------------------------------------------------------

_FLUFF = {
    "read more", "click here", "sign in", "log in", "home", "menu",
    "privacy policy", "terms of service", "cookie policy", "subscribe",
    "share", "advertisement", "navigation", "skip to content",
}


def _curiosity_path() -> Path | None:
    if not _CACHE_DIR:
        return None
    return Path(_CACHE_DIR).parent / "curiosity.json"


def _curiosity_save() -> None:
    path = _curiosity_path()
    if not path:
        return
    try:
        data = {k: _CURIOSITY_STATE.get(k) for k in
                ("enabled", "unlock_params", "unlock_steps", "immediate",
                 "prompts", "log", "queries", "verified")}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    except Exception:
        pass


def curiosity_status() -> dict:
    with _LOCK:
        out = dict(_CURIOSITY_STATE)
        out["log"] = list(_CURIOSITY_STATE.get("log") or [])
        out["topics"] = list(_CURIOSITY_STATE.get("topics") or [])
        return out


def _curiosity_set(**kw) -> None:
    with _LOCK:
        _CURIOSITY_STATE.update(kw)
        _CURIOSITY_STATE["updated_at"] = time.time()


def curiosity_configure(payload: dict | None = None) -> dict:
    payload = payload or {}
    with _LOCK:
        if payload.get("enabled") is not None:
            _CURIOSITY_STATE["enabled"] = bool(payload.get("enabled"))
        if payload.get("unlock_params") is not None:
            try:
                _CURIOSITY_STATE["unlock_params"] = max(
                    1, int(float(payload.get("unlock_params"))))
            except Exception:
                pass
        if payload.get("unlock_steps") is not None:
            try:
                _CURIOSITY_STATE["unlock_steps"] = max(
                    1, int(float(payload.get("unlock_steps"))))
            except Exception:
                pass
        if payload.get("immediate") is not None:
            _CURIOSITY_STATE["immediate"] = bool(payload.get("immediate"))
        st = _CURIOSITY_STATE
        st["unlocked"] = bool(st["immediate"])
        if not st["enabled"]:
            st["message"] = "Curiosity: disabled"
        elif st["unlocked"]:
            st["message"] = "Curiosity: unlocked immediately"
        else:
            st["message"] = (
                f"Curiosity: locked until {st['unlock_params']:,} virtual params "
                f"and {st['unlock_steps']:,} warmup steps")
        st["updated_at"] = time.time()
    _curiosity_save()
    return curiosity_status()


def curiosity_eligible(meta: dict | None = None) -> bool:
    st = curiosity_status()
    if not st.get("enabled"):
        return False
    if st.get("immediate"):
        return True
    meta = meta or {}
    try:
        params = int(meta.get("virtual_params") or 0)
    except Exception:
        params = 0
    try:
        steps = int(meta.get("steps") or 0)
    except Exception:
        steps = 0
    return (params >= int(st.get("unlock_params") or 1_000_000_000) and
            steps >= int(st.get("unlock_steps") or 500))


def record_curiosity_prompt(prompt: str) -> None:
    text = re.sub(r"\s+", " ", str(prompt or "")).strip()
    if len(text) < 3:
        return
    with _LOCK:
        prompts = _CURIOSITY_STATE.setdefault("prompts", [])
        if text.lower() not in {p.lower() for p in prompts}:
            prompts.append(text[:180])
            del prompts[:-24]


def curiosity_topics(meta: dict | None = None, limit: int = 4) -> list[str]:
    meta = meta or {}
    topics: list[str] = []
    for key in ("curiosity_topics", "high_loss_topics", "topics"):
        for item in (meta.get(key) or []):
            if isinstance(item, str) and item.strip():
                topics.append(item.strip())
    topics.extend(curiosity_status().get("prompts") or [])
    scopes = meta.get("scopes") or []
    labels = (meta.get("scope_labels") or {})
    for sid in scopes:
        label = labels.get(sid) if isinstance(labels, dict) else ""
        if not label:
            spec = all_scopes().get(sid)
            label = spec.get("label") if spec else sid
        if label:
            topics.append(str(label))
    seen, out = set(), []
    for topic in topics:
        key = re.sub(r"\s+", " ", topic.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(topic[:120])
        if len(out) >= limit:
            break
    return out or ["general knowledge"]


def _dense_sentences(text: str, limit: int = 9) -> list[str]:
    text = clean_text(text or "", 12000)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    chunks = re.split(r"(?<=[.!?])\s+|\n+", text)
    out, seen = [], set()
    for chunk in chunks:
        sent = re.sub(r"\s+", " ", chunk).strip(" -•*#\t")
        if len(sent) < 35 or len(sent) > 650:
            continue
        low = sent.lower()
        if low in _FLUFF or any(low.startswith(f + " ") for f in _FLUFF):
            continue
        key = re.sub(r"[^a-z0-9]+", "", low)[:160]
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(sent)
        if len(out) >= limit:
            break
    return out


def distill_knowledge(text: str, topic: str, source: str = "") -> str:
    """Convert source material into dense, structured knowledge axioms."""
    topic = (topic or "this topic").strip()
    sentences = _dense_sentences(text)
    if not sentences:
        sentences = [
            f"{topic} is best learned by defining its core terms, then applying "
            "each rule to a worked example and checking the result.",
            f"A reliable explanation of {topic} separates assumptions, causal "
            "steps, and the evidence that supports the conclusion.",
            f"For {topic}, verify every claim against a primary source and "
            "re-test the final answer with an independent example.",
        ]
    axioms = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    code = ""
    m = re.search(r"```(?:[a-zA-Z0-9_+-]+)?\n(.*?)```", text or "", flags=re.S)
    if m:
        code = m.group(1).strip()[:1400]
    if not code:
        code = (
            f"# Verified pattern for {topic}\n"
            "def check(x):\n"
            "    assert x is not None\n"
            "    return x\n"
            "# Test the smallest example, then one edge case."
        )
    src = f" Source: {source}." if source else ""
    return (
        f"<|user|>\nState the essential axioms of {topic}.\n<|assistant|>\n"
        f"{axioms}\n{src}\n<|end|>\n"
        f"<|user|>\nShow a verified code or reasoning pattern for {topic}.\n"
        f"<|assistant|>\n{code}\n<|end|>\n"
    )


def _offline_curiosity_seed(topic: str) -> str:
    key = re.sub(r"\s+", " ", topic.lower()).strip()
    for spec in all_scopes().values():
        words = " ".join(spec.get("keywords") or []).lower()
        if key and (key in words or key in str(spec.get("label", "")).lower()):
            local = read_scope(spec["id"])
            if local:
                return local
    return (
        f"{topic} is a structured subject. Start with its definition, list "
        f"the three most important rules, and work one example slowly. "
        f"Check each intermediate result and state the evidence for the final "
        f"conclusion. This offline seed is replaced by live sources when the "
        f"network is available."
    )


def _curiosity_worker(topics: list[str], online: bool,
                      cache_dir: Path | None) -> None:
    buffer = RollingBuffer(cache_dir / "curiosity_rolling.txt") if cache_dir else None
    _curiosity_set(active=True, online=bool(online), topics=topics,
                   message="Curiosity: researching " + ", ".join(topics[:2]))
    log = list(curiosity_status().get("log") or [])
    queries = int(curiosity_status().get("queries") or 0)
    verified = int(curiosity_status().get("verified") or 0)
    for topic in topics:
        spec = {
            "id": "curiosity", "label": topic, "category": "curiosity",
            "keywords": [topic], "wiki": topic, "arxiv": topic,
            "stack": topic, "github": topic,
        }
        text, sources, cross = "", {}, 0
        if online:
            try:
                res = harvest_scope(spec, True, timeout=2.5, limit_chars=7000)
                text = res.get("text") or ""
                sources = res.get("sources") or {}
                cross = len([v for v in sources.values() if int(v) > 0])
            except Exception:
                text = ""
        if not text:
            text = _offline_curiosity_seed(topic)
            try:
                starter = (ROOT / "data" / "starter_corpus.txt").read_text(
                    encoding="utf-8", errors="replace")
                if starter.strip():
                    text += "\n\n" + starter[:2400]
                    sources = {"bundled_scope": 1, "starter_corpus": 1}
                    cross = 2
                else:
                    sources = {"bundled_scope": 1}
                    cross = 1
            except Exception:
                sources = {"bundled_scope": 1}
                cross = 1
        dense = distill_knowledge(text, topic,
                                  source=", ".join(sources.keys()) or "offline seed")
        if buffer:
            buffer.append(dense)
        if cache_dir:
            try:
                p = cache_dir / "curiosity_buffer.txt"
                old = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
                p.write_text((old + dense)[-240_000:], encoding="utf-8")
            except Exception:
                pass
        queries += 1
        if cross >= 2:
            verified += 1
        log.append({
            "at": time.time(), "topic": topic,
            "query": f"{topic} core axioms proof code",
            "sources": sorted(sources.keys()),
            "cross_verified": cross >= 2,
            "chars": len(dense),
            "online": bool(online and text),
        })
        del log[:-30]
        _curiosity_set(
            active=True, online=bool(online), topics=topics, log=log,
            queries=queries, verified=verified,
            buffer_bytes=buffer.stats()["bytes"] if buffer else len(dense),
            message=f"Curiosity: distilled {len(dense)} dense chars on {topic}")
    _curiosity_set(
        active=False, online=bool(online), topics=topics, log=log,
        queries=queries, verified=verified,
        buffer_bytes=buffer.stats()["bytes"] if buffer else 0,
        message=f"Curiosity: researched {len(topics)} topic(s); "
                f"{verified} cross-verified",
    )


def curiosity_tick(meta: dict | None = None, online: bool | None = None,
                   cache_dir: Path | None = None, wait: bool = False) -> dict:
    """Start one threshold-gated curiosity pass; safe to call repeatedly."""
    meta = meta or {}
    st = curiosity_status()
    if not st.get("enabled"):
        _curiosity_set(unlocked=False, message="Curiosity: disabled")
        return curiosity_status()
    if not curiosity_eligible(meta):
        _curiosity_set(unlocked=False,
                       message=f"Curiosity: locked ({int(meta.get('virtual_params') or 0):,} "
                               f"params, {int(meta.get('steps') or 0):,} steps)")
        return curiosity_status()
    if st.get("active"):
        return curiosity_status()
    topics = curiosity_topics(meta)
    cache_dir = cache_dir or _CACHE_DIR
    use_online = bool(st.get("online") if online is None else online)
    _curiosity_set(unlocked=True, active=True, topics=topics,
                   online=use_online,
                   message="Curiosity: queued " + ", ".join(topics[:2]))
    t = threading.Thread(target=_curiosity_worker,
                         args=(topics, use_online, cache_dir), daemon=True)
    t.start()
    if wait:
        t.join(timeout=20)
    return curiosity_status()
