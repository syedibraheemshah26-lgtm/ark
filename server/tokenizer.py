"""Built-in byte/BPE tokenizer and dataset chunker for ArkForge.

No third-party dependencies. The tokenizer is deliberately small so it can be
trained in a second on a phone. Tokens are written as little-endian int32 for
the C core.
"""

from __future__ import annotations

import json
import os
import re
import struct
from collections import Counter, defaultdict


class ByteTokenizer:
    kind = "byte"

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = 256
        self.merges: list[tuple[int, int]] = []
        self._id_to_bytes = [bytes([i]) for i in range(256)]

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8", errors="replace"))

    def decode(self, ids: list[int]) -> str:
        out = bytearray()
        for i in ids:
            if 0 <= i < 256:
                out.append(i)
        return out.decode("utf-8", errors="ignore")

    def token_text(self, i: int) -> str:
        return bytes([i]).decode("utf-8", errors="ignore") if 0 <= i < 256 else ""

    def to_dict(self) -> dict:
        return {"kind": "byte", "vocab_size": 256, "merges": []}

    @classmethod
    def from_dict(cls, d: dict) -> "ByteTokenizer":
        return cls()


class CharTokenizer:
    """Character tokenizer: every output id maps to a printable character.

    This keeps a tiny demo readable even when the model is undertrained. It is
    used when the requested vocabulary is small and the corpus has a compact
    alphabet; otherwise ArkForge falls back to bytes or BPE.
    """

    kind = "char"

    def __init__(self, chars: str = ""):
        self.chars = chars
        self.vocab_size = len(chars) + 1  # id 0 = unknown
        self._stoi = {c: i + 1 for i, c in enumerate(chars)}

    @classmethod
    def train(cls, text: str) -> "CharTokenizer | None":
        chars = "".join(sorted(set(text)))
        if not chars or len(chars) > 255:
            return None
        return cls(chars)

    def encode(self, text: str) -> list[int]:
        return [self._stoi.get(c, 0) for c in text]

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            if 1 <= i <= len(self.chars):
                out.append(self.chars[i - 1])
        return "".join(out)

    def token_text(self, i: int) -> str:
        return self.chars[i - 1] if 1 <= i <= len(self.chars) else ""

    def to_dict(self) -> dict:
        return {"kind": "char", "vocab_size": self.vocab_size, "chars": self.chars}

    @classmethod
    def from_dict(cls, d: dict) -> "CharTokenizer":
        return cls(str(d.get("chars", "")))


class BPETokenizer:
    kind = "bpe"

    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.merges = list(merges or [])
        self.vocab_size = 256 + len(self.merges)
        self._ranks = {pair: i for i, pair in enumerate(self.merges)}
        self._id_to_bytes = [bytes([i]) for i in range(256)]
        for i, (a, b) in enumerate(self.merges):
            self._id_to_bytes.append(self._id_to_bytes[a] + self._id_to_bytes[b])
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def train(cls, text: str, vocab_size: int) -> "BPETokenizer":
        if vocab_size <= 256:
            return BPETokenizer([])
        # Train on word types weighted by frequency. Re-scanning every byte for
        # every merge is quadratic on a 60 KB scope corpus; this keeps the same
        # byte-pair merges but scales with unique words instead of raw length.
        freq = Counter(re.findall(r"\S+", text))
        words = {w: tuple(w.encode("utf-8", errors="replace")) for w in freq}
        merges: list[tuple[int, int]] = []
        for new_id in range(256, vocab_size):
            counts: Counter = Counter()
            where: dict[tuple[int, int], set[str]] = defaultdict(set)
            for w, toks in words.items():
                f = freq[w]
                for a, b in zip(toks, toks[1:]):
                    pair = (a, b)
                    counts[pair] += f
                    where[pair].add(w)
            if not counts:
                break
            pair, count = counts.most_common(1)[0]
            if count < 2:
                break
            merges.append(pair)
            for w in where.get(pair, ()):
                toks = words[w]
                out = []
                i = 0
                n = len(toks)
                while i < n:
                    if i + 1 < n and toks[i] == pair[0] and toks[i + 1] == pair[1]:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(toks[i])
                        i += 1
                words[w] = tuple(out)
        return BPETokenizer(merges)

    def _encode_word(self, word: str) -> list[int]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        tokens = list(word.encode("utf-8", errors="replace"))
        while len(tokens) > 1:
            best_rank = None
            best_i = -1
            for i in range(len(tokens) - 1):
                r = self._ranks.get((tokens[i], tokens[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_i < 0:
                break
            pair = (tokens[best_i], tokens[best_i + 1])
            new_id = 256 + int(best_rank)
            out = []
            i = 0
            n = len(tokens)
            while i < n:
                if i + 1 < n and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(tokens[i])
                    i += 1
            tokens = out
        self._cache[word] = tokens
        return tokens

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        for part in re.findall(r"\s+|\S+", text):
            if part.isspace():
                out.extend(part.encode("utf-8", errors="replace"))
            else:
                out.extend(self._encode_word(part))
        return out

    def decode(self, ids: list[int]) -> str:
        out = bytearray()
        for i in ids:
            if 0 <= i < len(self._id_to_bytes):
                out.extend(self._id_to_bytes[i])
        return out.decode("utf-8", errors="ignore")

    def token_text(self, i: int) -> str:
        if 0 <= i < len(self._id_to_bytes):
            return self._id_to_bytes[i].decode("utf-8", errors="ignore")
        return ""

    def to_dict(self) -> dict:
        return {
            "kind": "bpe",
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for a, b in self.merges],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BPETokenizer":
        return cls([(int(a), int(b)) for a, b in d.get("merges", [])])


def train_tokenizer(text: str, target_vocab: int = 512):
    """Train a compact character/BPE tokenizer, falling back to bytes."""
    text = text or ""
    target = int(target_vocab)
    if target <= 256 or len(text) < 512:
        ct = CharTokenizer.train(text)
        return ct if ct is not None else ByteTokenizer()
    # Do not spend more merges than the corpus can support.  Keep the default
    # merge budget modest so first-run model creation stays instant on phones;
    # experts can raise it with ARKFORGE_TOKENIZER_MERGES.
    budget = 256 + max(0, len(text) // 24)
    merge_cap = int(os.environ.get("ARKFORGE_TOKENIZER_MERGES", "320") or 320)
    merge_cap = max(257, min(4096, merge_cap))
    vocab = max(257, min(target, budget, merge_cap))
    return BPETokenizer.train(text, vocab)


def tokenizer_from_dict(d: dict):
    kind = d.get("kind")
    if kind == "bpe":
        return BPETokenizer.from_dict(d)
    if kind == "char":
        return CharTokenizer.from_dict(d)
    return ByteTokenizer.from_dict(d)


def load_tokenizer(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return tokenizer_from_dict(json.load(f))


def save_tokenizer(tok, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tok.to_dict(), f, separators=(",", ":"))


def write_tokens(tok, text: str, path: str, max_bytes: int | None = None) -> int:
    """Write little-endian int32 tokens, optionally keeping the newest tail.

    The rolling dataset buffer is capped at 20 MB, so a token file never grows
    beyond 5,000,000 tokens. Keeping the newest tail means fresh scout examples
    replace chunks that have already been trained on.
    """
    ids = tok.encode(text)
    if max_bytes is not None:
        max_ids = max(1, int(max_bytes) // 4)
        if len(ids) > max_ids:
            ids = ids[-max_ids:]
    with open(path, "wb") as f:
        if ids:
            f.write(struct.pack("<%di" % len(ids), *ids))
    return len(ids)


def read_tokens(path: str) -> list[int]:
    with open(path, "rb") as f:
        raw = f.read()
    n = len(raw) // 4
    return list(struct.unpack("<%di" % n, raw[: n * 4])) if n else []


def read_dataset_files(paths: list[str]) -> str:
    """Read .txt/.md/.jsonl files into one text blob."""
    parts: list[str] = []
    for p in paths:
        ext = os.path.splitext(p)[1].lower()
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            if ext == ".jsonl":
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        parts.append(line)
                        continue
                    if isinstance(obj, dict):
                        for key in ("text", "content", "prompt", "completion"):
                            v = obj.get(key)
                            if isinstance(v, str):
                                parts.append(v)
                    elif isinstance(obj, str):
                        parts.append(obj)
            else:
                parts.append(f.read())
    return "\n\n".join(p for p in parts if p.strip())


def chunk_text(text: str, chunk_chars: int = 4096) -> list[str]:
    """Split a text blob on paragraph boundaries for incremental processing."""
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for para in text.split("\n\n"):
        if size + len(para) > chunk_chars and cur:
            chunks.append("\n\n".join(cur))
            cur = []
            size = 0
        cur.append(para)
        size += len(para) + 2
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks
