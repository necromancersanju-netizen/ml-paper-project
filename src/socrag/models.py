"""Embedding models (paper: OpenAI text-embedding-3-large, BAAI/bge-small-en-v1.5, NVIDIA NV-Embed-v2)
and a cached chat-LLM helper. Embeddings are L2-normalised so inner product == cosine."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .common import DATA

LLM_MODEL = os.environ.get("SOCRAG_LLM", "gpt-4o-2024-11-20")  # used by the reference code
# Any OpenAI-compatible server works, e.g. Ollama: SOCRAG_BASE_URL=http://localhost:11434/v1
EMBED_MODEL = os.environ.get("SOCRAG_EMBED_MODEL", "nomic-embed-text")  # for --embedder ollama


def make_client():
    """OpenAI client; honours SOCRAG_BASE_URL / SOCRAG_API_KEY (Ollama ignores the key but one must be set)."""
    import openai
    base = os.environ.get("SOCRAG_BASE_URL")
    if base:
        # local servers are slow: long timeout + automatic retries
        return openai.OpenAI(base_url=base, api_key=os.environ.get("SOCRAG_API_KEY", "ollama"), timeout=1800, max_retries=5)
    return openai.OpenAI()


def _atomic_write(path, writer, mode):
    """Write to a temp file then rename, so an interrupted run never leaves a half-written cache file."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, mode, **({"encoding": "utf-8"} if "b" not in mode else {})) as fh:
        writer(fh)
    os.replace(tmp, path)


def _h(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()


class Embedder:
    """Base class with an on-disk per-model cache so each distinct text is embedded once."""
    name = "base"
    dim = 0

    def __init__(self):
        self._dir = DATA / "cache" / "embeddings" / self.name
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _embed_raw(self, texts: list) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def embed(self, texts: list) -> np.ndarray:
        out = [None] * len(texts)
        todo = []
        for i, t in enumerate(texts):
            f = self._dir / (_h(t) + ".npy")
            try:
                out[i] = np.load(f)
            except Exception:  # missing or corrupt (e.g. interrupted write) -> recompute
                todo.append(i)
        if todo:
            vecs = self._embed_raw([texts[i] for i in todo])
            vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
            for i, v in zip(todo, vecs):
                v = v.astype("float32")
                _atomic_write(self._dir / (_h(texts[i]) + ".npy"), lambda fh, v=v: np.save(fh, v), "wb")
                out[i] = v
        return np.stack(out).astype("float32")


class OpenAIEmbedder(Embedder):
    name, dim = "oai", 3072

    def __init__(self):
        super().__init__()
        self.client = make_client()

    def _embed_raw(self, texts):
        res = []
        for i in range(0, len(texts), 256):
            r = self.client.embeddings.create(model="text-embedding-3-large", input=texts[i:i + 256])
            res.extend(d.embedding for d in r.data)
        return np.array(res, dtype="float32")


class OllamaEmbedder(Embedder):
    """Local embeddings through Ollama's OpenAI-compatible endpoint (free). Model: SOCRAG_EMBED_MODEL."""
    dim = 0

    def __init__(self):
        if not os.environ.get("SOCRAG_BASE_URL"):
            os.environ["SOCRAG_BASE_URL"] = "http://localhost:11434/v1"
        self.model = EMBED_MODEL
        self.name = "ollama_" + self.model.replace(":", "_").replace("/", "_")
        super().__init__()
        self.client = make_client()

    def _embed_raw(self, texts):
        res = []
        batch = int(os.environ.get("SOCRAG_EMBED_BATCH", "8"))  # small batches: local runners can crash on big ones
        for i in range(0, len(texts), batch):
            for attempt in range(6):  # the Ollama embedding runner occasionally drops; wait and retry
                try:
                    r = self.client.embeddings.create(model=self.model, input=texts[i:i + batch])
                    break
                except Exception:
                    if attempt == 5:
                        raise
                    time.sleep(5 * (attempt + 1))
            res.extend(d.embedding for d in r.data)
        return np.array(res, dtype="float32")


class HFEmbedder(Embedder):
    def __init__(self, hf_name: str, name: str, dim: int, trust_remote_code=False, prefix=""):
        self.name, self.dim, self.prefix = name, dim, prefix
        super().__init__()
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(hf_name, trust_remote_code=trust_remote_code)

    def _embed_raw(self, texts):
        return np.asarray(self.model.encode([self.prefix + t for t in texts], batch_size=16), dtype="float32")


class HashEmbedder(Embedder):
    """Deterministic offline bag-of-words embedder, ONLY for tests/smoke runs (no API/GPU needed)."""
    name, dim = "hash", 512

    def _embed_raw(self, texts):
        import re
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, int(_h(w), 16) % self.dim] += 1.0
        return out


def get_embedder(key: str) -> Embedder:
    if key == "oai":
        return OpenAIEmbedder()
    if key == "bge":
        return HFEmbedder("BAAI/bge-small-en-v1.5", "bge_small", 384)
    if key == "nvidia":
        return HFEmbedder("nvidia/NV-Embed-v2", "nvidia", 4096, trust_remote_code=True)
    if key == "ollama":
        return OllamaEmbedder()
    if key == "hash":
        return HashEmbedder()
    raise ValueError(key)


class LLM:
    """Thin OpenAI chat wrapper with a JSON-file cache (summaries/queries are generated once)."""

    def __init__(self, model: str = LLM_MODEL):
        self.client = make_client()
        self.model = model
        self._dir = DATA / "cache" / "llm"
        self._dir.mkdir(parents=True, exist_ok=True)

    def chat(self, prompt: str, cache: bool = True) -> str:
        f = self._dir / (_h(self.model, prompt) + ".json")
        if cache and f.exists():
            try:
                return json.loads(f.read_text(encoding="utf-8"))["answer"]
            except (ValueError, KeyError):
                pass  # corrupt/empty cache file (e.g. power loss mid-write) -> regenerate
        ans = None
        for attempt in range(4):  # retry transient failures (local servers can drop requests under load)
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": prompt}]
                )
                ans = r.choices[0].message.content
                if ans:
                    break
            except Exception:
                if attempt == 3:
                    raise
            time.sleep(2 * (attempt + 1))
        ans = ans or ""
        if cache:
            _atomic_write(f, lambda fh: fh.write(json.dumps({"prompt": prompt, "answer": ans})), "w")
        return ans

    def chat_many(self, prompts: list, workers: int = None) -> list:
        if workers is None:  # a local Ollama server handles few parallel requests
            workers = int(os.environ.get("SOCRAG_WORKERS", "2" if os.environ.get("SOCRAG_BASE_URL") else "8"))
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(self.chat, prompts))
