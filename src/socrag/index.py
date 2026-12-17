"""Chunk database (FAISS) + retrievers, incl. the CRAFT multi-view retriever (paper Sec. III-A/B, IV-A)."""
from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

from .chunking import Chunk, build_chunks


class ChunkIndex:
    """Chunk database: each chunk is stored with an embedding of `chunk.embed_text`."""

    def __init__(self, chunks: list, embedder):
        self.chunks = chunks
        self.embedder = embedder
        vecs = embedder.embed([c.embed_text for c in chunks]) if chunks else np.zeros((0, embedder.dim), "float32")
        self.index = faiss.IndexFlatIP(vecs.shape[1])  # vectors are normalised -> cosine
        self.index.add(vecs)

    def search(self, query: str, k: int):
        """Top-k most similar chunks: [(chunk_id, chunk, score)]."""
        k = min(k, len(self.chunks))
        if k == 0:
            return []
        q = self.embedder.embed([query])
        scores, ids = self.index.search(q, k)
        return [(int(i), self.chunks[int(i)], float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


class Retriever:
    def retrieve(self, query: str, k: int):  # -> [(chunk, score)]
        raise NotImplementedError


class VectorRetriever(Retriever):
    def __init__(self, index: ChunkIndex):
        self.index = index

    def retrieve(self, query, k):
        return [(c, s) for _, c, s in self.index.search(query, k)]


class CraftRetriever(Retriever):
    """CRAFT adapted to return exactly k results (paper Sec. IV-A).

    Three views (summary, endpoint name, endpoint description) each give a ranked result list.
    Walk the lists in lock-step, adding one element to the summary set, then the name set, then the
    description set, and so on; after every addition count the endpoints present in >= 2 of the three
    sets and stop as soon as k endpoints qualify. If fewer than k qualify, deepen the per-view top-k
    (k, 2k, 3k, ...) and repeat.
    """

    def __init__(self, summary: ChunkIndex, name: ChunkIndex, description: ChunkIndex):
        self.views = [summary, name, description]
        self.n = len(summary.chunks)

    def retrieve(self, query, k):
        k = min(k, self.n)
        depth = k
        while True:
            ranked = [v.search(query, depth) for v in self.views]
            sets = [set(), set(), set()]
            order = []  # endpoint chunk ids in order of qualification
            qualified = set()
            for pos in range(depth):
                for vi in range(3):
                    if pos >= len(ranked[vi]):
                        continue
                    cid = ranked[vi][pos][0]
                    sets[vi].add(cid)
                    if cid not in qualified and sum(cid in s for s in sets) >= 2:
                        qualified.add(cid)
                        order.append(cid)
                        if len(order) >= k:
                            chunks = self.views[0].chunks
                            return [(chunks[i], 1.0) for i in order]
            if depth >= self.n:
                chunks = self.views[0].chunks
                return [(chunks[i], 1.0) for i in order]
            depth += k


def make_retriever(strategy: str, openapis: list, embedder, llm=None) -> Retriever:
    if strategy == "CRAFT":
        return CraftRetriever(
            ChunkIndex(build_chunks("SUMMARY", openapis, llm), embedder),
            ChunkIndex(build_chunks("ENDPOINT_NAME", openapis, llm), embedder),
            ChunkIndex(build_chunks("ENDPOINT_DESCRIPTION", openapis, llm), embedder),
        )
    return VectorRetriever(ChunkIndex(build_chunks(strategy, openapis, llm), embedder))
