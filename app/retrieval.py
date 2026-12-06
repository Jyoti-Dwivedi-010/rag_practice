"""Hybrid retrieval: BM25 (keywords) + dense (embeddings) -> RRF fusion -> cross-encoder rerank.

Two modes, so we can compare configurations on the same evaluation set:
  dense  = config A: embeddings only, in embedding order
  hybrid = config B: BM25 + embeddings, fused, then reranked

Try it from the shell:
    python -m app.retrieval "what is the code freeze time"
"""

import json
import re
import sys

import numpy as np
from rank_bm25 import BM25Okapi

from app import models
from app.config import settings
from app.ingest import chunk_text_for_search
from app.schemas import Chunk, Hit

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")  # keeps IDs like "fr-07" in one piece


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def rrf(rank_lists: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank) over every list an item appears in."""
    scores: dict[int, float] = {}
    for ranks in rank_lists:
        for rank, idx in enumerate(ranks, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


class Retriever:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray):
        self.chunks = chunks
        self.embeddings = embeddings
        self.texts = [chunk_text_for_search(c) for c in chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts]) if chunks else None

    @classmethod
    def empty(cls) -> "Retriever":
        return cls([], np.zeros((0, 1), dtype=np.float32))

    @classmethod
    def load(cls, index_dir=None) -> "Retriever":
        index_dir = index_dir or settings.index_dir
        chunks_path = index_dir / "chunks.jsonl"
        if not chunks_path.exists():
            return cls.empty()
        meta_path = index_dir / "meta.json"
        built_with = json.loads(meta_path.read_text())["embed_model"] if meta_path.exists() else "unknown"
        if built_with != models.embed_model_name():
            raise RuntimeError(f"index was built with {built_with} but the current embedder is "
                               f"{models.embed_model_name()}; rebuild it: python -m app.ingest")
        lines = [ln for ln in chunks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        chunks = [Chunk.model_validate_json(ln) for ln in lines]
        return cls(chunks, np.load(index_dir / "embeddings.npy"))

    def __len__(self) -> int:
        return len(self.chunks)

    def _dense(self, query: str, n: int) -> list[int]:
        sims = self.embeddings @ models.embed_query(query)  # vectors are normalised, so dot product = cosine similarity
        return [int(i) for i in np.argsort(-sims)[:n]]

    def _bm25(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(-scores)[:n] if scores[i] > 0]

    def search(self, query: str, mode: str = "hybrid", k: int | None = None) -> list[Hit]:
        k = k or settings.top_k
        if not self.chunks:
            return []
        n = settings.candidates
        dense = self._dense(query, n)
        dense_rank = {idx: r for r, idx in enumerate(dense, start=1)}

        if mode == "dense":
            candidates = dense[:k]
            fused = {idx: 0.0 for idx in candidates}
            bm25_rank: dict[int, int] = {}
        else:
            bm25 = self._bm25(query, n)
            bm25_rank = {idx: r for r, idx in enumerate(bm25, start=1)}
            fused = rrf([dense, bm25])
            candidates = sorted(fused, key=fused.get, reverse=True)[:n]

        # The reranker reads query and passage together, which is slower but more accurate.
        # Both modes get a rerank score because the "not found" rule uses it.
        scores = models.rerank(query, [self.texts[i] for i in candidates])
        hits = [
            Hit(
                chunk=self.chunks[i],
                dense_rank=dense_rank.get(i),
                bm25_rank=bm25_rank.get(i),
                fused_score=round(fused[i], 5),
                rerank_score=round(s, 4),
            )
            for i, s in zip(candidates, scores, strict=True)
        ]
        if mode == "hybrid":
            hits.sort(key=lambda h: h.rerank_score, reverse=True)
        return hits[:k]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is the code freeze time?"
    for h in Retriever.load().search(question):
        print(f"{h.rerank_score:7.3f}  dense#{h.dense_rank}  bm25#{h.bm25_rank}  {h.chunk.doc} [{h.chunk.location}]")
        print("        ", h.chunk.text[:140].replace("\n", " "))
