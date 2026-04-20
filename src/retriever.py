"""Hybrid retrieval: BM25 + dense (FAISS / Vertex AI Vector Search)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
import numpy as np
from rank_bm25 import BM25Okapi


@dataclass
class RetrievedChunk:
    doc_id: str
    text: str
    score: float
    source: str


class HybridRetriever:
    """Combines BM25 sparse retrieval with dense embeddings for RAG."""

    def __init__(self, corpus: List[dict], embed_fn, top_k: int = 8):
        self.corpus = corpus
        self.embed_fn = embed_fn
        self.top_k = top_k
        tokenized = [doc["text"].lower().split() for doc in corpus]
        self.bm25 = BM25Okapi(tokenized)
        self.doc_embeddings = np.vstack([embed_fn(d["text"]) for d in corpus])

    def _dense_scores(self, query: str) -> np.ndarray:
        q = self.embed_fn(query)
        sims = self.doc_embeddings @ q / (
            np.linalg.norm(self.doc_embeddings, axis=1) * np.linalg.norm(q) + 1e-9
        )
        return sims

    def retrieve(self, query: str, alpha: float = 0.55) -> List[RetrievedChunk]:
        bm25_scores = np.array(self.bm25.get_scores(query.lower().split()))
        dense_scores = self._dense_scores(query)

        def _norm(x):
            if x.max() - x.min() < 1e-9:
                return np.zeros_like(x)
            return (x - x.min()) / (x.max() - x.min())

        fused = alpha * _norm(dense_scores) + (1 - alpha) * _norm(bm25_scores)
        top_idx = np.argsort(-fused)[: self.top_k]
        return [
            RetrievedChunk(
                doc_id=self.corpus[i]["doc_id"],
                text=self.corpus[i]["text"],
                score=float(fused[i]),
                source=self.corpus[i].get("source", ""),
            )
            for i in top_idx
        ]
