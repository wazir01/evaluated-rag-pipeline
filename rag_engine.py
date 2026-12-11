"""RAG engine with multiple retrieval strategies, for comparison/evaluation.

Strategies:
  - vector      : dense embedding similarity (ChromaDB)
  - bm25        : sparse keyword scoring (rank_bm25)
  - hybrid      : Reciprocal Rank Fusion of vector + bm25
  - hybrid_mmr  : hybrid candidates re-ranked with Maximal Marginal Relevance
                  (balances relevance and diversity)

All local: Ollama embeddings + ChromaDB storage. No pandas, no cloud.
"""

import os
import re
import hashlib
from pathlib import Path

import numpy as np
import chromadb
from rank_bm25 import BM25Okapi
from ollama import Client

EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:1b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

STRATEGIES = ["vector", "bm25", "hybrid", "hybrid_mmr"]
STRATEGY_LABELS = {
    "vector": "Vector only",
    "bm25": "BM25 (keyword)",
    "hybrid": "Hybrid (RRF)",
    "hybrid_mmr": "Hybrid + MMR rerank",
}

SYSTEM_PROMPT = (
    "You answer strictly from the provided context and cite sources like [Source 1]. "
    "If the answer is not in the context, say you don't know."
)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _chunk(text: str, size: int = 220, overlap: int = 40) -> list[str]:
    text = text.strip()
    out, start = [], 0
    while start < len(text):
        out.append(text[start:start + size])
        start += size - overlap
    return out


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-9
    return float(np.dot(a, b) / denom)


class RAGEngine:
    def __init__(self, persist_dir: str = "chroma_db"):
        self.db = chromadb.PersistentClient(path=persist_dir)
        self.col = self.db.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
        self.ollama = Client(host=OLLAMA_HOST)
        self._load()

    # ---------- indexing ----------
    def _embed(self, text: str) -> list[float]:
        return self.ollama.embeddings(model=EMBED_MODEL, prompt=text, keep_alive="30m")["embedding"]

    def _load(self):
        """Load all chunks + embeddings into memory and build the BM25 index."""
        data = self.col.get(include=["documents", "metadatas", "embeddings"])
        self.ids = data.get("ids", []) or []
        self.docs = data.get("documents", []) or []
        self.metas = data.get("metadatas", []) or []
        embs = data.get("embeddings")
        self.embs = np.array(embs) if embs is not None and len(embs) else np.zeros((0, 1))
        self.bm25 = BM25Okapi([_tokenize(d) for d in self.docs]) if self.docs else None

    def ingest_dir(self, folder: str) -> int:
        n = 0
        for p in Path(folder).glob("*"):
            if p.suffix.lower() in {".md", ".txt"}:
                n += self._ingest_file(p)
        self._load()
        return n

    def _ingest_file(self, path: Path) -> int:
        chunks = _chunk(path.read_text(encoding="utf-8", errors="ignore"))
        ids, docs, embs, metas = [], [], [], []
        for i, ch in enumerate(chunks):
            ids.append(hashlib.md5(f"{path.name}:{i}".encode()).hexdigest())
            docs.append(ch)
            embs.append(self._embed(ch))
            metas.append({"source": path.name, "chunk": i})
        if ids:
            self.col.upsert(ids=ids, documents=docs, embeddings=embs, metadatas=metas)
        return len(ids)

    def count(self) -> int:
        return self.col.count()

    def sources(self) -> list[str]:
        return sorted({m.get("source", "?") for m in self.metas})

    # ---------- rankings (return ordered lists of indices into self.docs) ----------
    def _rank_vector(self, query_emb: np.ndarray) -> list[int]:
        if not len(self.embs):
            return []
        sims = self.embs @ query_emb / (
            (np.linalg.norm(self.embs, axis=1) * np.linalg.norm(query_emb)) + 1e-9)
        return list(np.argsort(-sims))

    def _rank_bm25(self, query: str) -> list[int]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(_tokenize(query))
        return list(np.argsort(-scores))

    @staticmethod
    def _rrf(rank_lists: list[list[int]], k0: int = 60) -> list[int]:
        scores: dict[int, float] = {}
        for ranked in rank_lists:
            for rank, idx in enumerate(ranked):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (k0 + rank + 1)
        return sorted(scores, key=scores.get, reverse=True)

    def _mmr(self, query_emb: np.ndarray, cand: list[int], k: int, lam: float = 0.6) -> list[int]:
        selected: list[int] = []
        remaining = list(cand)
        rel = {i: _cos(query_emb, self.embs[i]) for i in remaining}
        while remaining and len(selected) < k:
            if not selected:
                best = max(remaining, key=lambda i: rel[i])
            else:
                best = max(remaining, key=lambda i: lam * rel[i]
                           - (1 - lam) * max(_cos(self.embs[i], self.embs[s]) for s in selected))
            selected.append(best)
            remaining.remove(best)
        return selected

    # ---------- public retrieval ----------
    def retrieve(self, query: str, strategy: str = "hybrid", k: int = 4) -> list[dict]:
        if not self.docs:
            return []
        q_emb = np.array(self._embed(query))
        if strategy == "vector":
            idxs = self._rank_vector(q_emb)[:k]
        elif strategy == "bm25":
            idxs = self._rank_bm25(query)[:k]
        elif strategy == "hybrid":
            idxs = self._rrf([self._rank_vector(q_emb)[:20], self._rank_bm25(query)[:20]])[:k]
        elif strategy == "hybrid_mmr":
            cand = self._rrf([self._rank_vector(q_emb)[:20], self._rank_bm25(query)[:20]])[:12]
            idxs = self._mmr(q_emb, cand, k)
        else:
            raise ValueError(f"unknown strategy {strategy}")
        return [{"text": self.docs[i], "source": self.metas[i].get("source"),
                 "chunk": self.metas[i].get("chunk")} for i in idxs]

    # ---------- generation ----------
    def answer(self, query: str, chunks: list[dict], model: str | None = None) -> str:
        context = "\n\n".join(f"[Source {i}: {c['source']}]\n{c['text']}"
                              for i, c in enumerate(chunks, 1))
        resp = self.ollama.chat(
            model=model or CHAT_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}],
            keep_alive="30m", options={"num_predict": 300, "temperature": 0.1},
        )
        return resp["message"]["content"]
