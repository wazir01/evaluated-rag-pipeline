# 04 · Evaluated RAG Pipeline

A RAG system that **measures itself**. It runs four retrieval strategies over a
labelled question set and scores them with real IR metrics, then lets you try
live questions against any strategy — all on **local models** (Ollama +
ChromaDB), no API keys, no cloud.

Most RAG demos stop at "it answers questions." This one answers the next
question an engineer actually asks: *which retrieval strategy is best for this
corpus, and how do you know?*

---

## What it compares

| Strategy | How it retrieves |
|---|---|
| **Vector only** | dense embedding similarity (cosine) |
| **BM25** | sparse keyword scoring |
| **Hybrid (RRF)** | Reciprocal Rank Fusion of vector + BM25 |
| **Hybrid + MMR** | hybrid candidates re-ranked for relevance *and* diversity |

## Metrics

- **hit@k** — did a top-k chunk contain the answer?
- **hit@1** — was the very first chunk the right one?
- **MRR** — mean reciprocal rank of the first correct chunk.
- **Answer accuracy** — generated answers graded against expected keywords.

> **Why chunk-level, not document-level?** On a small, topically-separated
> corpus every strategy finds the right *document* (hit@k = 1.00 for all — a
> useless benchmark). This harness labels each gold question with the exact
> **answer span** (e.g. `"30 cm"`) and only counts a hit when a retrieved chunk
> actually contains that span. That forces each strategy to rank the *one chunk
> that holds the answer*, which is where vector, BM25 and hybrid genuinely
> diverge. On the sample corpus BM25 edges ahead — the questions are keyword-rich
> and factual — which is itself a legitimate, defensible finding.

---

## Run it

```bat
ollama serve            :: in one terminal
run.bat                 :: in another  ->  http://localhost:8003
```

Models used (pull once):

```bat
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

In the dashboard: **Build index** → **Run evaluation** → read the comparison
bars, per-question table and answer-quality gauge → use **Try a question** to
probe any single strategy live.

---

## Files

| File | Role |
|---|---|
| `rag_engine.py` | indexing + the four retrieval strategies + answer generation |
| `evaluate.py`   | metric harness (`run_eval` streams progress events) |
| `dataset.json`  | 10 gold Q&A pairs, each with an answer **span** + keywords |
| `api.py`        | FastAPI backend (status / ingest / evaluate / query) |
| `web/`          | analytics dashboard (vanilla HTML/CSS/JS, no chart libs) |
| `data/`         | sample corpus (handbook, product FAQ, IT onboarding) |

## Extend it

Drop your own `.md`/`.txt` files in `data/`, add matching rows to
`dataset.json` (question, answer, source, **span**, keywords), rebuild, and
re-run. The span is the only non-obvious field: pick a short, distinctive
string that appears in exactly the chunk that answers the question.

*Project 4 of 4 — local LLM / RAG / AI series.*
