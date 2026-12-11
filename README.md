# 📊 Evaluated RAG Pipeline

> A RAG system that **measures itself** — it benchmarks four retrieval strategies on a labelled Q&A set with real IR metrics, then lets you probe any strategy live. 100% local, no API keys.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-000000?logo=ollama&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6B6B)
![Status](https://img.shields.io/badge/status-complete-success)

Most RAG demos stop at *"it answers questions."* This one answers the next question an
engineer actually asks: **which retrieval strategy is best for this corpus, and how do
you know?** It runs vector, BM25, hybrid and reranked retrieval over a gold dataset,
scores each with hit@k / hit@1 / MRR plus answer accuracy, and surfaces the winner in a
live analytics dashboard.

## 🖼️ Demo

> 📸 *Add a screenshot or GIF of the dashboard here (e.g. `docs/demo.png`).*

## ✨ Features

- **Four retrieval strategies compared side by side** (see below).
- **Real IR metrics** — hit@k, hit@1, MRR, plus keyword-grounded answer accuracy.
- **Chunk-level ground truth** — the key design choice that makes the benchmark meaningful (see note).
- **Live dashboard** — streaming progress bar, comparison bars, per-question rank table, accuracy gauge.
- **Try-a-question panel** — run any single strategy live and inspect the chunks it retrieved.
- **100% local** — Ollama + ChromaDB, no cloud, no keys.

## 🔬 What it compares

| Strategy | How it retrieves |
|---|---|
| **Vector only** | dense embedding similarity (cosine) |
| **BM25** | sparse keyword scoring |
| **Hybrid (RRF)** | Reciprocal Rank Fusion of vector + BM25 |
| **Hybrid + MMR** | hybrid candidates re-ranked for relevance *and* diversity |

## 📏 Metrics

- **hit@k** — did a top-k chunk contain the answer?
- **hit@1** — was the very first chunk the right one?
- **MRR** — mean reciprocal rank of the first correct chunk.
- **Answer accuracy** — generated answers graded against expected keywords.

> **Why chunk-level, not document-level?** On a small, topically-separated corpus every
> strategy finds the right *document* (hit@k = 1.00 for all — a useless benchmark). This
> harness labels each gold question with the exact **answer span** (e.g. `"30 cm"`) and
> only counts a hit when a retrieved chunk actually contains that span. That forces each
> strategy to rank the *one chunk that holds the answer*, which is where vector, BM25 and
> hybrid genuinely diverge. On the sample corpus BM25 edges ahead — the questions are
> keyword-rich and factual — which is itself a legitimate, defensible finding.

## 🛠️ Tech stack

**Python** · **FastAPI** · **Ollama** (`llama3.2:1b`, `nomic-embed-text`) · **ChromaDB** · **rank-bm25** · RRF + MMR · vanilla **HTML/CSS/JS** (no chart libraries)

## 🚀 Quick start

**Prerequisites:** [Python 3.10+](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download).

```bash
# 1. pull the models
ollama pull llama3.2:1b
ollama pull nomic-embed-text

# 2. install
git clone https://github.com/wazir01/evaluated-rag-pipeline.git
cd evaluated-rag-pipeline
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 3. run
python -m uvicorn api:app --port 8003
```

Open **http://localhost:8003** (or double-click **`run.bat`** on Windows). In the
dashboard: **Build index → Run evaluation**, read the comparison bars, per-question
table and accuracy gauge, then use **Try a question** to probe any strategy live.

## 📁 Project structure

| File | Role |
|---|---|
| `rag_engine.py` | Indexing + the four retrieval strategies + answer generation |
| `evaluate.py` | Metric harness (`run_eval` streams progress events) |
| `dataset.json` | 10 gold Q&A pairs, each with an answer **span** + keywords |
| `api.py` | FastAPI backend (status / ingest / evaluate / query) |
| `web/` | Analytics dashboard (vanilla HTML/CSS/JS, no chart libs) |
| `data/` | Sample corpus (handbook, product FAQ, IT onboarding) |

## 📚 Concepts demonstrated

Retrieval evaluation (hit@k, MRR) · hybrid search · Reciprocal Rank Fusion · Maximal
Marginal Relevance reranking · chunk-level ground truth · benchmark design · streaming
dashboards.

## 🔮 Extend it

Drop your own `.md`/`.txt` files in `data/`, add matching rows to `dataset.json`
(question, answer, source, **span**, keywords), rebuild, and re-run. The span is the
only non-obvious field: pick a short, distinctive string that appears in exactly the
chunk that answers the question.

## 🧩 Part of a 4-project local-LLM series

| # | Project | Focus |
|---|---------|-------|
| 1 | [Chat With Your Docs](https://github.com/wazir01/chat-with-your-docs) | RAG over your documents |
| 2 | [Multi-Tool AI Agent](https://github.com/wazir01/multi-tool-ai-agent) | Tool-calling agent |
| 3 | [AI Code Reviewer](https://github.com/wazir01/ai-code-reviewer) | Structured LLM output |
| **4** | **Evaluated RAG Pipeline** (this repo) | **RAG evaluation** |

All four run **100% locally** via Ollama — no API keys, no cloud.
