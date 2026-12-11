"""FastAPI backend for the Evaluated RAG dashboard.

Endpoints
  GET  /                -> dashboard (web/index.html)
  GET  /api/status      -> ollama health, models, corpus + dataset size
  POST /api/ingest      -> (re)build the index from data/
  GET  /api/evaluate    -> NDJSON stream of eval progress + final results
  POST /api/query       -> live "try a question": retrieve + answer

Local only: Ollama + ChromaDB. No pandas, no cloud. Port 8003.
"""

import json

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from rag_engine import RAGEngine, STRATEGIES, STRATEGY_LABELS, EMBED_MODEL, CHAT_MODEL
from evaluate import load_dataset, run_eval

app = FastAPI(title="Evaluated RAG")
engine = RAGEngine()


def _models() -> list[str]:
    try:
        data = engine.ollama.list()
        out = []
        for m in data.get("models", []):
            name = m.get("model") or m.get("name")
            if name and "embed" not in name:
                out.append(name)
        return out
    except Exception:
        return []


@app.get("/api/status")
def status():
    ok, err = True, None
    try:
        engine.ollama.list()
    except Exception as e:  # noqa: BLE001
        ok, err = False, str(e)
    try:
        ds = load_dataset()
    except Exception:
        ds = []
    return {
        "ollama": ok,
        "error": err,
        "chat_model": CHAT_MODEL,
        "embed_model": EMBED_MODEL,
        "models": _models(),
        "chunks": engine.count(),
        "sources": engine.sources(),
        "dataset_size": len(ds),
        "strategies": [{"key": k, "label": STRATEGY_LABELS[k]} for k in STRATEGIES],
    }


@app.post("/api/ingest")
def ingest():
    # fresh rebuild: drop and recreate the collection
    try:
        engine.db.delete_collection("docs")
    except Exception:
        pass
    engine.col = engine.db.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
    n = engine.ingest_dir("data")
    return {"chunks": n, "sources": engine.sources()}


@app.get("/api/evaluate")
def evaluate(request: Request, k: int = 4, answers: bool = True,
             answer_strategy: str = "hybrid_mmr", model: str | None = None):
    if engine.count() == 0:
        return JSONResponse({"error": "Index is empty. Click 'Build index' first."}, status_code=400)

    dataset = load_dataset()

    def gen():
        for ev in run_eval(engine, dataset, k=k, run_answers=answers,
                           answer_strategy=answer_strategy, model=model):
            yield json.dumps(ev) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/api/query")
async def query(request: Request):
    body = await request.json()
    q = (body.get("question") or "").strip()
    strategy = body.get("strategy", "hybrid_mmr")
    model = body.get("model")
    k = int(body.get("k", 4))
    if not q:
        return JSONResponse({"error": "empty question"}, status_code=400)
    if strategy not in STRATEGIES:
        strategy = "hybrid_mmr"
    chunks = engine.retrieve(q, strategy=strategy, k=k)
    ans = engine.answer(q, chunks, model=model)
    return {"answer": ans, "strategy": strategy, "label": STRATEGY_LABELS[strategy],
            "chunks": chunks}


@app.get("/")
def index():
    return FileResponse("web/index.html")


app.mount("/", StaticFiles(directory="web"), name="web")
