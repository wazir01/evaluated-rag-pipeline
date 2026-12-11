"""Evaluation harness.

Retrieval metrics (per strategy):
  - hit@k : fraction of questions whose gold *answer span* appears in a top-k chunk
  - MRR   : mean reciprocal rank of the first chunk that contains the gold span

Relevance is judged at the CHUNK level: a retrieved chunk is only "correct" if
its text actually contains the labelled answer span (e.g. "30 cm"). Judging at
the document level is trivial on a small, topically-separated corpus (every
strategy scores 1.0); the span test forces the strategy to rank the one chunk
that holds the answer, which is where vector / BM25 / hybrid genuinely differ.

Answer metric (optional, one strategy):
  - accuracy : fraction of generated answers that contain an expected keyword

run_eval() is a generator yielding progress events so the dashboard can show a
live progress bar.
"""

import json
from pathlib import Path

from rag_engine import RAGEngine, STRATEGIES, STRATEGY_LABELS


def load_dataset(path: str = "dataset.json") -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _mean(xs) -> float:
    return round(sum(xs) / len(xs), 3) if xs else 0.0


def run_eval(engine: RAGEngine, dataset: list[dict], k: int = 4,
             run_answers: bool = False, answer_strategy: str = "hybrid_mmr",
             model: str | None = None):
    total_steps = len(STRATEGIES) * len(dataset) + (len(dataset) if run_answers else 0)
    step = 0
    yield {"type": "start", "total": total_steps, "strategies": STRATEGIES, "k": k}

    # ---- retrieval evaluation ----
    retrieval = {}
    for strat in STRATEGIES:
        hits, hits1, rrs, per_q = [], [], [], []
        for item in dataset:
            chunks = engine.retrieve(item["question"], strategy=strat, k=k)
            span = item["span"].lower()
            rank = 0
            for i, c in enumerate(chunks, start=1):
                if span in c["text"].lower():
                    rank = i
                    break
            hits.append(1 if rank else 0)
            hits1.append(1 if rank == 1 else 0)
            rrs.append(1.0 / rank if rank else 0.0)
            per_q.append({"question": item["question"], "rank": rank, "hit": bool(rank)})
            step += 1
            yield {"type": "progress", "phase": "retrieval", "strategy": strat,
                   "label": STRATEGY_LABELS[strat], "step": step, "total": total_steps}
        retrieval[strat] = {
            "label": STRATEGY_LABELS[strat],
            "hit_rate": _mean(hits),
            "hit1": _mean(hits1),
            "mrr": _mean(rrs),
            "per_q": per_q,
        }

    # winner = best by (hit_rate, then mrr)
    winner = max(retrieval, key=lambda s: (retrieval[s]["hit_rate"], retrieval[s]["mrr"]))
    yield {"type": "retrieval_done", "retrieval": retrieval, "winner": winner,
           "winner_label": STRATEGY_LABELS[winner]}

    # ---- answer-quality evaluation (optional) ----
    answers = None
    if run_answers:
        rows, correct = [], []
        for item in dataset:
            chunks = engine.retrieve(item["question"], strategy=answer_strategy, k=k)
            ans = engine.answer(item["question"], chunks, model=model)
            ok = any(str(kw).lower() in ans.lower() for kw in item.get("keywords", []))
            correct.append(1 if ok else 0)
            rows.append({"question": item["question"], "expected": item["answer"],
                         "answer": ans, "correct": ok})
            step += 1
            yield {"type": "progress", "phase": "answers", "strategy": answer_strategy,
                   "label": STRATEGY_LABELS[answer_strategy], "step": step, "total": total_steps}
        answers = {"strategy": answer_strategy, "label": STRATEGY_LABELS[answer_strategy],
                   "accuracy": _mean(correct), "rows": rows}
        yield {"type": "answers_done", "answers": answers}

    yield {"type": "done", "retrieval": retrieval, "winner": winner,
           "winner_label": STRATEGY_LABELS[winner], "answers": answers}
