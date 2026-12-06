"""Compare config A (dense) and config B (hybrid + rerank) on the same questions.

Retrieval only (fast, no LLM):     python -m eval.run_eval
Full pipeline including the LLM:   python -m eval.run_eval --with-llm

Metrics
  hit@k            answerable questions whose expected passage is in the top k
  mrr              mean of 1/rank of the first correct passage (1.0 = always first)
  gate_refusal     unanswerable questions stopped by the score threshold alone
  final_refusal    unanswerable questions that ended NOT_FOUND (needs --with-llm)
  false_refusal    answerable questions that ended NOT_FOUND (needs --with-llm)
"""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from app.config import settings
from app.pipeline import answer_question
from app.retrieval import Retriever
from app.schemas import QueryRequest
from app.validate import evidence_gate

HERE = Path(__file__).parent


def is_correct(hit, q) -> bool:
    return q["expected_doc"].lower() in hit.chunk.doc.lower() and q["must_contain"].lower() in hit.chunk.text.lower()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-llm", action="store_true")
    args = parser.parse_args()

    questions = [json.loads(ln) for ln in (HERE / "golden.jsonl").read_text().splitlines() if ln.strip()]
    retriever = Retriever.load()
    if len(retriever) == 0:
        raise SystemExit("Index is empty. Run: python -m app.ingest")
    retriever.search("warm up the models")  # so the first timing is fair

    rows, summary = [], {}
    for mode in ("dense", "hybrid"):
        ranks, gate_refused, final_status, times = [], [], [], []
        for q in questions:
            t0 = time.perf_counter()
            hits = retriever.search(q["question"], mode=mode)
            times.append((time.perf_counter() - t0) * 1000)
            rank = next((i for i, h in enumerate(hits, start=1) if q["answerable"] and is_correct(h, q)), None)
            passed, _ = evidence_gate(hits)
            status = ""
            if args.with_llm:
                status = answer_question(QueryRequest(question=q["question"], session_id="eval",
                                                      retrieval_mode=mode), retriever).status
            if q["answerable"]:
                ranks.append(rank)
            else:
                gate_refused.append(not passed)
            final_status.append((q["answerable"], status))
            rows.append({"mode": mode, "id": q["id"], "answerable": q["answerable"], "rank": rank,
                         "top_score": round(max(h.rerank_score for h in hits), 2), "gate_passed": passed,
                         "status": status, "question": q["question"]})

        answerable_status = [s for a, s in final_status if a]
        unanswerable_status = [s for a, s in final_status if not a]
        summary[mode] = {
            f"hit@{settings.top_k}": round(sum(r is not None for r in ranks) / len(ranks), 2),
            "mrr": round(sum(1 / r for r in ranks if r) / len(ranks), 2),
            "gate_refusal": round(sum(gate_refused) / len(gate_refused), 2),
            "final_refusal": round(sum(s == "NOT_FOUND" for s in unanswerable_status) / len(unanswerable_status), 2)
            if args.with_llm else "-",
            "false_refusal": round(sum(s == "NOT_FOUND" for s in answerable_status) / len(answerable_status), 2)
            if args.with_llm else "-",
            "retrieval_p50_ms": round(statistics.median(times), 1),
        }

    with open(HERE / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    metrics = list(summary["dense"].keys())
    print(f"{'metric':<18}{'A: dense':>12}{'B: hybrid':>12}")
    for m in metrics:
        print(f"{m:<18}{summary['dense'][m]!s:>12}{summary['hybrid'][m]!s:>12}")
    print(f"\nPer-question rows (with top reranker scores, for tuning the threshold): {HERE / 'results.csv'}")


if __name__ == "__main__":
    main()
