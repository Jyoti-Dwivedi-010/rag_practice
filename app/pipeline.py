"""The full question-answering flow, with the status rules in one place.

Status rules (an HTTP 200 does not mean the answer is good):
  ERROR      the index is empty
  NOT_FOUND  nothing relevant retrieved (score gate) or the LLM said the sources do not answer it
  PARTIAL    an answer exists but a check failed: invented citation, no citation,
             or the LLM failed and we fell back to quoting the best passage
  ANSWERED   the LLM answered and every citation points to a passage it was shown
"""

import time
import uuid
from datetime import datetime, timezone

from app import events
from app.config import settings
from app.llm import extractive_answer, generate, label_sources
from app.schemas import QueryRequest, QueryResponse
from app.validate import check_citations, evidence_gate

NOT_FOUND_MESSAGE = "I could not find this in the uploaded documents."


def answer_question(req: QueryRequest, retriever, llm=generate) -> QueryResponse:
    query_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    latency = {"retrieval_ms": 0.0, "llm_ms": 0.0, "total_ms": 0.0}
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    hits, citations, answer = [], [], ""

    if len(retriever) == 0:
        status, reason = "ERROR", "index_empty: upload documents first"
    else:
        hits = retriever.search(req.question, mode=req.retrieval_mode)
        latency["retrieval_ms"] = (time.perf_counter() - t0) * 1000
        ok, reason = evidence_gate(hits)
        if not ok:
            status = "NOT_FOUND"
        else:
            label_map = label_sources(hits)
            t1 = time.perf_counter()
            status, reason = "ANSWERED", "ok"
            if settings.llm_mode == "extractive":
                result = extractive_answer(label_map)
                reason = "extractive_mode"
            else:
                try:
                    result, usage = llm(req.question, label_map)
                except Exception as exc:  # the LLM is a dependency that can fail
                    result = extractive_answer(label_map)
                    status, reason = "PARTIAL", f"llm_error_fallback: {type(exc).__name__}"
            latency["llm_ms"] = (time.perf_counter() - t1) * 1000

            if not result.answerable:
                status, reason = "NOT_FOUND", "llm_found_no_support_in_sources"
            else:
                answer = result.answer
                citations, invalid = check_citations(result.citations, label_map)
                if invalid:
                    status, reason = "PARTIAL", f"invented_citations: {invalid}"
                elif not citations:
                    status, reason = "PARTIAL", "no_citations"

    if status == "NOT_FOUND":
        answer = NOT_FOUND_MESSAGE
    latency["total_ms"] = (time.perf_counter() - t0) * 1000
    latency = {k: round(v, 1) for k, v in latency.items()}

    events.log_event(
        {
            "query_id": query_id,
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "session_id": req.session_id,
            "question": req.question,
            "retrieval_mode": req.retrieval_mode,
            "llm_mode": settings.llm_mode,
            "model": settings.llm_model if settings.llm_mode == "llm" else "none",
            "prompt_version": settings.prompt_version,
            "status": status,
            "reason": reason,
            "top_score": max((h.rerank_score for h in hits), default=None),
            "hits_json": [
                {"chunk_id": h.chunk.chunk_id, "doc": h.chunk.doc, "location": h.chunk.location,
                 "rerank": h.rerank_score, "dense_rank": h.dense_rank, "bm25_rank": h.bm25_rank}
                for h in hits
            ],
            "citations_json": [c.model_dump() for c in citations],
            "answer": answer,
            "retrieval_ms": latency["retrieval_ms"],
            "llm_ms": latency["llm_ms"],
            "total_ms": latency["total_ms"],
            **usage,
        }
    )
    return QueryResponse(query_id=query_id, status=status, reason=reason, answer=answer,
                         citations=citations, hits=hits, latency_ms=latency)
