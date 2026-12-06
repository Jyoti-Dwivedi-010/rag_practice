"""Deterministic checks. The LLM drafts the answer; this code decides whether to trust it."""

from app.config import settings
from app.schemas import Citation, Hit


def evidence_gate(hits: list[Hit]) -> tuple[bool, str]:
    """Refuse before calling the LLM when nothing relevant was retrieved."""
    if not hits:
        return False, "no_passages_retrieved"
    top = max(h.rerank_score for h in hits)
    if top < settings.min_rerank_score:
        return False, f"top_rerank_score {top:.2f} below threshold {settings.min_rerank_score}"
    return True, "ok"


def check_citations(labels: list[str], label_map: dict[str, Hit]) -> tuple[list[Citation], list[str]]:
    """Split the LLM's cited labels into real ones (they were shown to it) and invented ones."""
    valid, invalid = [], []
    for label in dict.fromkeys(labels):  # keeps order, drops repeats
        hit = label_map.get(label)
        if hit is None:
            invalid.append(label)
        else:
            c = hit.chunk
            valid.append(Citation(chunk_id=c.chunk_id, doc=c.doc, location=c.location))
    return valid, invalid
