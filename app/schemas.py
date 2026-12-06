"""The data shapes every module passes around. Written first, before any logic."""

from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    doc: str  # file name
    location: str  # "p. 3" for PDFs, the section heading for DOCX/TXT
    text: str


class Hit(BaseModel):
    chunk: Chunk
    dense_rank: int | None = None  # 1 = best by embeddings
    bm25_rank: int | None = None  # 1 = best by keywords
    fused_score: float = 0.0  # reciprocal rank fusion score
    rerank_score: float = 0.0  # cross-encoder score (higher = more relevant)


class Citation(BaseModel):
    chunk_id: str
    doc: str
    location: str


Status = Literal["ANSWERED", "NOT_FOUND", "PARTIAL", "ERROR"]


class LLMAnswer(BaseModel):
    """What the LLM must return (JSON). Validated before we trust it."""

    answerable: bool
    answer: str = ""
    citations: list[str] = []  # source labels like "S1"


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    session_id: str = "default"
    retrieval_mode: Literal["hybrid", "dense"] = "hybrid"


class QueryResponse(BaseModel):
    query_id: str
    status: Status
    reason: str
    answer: str
    citations: list[Citation]
    hits: list[Hit]
    latency_ms: dict[str, float]


class FeedbackRequest(BaseModel):
    query_id: str
    helpful: bool
    comment: str = ""
