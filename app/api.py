"""FastAPI service. Interactive docs at /docs once it is running."""

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile

from app import events, models
from app.config import settings
from app.ingest import SUPPORTED, build_index
from app.pipeline import answer_question
from app.retrieval import Retriever
from app.schemas import FeedbackRequest, QueryRequest, QueryResponse

_state: dict = {"retriever": None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load the index and models once at startup so the first user query is not slow.
    retriever = get_retriever()
    if len(retriever):
        retriever.search("warm up")
    yield


app = FastAPI(title="RAG Practice", version="0.1.0", lifespan=lifespan)


def get_retriever() -> Retriever:
    if _state["retriever"] is None:
        _state["retriever"] = Retriever.load()
    return _state["retriever"]


@app.get("/health")
def health(retriever: Retriever = Depends(get_retriever)):
    return {"status": "ok", "chunks": len(retriever), "llm_mode": settings.llm_mode,
            "llm_provider": settings.llm_provider, "model": settings.llm_model, **models.describe()}


@app.post("/ingest")
def ingest(files: list[UploadFile] = File(...)):
    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    saved, rejected = [], {}
    for f in files:
        name = (f.filename or "upload").replace("/", "_").replace("\\", "_")
        suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
        data = f.file.read()
        if suffix not in SUPPORTED:
            rejected[name] = f"unsupported type {suffix or '(none)'}; allowed: {sorted(SUPPORTED)}"
        elif len(data) > settings.max_upload_mb * 1024 * 1024:
            rejected[name] = f"larger than {settings.max_upload_mb} MB"
        elif not data:
            rejected[name] = "empty file"
        else:
            (settings.docs_dir / name).write_bytes(data)
            saved.append(name)
    stats = build_index()
    _state["retriever"] = Retriever.load()
    return {"saved": saved, "rejected": rejected, **stats}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, retriever: Retriever = Depends(get_retriever)):
    return answer_question(req, retriever)


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    if not events.add_feedback(req.query_id, req.helpful, req.comment):
        raise HTTPException(status_code=404, detail="unknown query_id")
    return {"ok": True}


@app.get("/metrics")
def metrics():
    return events.metrics()


@app.get("/events")
def recent_events(limit: int = 50):
    return events.recent(min(limit, 500))
