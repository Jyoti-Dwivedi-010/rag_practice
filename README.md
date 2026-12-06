---
title: RAG Practice
sdk: docker
app_port: 7860
pinned: false
---

# RAG Practice: document Q&A with citations

Ask questions over your own PDF, DOCX, TXT or MD files. Every answer cites the file and
page or section it came from. If the documents don't contain the answer, the app says
"Not found in the documents." Every query is logged and shown on a monitoring dashboard.

## Architecture

```
Streamlit UI (Ask | Documents | Dashboard)
        │ HTTP
FastAPI  /health /ingest /query /feedback /metrics /events
        │
ingest ── PDF pages / DOCX sections / TXT ── chunks (~180 words, 40 overlap) ── embeddings
        │
retrieval ── BM25 (keywords) ─┐
          └─ dense (embeddings)┴─ reciprocal rank fusion ─ cross-encoder rerank ─ top 5
        │
evidence gate ── best rerank score < MIN_RERANK_SCORE ──> NOT_FOUND (LLM not called)
        │
LLM (any OpenAI-compatible endpoint) ── JSON {answerable, answer, citations} ── Pydantic validation
        │
citation check ── cited label not among the retrieved passages ──> PARTIAL
        │
SQLite event log ── dashboard KPIs and per-query drill-down
```

| Status | Meaning |
|---|---|
| ANSWERED | The LLM answered, and every citation points to a passage it was shown |
| NOT_FOUND | Nothing relevant was retrieved, or the LLM said the sources don't answer it |
| PARTIAL | An answer exists but a check failed (invented or missing citation), or the LLM failed and the app quoted the best passage instead |
| ERROR | The index is empty |

An HTTP 200 response does not mean the answer is good. The status field does.

## Model backends

| | GPU server (default here) | No GPU (cloud, CI) |
|---|---|---|
| Embeddings | `BAAI/bge-m3` (sentence-transformers, CUDA, fp16) | `BAAI/bge-small-en-v1.5` (fastembed ONNX) |
| Reranker | `BAAI/bge-reranker-v2-m3` | `Xenova/ms-marco-MiniLM-L-6-v2` |
| LLM | `qwen3.8:27b` in Ollama, thinking off | extractive (quotes the best passage), or a hosted API |

`MODEL_BACKEND=auto` uses the GPU when PyTorch sees CUDA. Reranker scores are scaled to 0–1 on
both backends, so one threshold works for either. Changing backend needs a re-index
(`python -m app.ingest`); the index records which embedder built it and refuses to load with another.

Switch the LLM with environment variables in `.env` (see `.env.example`):
`LLM_PROVIDER=ollama|gemini|openai|custom`, `LLM_MODEL`, and that provider's key.

## Run on the GPU server

```bash
/usr/bin/python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -r requirements-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu124
cp .env.example .env                    # then edit if you use a hosted LLM

# local LLM in Docker on both GPUs (model files on the big disk, owned by you)
docker run -d --name jyoti1-ollama --gpus all --user "$(id -u):$(id -g)" \
  -e HOME=/ollama -e OLLAMA_MODELS=/ollama/models -e OLLAMA_KEEP_ALIVE=30m \
  -p 127.0.0.1:11434:11434 -v /storage/jyoti1/ollama:/ollama --restart unless-stopped ollama/ollama
docker exec jyoti1-ollama ollama pull qwen3.8:27b

mkdir -p data/docs && cp /path/to/your/files/* data/docs/
.venv/bin/python -m app.ingest          # build the index
scripts/serve.sh start                  # API on 8600, UI on 8601 (localhost only)
scripts/serve.sh status | logs | stop
```

### Open it from your laptop (port forwarding)

The app listens only on the server's `127.0.0.1`, so other users of the server can't reach it.

- **VS Code Remote-SSH:** open the **Ports** panel, then **Forward a Port**, and add `8601` (and `8600` for the API docs).
- **Plain SSH:** `ssh -N -L 8601:127.0.0.1:8601 -L 8600:127.0.0.1:8600 <user>@<server>`

Then browse to http://localhost:8601 (UI) and http://localhost:8600/docs (API).

## Evaluate

```bash
.venv/bin/python -m eval.run_eval              # retrieval only: config A (dense) vs B (hybrid)
.venv/bin/python -m eval.run_eval --with-llm   # adds refusal rates from the full pipeline
```

`eval/golden.jsonl` has 16 questions: 12 answerable, each with the file and a phrase the right
passage must contain, and 4 unanswerable. Results from 6 Dec 2026 (GPU backend, 101 chunks):

| Metric | A: dense | B: hybrid + rerank |
|---|---|---|
| hit@5 | 1.00 | 1.00 |
| MRR | 0.79 | 0.92 |
| refused by the score gate alone (4 unanswerable) | 0.25 | 0.25 |
| unanswerable questions that ended NOT_FOUND (with LLM) | 1.00 | 1.00 |
| answerable questions wrongly refused (with LLM) | 0.08 (1 of 12) | 0.00 |
| retrieval p50 | 36–46 ms | 97–111 ms |

Hybrid puts the right passage first more often, at about 60 ms extra per query. It also avoids a
wrong refusal: for "What are the possible release readiness decisions?" dense retrieval's best
passage scored 0.04, under the 0.05 gate, so the app said "not found"; hybrid found a passage
scoring 0.18 and answered. The score gate only stops clearly off-topic questions: near-topic
unanswerable questions (salary, revenue) score 0.16–0.22, higher than one answerable question
(0.18), so no single threshold separates them. qwen3.8's own "not answerable" decision caught all
three. See `docs/FAILED_ATTEMPTS.md`. The golden set is small (16 questions) and AI-written, so
treat these as a smoke test, not a benchmark.

## Tests and lint

```bash
.venv/bin/ruff check .
.venv/bin/python -m pytest -q     # 13 tests, no models or network needed
```

The tests cover chunk overlap, section headings, ID tokenisation, fusion, the evidence gate,
citation checking, every status rule (with a fake LLM and retriever), and the API contract.

## Docker and cloud

The `Dockerfile` builds the CPU variant (no PyTorch, models baked in, extractive answers by default).

```bash
docker build -t rag-practice .
docker run --rm -p 127.0.0.1:7860:7860 rag-practice    # UI on 7860
```

`.github/workflows/ci.yml` runs lint, tests and a Docker build on every push. On `main` it also
deploys to a Hugging Face Space, if the repo has a variable `HF_SPACE` (`owner/space-name`) and a
secret `HF_TOKEN` (a Hugging Face write token). To get real LLM answers in the Space, add Space
secrets `GEMINI_API_KEY`, plus variables `LLM_MODE=llm`, `LLM_PROVIDER=gemini`, `LLM_MODEL=...`,
`LLM_REASONING_EFFORT=` (empty).

## Layout

```
app/        config, schemas, ingest, retrieval, models, llm, validate, pipeline, events, api
ui/         Streamlit app (talks to the API only over HTTP)
prompts/    versioned prompt templates
eval/       golden questions and the A/B evaluation script
tests/      pytest suite
scripts/    serve.sh (server), start.sh (container)
docs/       failed attempts and AI-assistant log
```

`data/` (documents, index, models, logs) is never committed: documents may be confidential.
