"""Embedding and reranking behind one small interface, with two backends:

  gpu: sentence-transformers on CUDA (bge-m3 + bge-reranker-v2-m3), used on the server
  cpu: fastembed ONNX models (bge-small + MiniLM reranker), used where there is no GPU
       (free cloud hosting, CI), so the Docker image needs no PyTorch

Both backends return reranker scores between 0 and 1, so one threshold works for either.
"""

from functools import lru_cache

import numpy as np

from app.config import settings


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@lru_cache(maxsize=1)
def backend() -> str:
    if settings.model_backend in ("gpu", "cpu"):
        return settings.model_backend
    try:
        import torch

        return "gpu" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def embed_model_name() -> str:
    return settings.gpu_embed_model if backend() == "gpu" else settings.cpu_embed_model


def rerank_model_name() -> str:
    return settings.gpu_rerank_model if backend() == "gpu" else settings.cpu_rerank_model


@lru_cache(maxsize=1)
def _embedder():
    if backend() == "gpu":
        import torch
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(embed_model_name(), device=settings.device,
                                   model_kwargs={"torch_dtype": torch.float16})
    from fastembed import TextEmbedding

    return TextEmbedding(embed_model_name(), cache_dir=str(settings.model_cache_dir))


@lru_cache(maxsize=1)
def _reranker():
    if backend() == "gpu":
        import torch
        from sentence_transformers import CrossEncoder

        return CrossEncoder(rerank_model_name(), device=settings.device,
                            model_kwargs={"torch_dtype": torch.float16},
                            activation_fn=torch.nn.Sigmoid())
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(rerank_model_name(), cache_dir=str(settings.model_cache_dir))


def embed_passages(texts: list[str]) -> np.ndarray:
    model = _embedder()
    if backend() == "gpu":
        vecs = model.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    else:
        vecs = np.array(list(model.passage_embed(texts)))
    return np.asarray(vecs, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    model = _embedder()
    if backend() == "gpu":
        vec = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    else:
        vec = next(iter(model.query_embed([text])))
    return np.asarray(vec, dtype=np.float32)


def rerank(query: str, passages: list[str]) -> list[float]:
    if not passages:
        return []
    model = _reranker()
    if backend() == "gpu":
        scores = model.predict([(query, p) for p in passages], batch_size=32, convert_to_numpy=True)
    else:
        scores = _sigmoid(np.array(list(model.rerank(query, passages)), dtype=np.float32))
    return [float(s) for s in scores]


def describe() -> dict:
    return {"backend": backend(), "embed_model": embed_model_name(), "rerank_model": rerank_model_name()}
