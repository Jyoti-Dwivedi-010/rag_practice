"""All settings in one place. Every field can be overridden by an environment
variable of the same name in capitals (LLM_PROVIDER, TOP_K, ...) or by a .env file."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

LLM_PROVIDERS = {
    "ollama": "http://127.0.0.1:11434/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openai": "https://api.openai.com/v1",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # where things live
    docs_dir: Path = ROOT / "data" / "docs"
    index_dir: Path = ROOT / "data" / "index"
    events_db: Path = ROOT / "data" / "events.sqlite"
    model_cache_dir: Path = ROOT / "data" / "models"

    # embeddings and reranking
    #   auto = GPU models via PyTorch when CUDA is available, otherwise small CPU (ONNX) models
    model_backend: str = "auto"  # "auto", "gpu" or "cpu"
    device: str = "cuda:1"  # which GPU the embedder and reranker use
    gpu_embed_model: str = "BAAI/bge-m3"
    gpu_rerank_model: str = "BAAI/bge-reranker-v2-m3"
    cpu_embed_model: str = "BAAI/bge-small-en-v1.5"
    cpu_rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # retrieval
    chunk_words: int = 180
    chunk_overlap: int = 40
    candidates: int = 20  # how many each retriever returns before fusion
    top_k: int = 5  # how many passages reach the LLM
    min_rerank_score: float = 0.05  # reranker relevance is 0..1; below this we answer "not found"

    # generation: any OpenAI-compatible endpoint
    llm_mode: str = "llm"  # "llm" or "extractive" (no LLM: quote the best passage)
    llm_provider: str = "ollama"  # "ollama", "gemini", "openai" or "custom"
    llm_model: str = "qwen3.8:27b"
    llm_base_url: str = ""  # only needed for provider "custom"
    llm_api_key: str = ""  # only needed for provider "custom"
    gemini_api_key: str = ""
    openai_api_key: str = ""
    llm_reasoning_effort: str = "none"  # "none" turns off thinking (faster); "" = model default
    llm_timeout_s: float = 120.0
    prompt_version: str = "answer_v1"

    # upload limits
    max_upload_mb: int = 25

    def llm_endpoint(self) -> tuple[str, str]:
        if self.llm_provider == "custom":
            return self.llm_base_url, self.llm_api_key
        keys = {"ollama": "ollama", "gemini": self.gemini_api_key, "openai": self.openai_api_key}
        if self.llm_provider not in LLM_PROVIDERS:
            raise ValueError(f"unknown LLM_PROVIDER {self.llm_provider!r}")
        return LLM_PROVIDERS[self.llm_provider], keys[self.llm_provider]


settings = Settings()
