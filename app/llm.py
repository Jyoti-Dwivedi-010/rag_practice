"""Calls any OpenAI-compatible chat endpoint and returns a validated LLMAnswer.

Switching from the local model to a hosted one only needs environment variables:
LLM_PROVIDER (ollama, gemini, openai, custom), LLM_MODEL and that provider's API key."""

from functools import lru_cache

from openai import OpenAI
from pydantic import ValidationError

from app.config import ROOT, settings
from app.schemas import Hit, LLMAnswer


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    base_url, api_key = settings.llm_endpoint()
    if not api_key:
        raise RuntimeError(f"no API key set for LLM_PROVIDER={settings.llm_provider}; add it to .env")
    return OpenAI(base_url=base_url, api_key=api_key, timeout=settings.llm_timeout_s)


def system_prompt() -> str:
    return (ROOT / "prompts" / f"{settings.prompt_version}.txt").read_text(encoding="utf-8")


def label_sources(hits: list[Hit]) -> dict[str, Hit]:
    return {f"S{i}": h for i, h in enumerate(hits, start=1)}


def build_user_message(question: str, label_map: dict[str, Hit]) -> str:
    blocks = [
        f"[{label}] ({h.chunk.doc}, {h.chunk.location})\n<source>\n{h.chunk.text}\n</source>"
        for label, h in label_map.items()
    ]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def generate(question: str, label_map: dict[str, Hit]) -> tuple[LLMAnswer, dict]:
    """Returns (answer, usage). Retries once if the JSON does not match the schema."""
    messages = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": build_user_message(question, label_map)},
    ]
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    extra = {"reasoning_effort": settings.llm_reasoning_effort} if settings.llm_reasoning_effort else {}
    for attempt in range(2):
        resp = _client().chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
            **extra,
        )
        if resp.usage:
            usage["prompt_tokens"] += resp.usage.prompt_tokens
            usage["completion_tokens"] += resp.usage.completion_tokens
        content = resp.choices[0].message.content or ""
        try:
            return LLMAnswer.model_validate_json(content), usage
        except ValidationError:
            if attempt == 1:
                raise
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": "That was not valid. Return only the JSON object."})
    raise RuntimeError("unreachable")


def extractive_answer(label_map: dict[str, Hit]) -> LLMAnswer:
    """No-LLM fallback: quote the best passage. Always grounded, never fluent."""
    label, hit = next(iter(label_map.items()))
    words = hit.chunk.text.split()
    quote = " ".join(words[:70]) + (" ..." if len(words) > 70 else "")
    return LLMAnswer(answerable=True, answer=f'Best matching passage: "{quote}"', citations=[label])
