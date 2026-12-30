"""Structured LLM calls over any OpenAI-compatible endpoint, with retries and model fallbacks."""

from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel

from agent.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_FALLBACK_MODELS,
    LLM_MAX_RETRIES,
    LLM_MODEL,
    LLM_TIMEOUT_S,
)

T = TypeVar("T", bound=BaseModel)


class LLM(Protocol):
    def structured(self, schema: type[T], system: str, user: str) -> T:
        """Ask the model and get back an instance of schema (validated by Pydantic)."""
        ...


class OpenAICompatibleLLM:
    """Gemini, Groq, OpenAI or Ollama through LangChain's ChatOpenAI.

    Each call retries transient errors (LLM_MAX_RETRIES), then falls back to the next model in
    LLM_FALLBACK_MODELS, e.g. when the main model answers 503 "high demand".
    """

    def __init__(
        self,
        model: str = LLM_MODEL,
        fallbacks: list[str] | None = None,
        base_url: str = LLM_BASE_URL,
        api_key: str = LLM_API_KEY,
    ):
        self.model = model
        self.fallbacks = LLM_FALLBACK_MODELS if fallbacks is None else fallbacks
        self.base_url = base_url
        self.api_key = api_key or "not-set"  # Ollama needs none; others fail with a clear 401
        self._runnables: dict[type[BaseModel], object] = {}

    def _chat(self, model: str):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            base_url=self.base_url,
            api_key=self.api_key,
            temperature=0,
            timeout=LLM_TIMEOUT_S,
            max_retries=LLM_MAX_RETRIES,
        )

    def _runnable(self, schema: type[BaseModel]):
        if schema not in self._runnables:
            models = [self.model, *self.fallbacks]
            chains = [
                self._chat(m).with_structured_output(schema, method="json_schema") for m in models
            ]
            self._runnables[schema] = (
                chains[0].with_fallbacks(chains[1:]) if chains[1:] else chains[0]
            )
        return self._runnables[schema]

    def structured(self, schema: type[T], system: str, user: str) -> T:
        result = self._runnable(schema).invoke([("system", system), ("user", user)])
        if not isinstance(result, schema):  # some providers return a dict
            result = schema.model_validate(result)
        return result
