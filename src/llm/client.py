"""Model-agnostic client for any OpenAI-compatible endpoint.

Works with local Ollama (http://localhost:11434/v1) and cloud providers configured via
LLM_PROVIDER / LLM_BASE_URL / LLM_API_KEY / CHAT_MODEL / EMBED_MODEL in .env.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import httpx
from openai import OpenAI

from src.config import Settings, get_settings


@dataclass
class UsageStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMClient:
    def __init__(self, settings: Settings | None = None, openai_client: OpenAI | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = openai_client or OpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key,
            timeout=self.settings.llm_timeout_seconds,
        )
        self.usage = UsageStats()

    @property
    def chat_model(self) -> str:
        return self.settings.chat_model

    @property
    def embed_model(self) -> str:
        return self.settings.embed_model

    def _record(self, response, started_ms: float) -> None:
        self.usage.calls += 1
        self.usage.latencies_ms.append((time.perf_counter() * 1000) - started_ms)
        usage = getattr(response, "usage", None)
        if usage is not None:
            # Embedding responses report prompt tokens only; chat responses report both.
            self.usage.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.usage.completion_tokens += getattr(usage, "completion_tokens", 0) or 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        started = time.perf_counter() * 1000
        response = self.client.embeddings.create(model=self.embed_model, input=texts)
        self._record(response, started)
        vectors = [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
        dim = self.settings.embed_dim
        for vec in vectors:
            if len(vec) != dim:
                raise ValueError(f"embedding dimension {len(vec)} != configured {dim}")
        return vectors

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def chat(self, system: str, user: str, json_mode: bool = False, temperature: float = 0.0) -> str:
        # max_tokens stops runaway generation (seen with small models in JSON mode).
        started = time.perf_counter() * 1000
        kwargs: dict = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(
            model=self.chat_model,
            temperature=temperature,
            max_tokens=self.settings.llm_max_output_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **kwargs,
        )
        self._record(response, started)
        return response.choices[0].message.content or ""

    def health(self) -> tuple[bool, str]:
        """Check that the model endpoint answers. Returns (ok, detail)."""
        url = self.settings.llm_base_url.rstrip("/") + "/models"
        try:
            resp = httpx.get(url, headers={"Authorization": f"Bearer {self.settings.llm_api_key}"}, timeout=5)
        except httpx.HTTPError as exc:
            return False, f"unreachable: {type(exc).__name__}"
        if resp.status_code >= 400:
            return False, f"HTTP {resp.status_code}"
        return True, "ok"
