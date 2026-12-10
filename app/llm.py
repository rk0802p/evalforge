"""Pluggable LLM client interface for OpenAI, Anthropic, and Ollama."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Protocol

import httpx
from pydantic import BaseModel

OPENAI_COMPATIBLE_PROVIDERS: dict[str, tuple[str, str]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "nvidia": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
}


def load_dotenv_if_present(dotenv_path: Path = Path(".env")) -> None:
    """Populate os.environ from a local .env file without overwriting existing vars."""
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


class LLMResponse(BaseModel):
    """Normalized response returned by any LLMClient implementation."""

    content: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str | None = None
    reasoning: str | None = None
    retry_count: int = 0
    backoff_wait_ms: float = 0.0


class LLMClient(Protocol):
    """Unified interface for text generation across LLM providers."""

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Generate a completion for the given prompt."""
        ...


class OpenAIClient:
    """OpenAI-compatible Chat Completions client via HTTPX with 429 backoff."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        provider_name: str = "openai",
        max_retries: int = 8,
        backoff_base: float = 2.0,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        load_dotenv_if_present()
        self.model = model
        self.api_key_env = api_key_env
        self.provider_name = provider_name
        self.api_key = api_key or os.environ.get(api_key_env, "")
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self._client = http_client or httpx.Client(timeout=60.0)

    def _request_with_retry_meta(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int, float]:
        if not self.api_key:
            raise ValueError(f"{self.api_key_env} is required for {self.provider_name}")
        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        retry_count = 0
        backoff_wait_ms = 0.0

        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.request(
                    method,
                    url,
                    headers=headers,
                    json=json_body,
                )
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt < self.max_retries:
                    delay = min(60.0, self.backoff_base * (2**attempt))
                    retry_count += 1
                    backoff_wait_ms += delay * 1000.0
                    time.sleep(delay)
                    continue
                raise
            if response.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                retry_after = response.headers.get("Retry-After")
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.replace(".", "", 1).isdigit()
                    else min(60.0, self.backoff_base * (2**attempt))
                )
                retry_count += 1
                backoff_wait_ms += delay * 1000.0
                time.sleep(delay)
                continue
            response.raise_for_status()
            data: dict[str, Any] = response.json()
            return data, retry_count, round(backoff_wait_ms, 2)
        raise RuntimeError(f"Exhausted retries calling {url}")

    def _request_with_retry(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        data, _, _ = self._request_with_retry_meta(method, path, json_body=json_body)
        return data

    def list_models(self) -> list[dict[str, Any]]:
        """Query the OpenAI-compatible /models endpoint."""
        payload = self._request_with_retry("GET", "/models")
        models = payload.get("data", [])
        return models if isinstance(models, list) else []

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        *,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        effective_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        if effective_max_tokens is not None:
            body["max_tokens"] = effective_max_tokens
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if response_format is not None:
            body["response_format"] = response_format
        if seed is not None:
            body["seed"] = seed

        payload, retry_count, backoff_wait_ms = self._request_with_retry_meta(
            "POST",
            "/chat/completions",
            json_body=body,
        )
        choice = payload["choices"][0]
        message = choice["message"]
        usage = payload.get("usage", {})
        return LLMResponse(
            content=message.get("content") or "",
            model=self.model,
            provider=self.provider_name,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            finish_reason=choice.get("finish_reason"),
            reasoning=message.get("reasoning") or message.get("reasoning_content"),
            retry_count=retry_count,
            backoff_wait_ms=backoff_wait_ms,
        )


class AnthropicClient:
    """Anthropic Messages API client via HTTPX."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        http_client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self._client = http_client or httpx.Client(timeout=30.0)

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for AnthropicClient")
        body: dict[str, object] = {
            "model": self.model,
            "max_tokens": 1024,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            body["system"] = system

        response = self._client.post(
            f"{self.base_url}/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            json=body,
        )
        response.raise_for_status()
        payload = response.json()
        usage = payload.get("usage", {})
        return LLMResponse(
            content=payload["content"][0]["text"],
            model=self.model,
            provider="anthropic",
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
        )


class OllamaClient:
    """Local Ollama chat API client via HTTPX."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        http_client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._client = http_client or httpx.Client(timeout=60.0)

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        *,
        seed: int | None = None,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        options: dict[str, Any] = {"temperature": temperature}
        if seed is not None:
            options["seed"] = seed

        response = self._client.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": options,
            },
        )
        response.raise_for_status()
        payload = response.json()
        return LLMResponse(
            content=payload["message"]["content"],
            model=self.model,
            provider="ollama",
            input_tokens=int(payload.get("prompt_eval_count", 0)),
            output_tokens=int(payload.get("eval_count", 0)),
        )


def create_llm_client(
    provider: str,
    model: str,
    base_url: str | None = None,
    api_key_env: str | None = None,
) -> LLMClient:
    """Instantiate an LLMClient for the requested provider name."""
    if provider in OPENAI_COMPATIBLE_PROVIDERS:
        default_url, default_env = OPENAI_COMPATIBLE_PROVIDERS[provider]
        reasoning_effort = "low" if model.startswith("openai/gpt-oss-") else None
        max_tokens = 1024 if model.startswith("openai/gpt-oss-") else None
        return OpenAIClient(
            model=model,
            base_url=base_url or default_url,
            api_key_env=api_key_env or default_env,
            provider_name=provider,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
    if provider == "anthropic":
        return AnthropicClient(model=model)
    if provider == "ollama":
        return OllamaClient(model=model)
    raise ValueError(f"Unsupported LLM provider: {provider}")
