import json

import httpx
import pytest

from app.llm import AnthropicClient, OllamaClient, OpenAIClient, create_llm_client


def test_openai_client_generates_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["model"] == "gpt-4o-mini"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "422 Unprocessable Entity"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
        )

    client = OpenAIClient(
        model="gpt-4o-mini",
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    res = client.generate("status code?", system="Be concise", temperature=0.0)
    assert res.content == "422 Unprocessable Entity"
    assert res.provider == "openai"
    assert res.input_tokens == 10
    assert res.output_tokens == 4


def test_anthropic_client_generates_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "ant-key"
        return httpx.Response(
            200,
            json={
                "content": [{"text": "Use BaseModel"}],
                "usage": {"input_tokens": 12, "output_tokens": 3},
            },
        )

    client = AnthropicClient(
        model="claude-3-5-haiku-latest",
        api_key="ant-key",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    res = client.generate("request body?")
    assert res.content == "Use BaseModel"
    assert res.provider == "anthropic"


def test_ollama_client_generates_response() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {"content": "Use Depends"},
                "prompt_eval_count": 8,
                "eval_count": 2,
            },
        )

    client = OllamaClient(
        model="llama3.2",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    res = client.generate("dependency injection?")
    assert res.content == "Use Depends"
    assert res.provider == "ollama"


def test_create_llm_client_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        create_llm_client("unknown", "some-model")


def test_openai_client_supports_provider_base_url_and_429_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "groq-secret-key")
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer groq-secret-key"
        if calls < 3:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate limit"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            },
        )

    client = create_llm_client("groq", "openai/gpt-oss-20b")
    assert isinstance(client, OpenAIClient)
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    client.backoff_base = 0.0
    res = client.generate("hi")
    assert calls == 3
    assert res.content == "ok"
    assert res.provider == "groq"


def test_openai_and_ollama_clients_forward_seed_when_provided() -> None:
    openai_bodies: list[dict[str, object]] = []
    ollama_bodies: list[dict[str, object]] = []

    def openai_handler(request: httpx.Request) -> httpx.Response:
        openai_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        ollama_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"message": {"content": "ok"}, "prompt_eval_count": 1, "eval_count": 1},
        )

    oai = OpenAIClient(
        model="gpt-4o-mini",
        api_key="k",
        http_client=httpx.Client(transport=httpx.MockTransport(openai_handler)),
    )
    oai.generate("hi", seed=42)
    oai.generate("hi")
    assert openai_bodies[0]["seed"] == 42
    assert "seed" not in openai_bodies[1]

    oll = OllamaClient(
        model="llama3.2",
        http_client=httpx.Client(transport=httpx.MockTransport(ollama_handler)),
    )
    oll.generate("hi", seed=42)
    oll.generate("hi")
    assert ollama_bodies[0]["options"] == {"temperature": 0.0, "seed": 42}
    assert ollama_bodies[1]["options"] == {"temperature": 0.0}
