"""Unit tests for pluggable embedding and LLM provider abstractions."""

import pytest
import respx

from app.core.config import get_settings
from app.core.exceptions import ConfigurationError
from app.services.providers.base import EmbeddingProvider, LLMProvider
from app.services.providers.cloud_provider import (
    OpenAIEmbeddingProvider,
    OpenAILLMProvider,
)
from app.services.providers.factory import get_embedding_provider, get_llm_provider
from app.services.providers.local_provider import (
    LocalHttpEmbeddingProvider,
    LocalHttpLLMProvider,
)


def test_openai_embedding_provider_initialization() -> None:
    provider = OpenAIEmbeddingProvider(
        api_key="sk-test-key",
        model_name="text-embedding-3-small",
        dimension=1024,
    )
    assert isinstance(provider, EmbeddingProvider)
    assert provider.dimension == 1024
    assert provider.model_name == "text-embedding-3-small"


def test_provider_initialization_missing_key_raises() -> None:
    with pytest.raises(ConfigurationError, match="OpenAI API key"):
        OpenAIEmbeddingProvider(api_key=None)

    with pytest.raises(ConfigurationError, match="OpenAI API key"):
        OpenAILLMProvider(api_key=None)


@pytest.mark.asyncio
async def test_openai_embedding_provider_embed_texts_and_query() -> None:
    provider = OpenAIEmbeddingProvider(
        api_key="sk-test-key",
        model_name="text-embedding-3-small",
        dimension=4,
    )

    mock_vec1 = [0.1, 0.2, 0.3, 0.4]
    mock_vec2 = [0.5, 0.6, 0.7, 0.8]

    with respx.mock(base_url="https://api.openai.com/v1") as respx_mock:
        respx_mock.post("/embeddings").respond(
            status_code=200,
            json={
                "object": "list",
                "data": [
                    {"object": "embedding", "embedding": mock_vec1, "index": 0},
                    {"object": "embedding", "embedding": mock_vec2, "index": 1},
                ],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 10, "total_tokens": 10},
            },
        )

        embeddings = await provider.embed_texts(["First text", "Second text"])
        assert len(embeddings) == 2
        assert embeddings[0] == mock_vec1
        assert embeddings[1] == mock_vec2

        query_res = await provider.embed_query("Search query")
        assert len(query_res) == 4


@pytest.mark.asyncio
async def test_openai_llm_provider_generate_and_stream() -> None:
    provider = OpenAILLMProvider(
        api_key="sk-test-key",
        model_name="gpt-4o-mini",
    )
    assert isinstance(provider, LLMProvider)

    # 1. Non-streaming generate
    with respx.mock(base_url="https://api.openai.com/v1") as respx_mock:
        respx_mock.post("/chat/completions").respond(
            status_code=200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Data Center revenue was $47.5B [1].",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

        response = await provider.generate(
            prompt="What was Data Center revenue?",
            system_prompt="Answer factually.",
        )
        assert "Data Center revenue was $47.5B [1]." in response

    # 2. Streaming generate
    sse_chunks = (
        'data: {"choices":[{"delta":{"content":"Data"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":" Center"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":" revenue"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    with respx.mock(base_url="https://api.openai.com/v1") as respx_mock:
        respx_mock.post("/chat/completions").respond(
            status_code=200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_chunks.encode("utf-8"),
        )

        streamed_parts = []
        async for chunk in provider.generate_stream(prompt="Stream query"):
            streamed_parts.append(chunk)

        assert "".join(streamed_parts) == "Data Center revenue"


def test_local_http_provider_initialization() -> None:
    provider = LocalHttpEmbeddingProvider(
        base_url="http://localhost:11434/v1",
        model_name="nomic-embed-text",
        dimension=768,
    )
    assert provider.dimension == 768

    llm = LocalHttpLLMProvider(
        base_url="http://localhost:11434/v1",
        model_name="mistral",
    )
    assert llm.model_name == "mistral"


def test_factory_creates_expected_providers() -> None:
    openai_embed = get_embedding_provider(
        provider_type="openai",
        api_key="sk-test",
        dimension=1024,
    )
    assert isinstance(openai_embed, OpenAIEmbeddingProvider)

    openai_llm = get_llm_provider(
        provider_type="openai",
        api_key="sk-test",
    )
    assert isinstance(openai_llm, OpenAILLMProvider)

    local_embed = get_embedding_provider(
        provider_type="local",
        base_url="http://localhost:11434/v1",
        dimension=1024,
    )
    assert isinstance(local_embed, LocalHttpEmbeddingProvider)

    local_llm = get_llm_provider(
        provider_type="local",
        base_url="http://localhost:11434/v1",
    )
    assert isinstance(local_llm, LocalHttpLLMProvider)

    with pytest.raises(ConfigurationError, match="Unsupported embedding provider"):
        get_embedding_provider(provider_type="unknown")


def test_local_embedding_provider_respects_settings_model() -> None:
    from app.core.config import get_settings

    settings = get_settings()
    provider = get_embedding_provider(provider_type="local")
    assert provider.model_name == settings.EMBEDDING_MODEL


def test_factory_creates_gemini_providers() -> None:
    settings = get_settings()
    embed = get_embedding_provider(
        provider_type="gemini",
        api_key="gemini-test-key",
        dimension=1024,
    )
    assert embed.model_name == settings.GEMINI_EMBEDDING_MODEL
    assert embed.dimension == 1024

    llm = get_llm_provider(
        provider_type="gemini",
        api_key="gemini-test-key",
    )
    assert llm.model_name == settings.GEMINI_LLM_MODEL


@pytest.mark.asyncio
async def test_gemini_embedding_provider_embed_texts_and_query() -> None:
    from app.services.providers.cloud_provider import GeminiEmbeddingProvider

    provider = GeminiEmbeddingProvider(
        api_key="test-key",
        model_name="gemini-embedding-001",
        dimension=4,
    )
    mock_vec = [0.1, 0.2, 0.3, 0.4]

    with respx.mock(base_url="https://generativelanguage.googleapis.com/v1beta") as respx_mock:
        route = respx_mock.post("/models/gemini-embedding-001:batchEmbedContents").respond(
            status_code=200,
            json={"embeddings": [{"values": mock_vec}]},
        )
        res = await provider.embed_texts(["hello"])
        assert len(res) == 1
        assert res[0] == mock_vec
        assert route.calls.last.request.headers["x-goog-api-key"] == "test-key"

        respx_mock.post("/models/gemini-embedding-001:batchEmbedContents").respond(
            status_code=200,
            json={"embeddings": [{"values": mock_vec}]},
        )
        query_res = await provider.embed_query("hello")
        assert query_res == mock_vec


@pytest.mark.asyncio
async def test_gemini_llm_provider_generate_and_stream() -> None:
    from app.services.providers.cloud_provider import GeminiLLMProvider

    provider = GeminiLLMProvider(
        api_key="test-key",
        model_name="gemini-2.5-flash",
    )

    with respx.mock(base_url="https://generativelanguage.googleapis.com/v1beta") as respx_mock:
        gen_route = respx_mock.post("/models/gemini-2.5-flash:generateContent").respond(
            status_code=200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "Data Center revenue was $47.5B [1]."}]}}
                ]
            },
        )
        resp = await provider.generate(prompt="Question", system_prompt="Answer factually.")
        assert "Data Center revenue was $47.5B" in resp
        assert gen_route.calls.last.request.headers["x-goog-api-key"] == "test-key"

        sse_data = (
            'data: {"candidates": [{"content": {"parts": [{"text": "Data Center"}]}}]}\n\n'
            'data: {"candidates": [{"content": {"parts": [{"text": " revenue"}]}}]}\n\n'
        )
        stream_route = respx_mock.post("/models/gemini-2.5-flash:streamGenerateContent").respond(
            status_code=200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_data.encode("utf-8"),
        )
        stream_tokens = [tok async for tok in provider.generate_stream(prompt="Question")]
        assert "".join(stream_tokens) == "Data Center revenue"
        assert stream_route.calls.last.request.headers["x-goog-api-key"] == "test-key"


@pytest.mark.asyncio
async def test_gemini_provider_retry_and_daily_quota_fail_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    from app.core.exceptions import ProviderError
    from app.services.providers.cloud_provider import (
        GeminiEmbeddingProvider,
        GeminiLLMProvider,
    )

    sleep_mock = AsyncMock()
    monkeypatch.setattr("app.services.providers.cloud_provider.asyncio.sleep", sleep_mock)

    llm = GeminiLLMProvider(
        api_key="test-key",
        model_name="gemini-2.5-flash",
        max_retry_wait_seconds=60.0,
    )
    with respx.mock(base_url="https://generativelanguage.googleapis.com/v1beta") as respx_mock:
        respx_mock.post("/models/gemini-2.5-flash:generateContent").mock(
            side_effect=[
                respx.MockResponse(
                    429,
                    json={
                        "error": {
                            "details": [
                                {
                                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                                    "retryDelay": "4s",
                                }
                            ]
                        }
                    },
                ),
                respx.MockResponse(
                    200,
                    json={"candidates": [{"content": {"parts": [{"text": "Recovered [1]."}]}}]},
                ),
            ]
        )
        res = await llm.generate("hello")
        assert res == "Recovered [1]."
        sleep_mock.assert_awaited_once_with(5.5)

    embed = GeminiEmbeddingProvider(
        api_key="test-key",
        model_name="gemini-embedding-001",
        dimension=4,
        max_retry_wait_seconds=60.0,
    )
    with respx.mock(base_url="https://generativelanguage.googleapis.com/v1beta") as respx_mock:
        respx_mock.post("/models/gemini-embedding-001:batchEmbedContents").respond(
            status_code=429,
            json={
                "error": {
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [
                                {"quotaId": "EmbedContentRequestsPerDayPerProject-FreeTier"}
                            ],
                        },
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "28800s",
                        },
                    ]
                }
            },
        )
        with pytest.raises(ProviderError, match="daily quota exhausted"):
            await embed.embed_query("query text")


@pytest.mark.asyncio
async def test_streaming_skips_empty_choices_frames() -> None:
    sse_chunks = (
        'data: {"choices":[]}\n\n'
        'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
        'data: {"choices":[],"usage":{"total_tokens":12}}\n\n'
        'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    openai_llm = OpenAILLMProvider(api_key="sk-test", model_name="gpt-4o-mini")
    with respx.mock(base_url="https://api.openai.com/v1") as respx_mock:
        respx_mock.post("/chat/completions").respond(
            status_code=200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_chunks.encode("utf-8"),
        )
        parts = [c async for c in openai_llm.generate_stream("hi")]
        assert "".join(parts) == "Hello world"

    local_llm = LocalHttpLLMProvider(base_url="http://localhost:11434/v1", model_name="mistral")
    with respx.mock(base_url="http://localhost:11434/v1") as respx_mock:
        respx_mock.post("/chat/completions").respond(
            status_code=200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_chunks.encode("utf-8"),
        )
        parts = [c async for c in local_llm.generate_stream("hi")]
        assert "".join(parts) == "Hello world"


@pytest.mark.asyncio
async def test_gemini_wraps_http_status_and_transport_errors_in_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    import httpx

    from app.core.exceptions import ProviderError
    from app.services.providers.cloud_provider import GeminiLLMProvider

    monkeypatch.setattr("app.services.providers.cloud_provider.asyncio.sleep", AsyncMock())
    llm = GeminiLLMProvider(api_key="test-key", model_name="gemini-2.5-flash")

    # 1. Non-retriable HTTP 400 in generate()
    with respx.mock(base_url="https://generativelanguage.googleapis.com/v1beta") as respx_mock:
        respx_mock.post("/models/gemini-2.5-flash:generateContent").respond(status_code=400)
        with pytest.raises(ProviderError) as exc_info:
            await llm.generate("bad request")
        assert exc_info.value.provider == "gemini"
        assert exc_info.value.status_code == 400

    # 2. Transport error in generate()
    with respx.mock(base_url="https://generativelanguage.googleapis.com/v1beta") as respx_mock:
        respx_mock.post("/models/gemini-2.5-flash:generateContent").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        with pytest.raises(ProviderError, match="transport error") as exc_info:
            await llm.generate("hello")
        assert exc_info.value.provider == "gemini"
        assert exc_info.value.status_code == 502

    # 3. Exhausted HTTP 500 in generate_stream()
    with respx.mock(base_url="https://generativelanguage.googleapis.com/v1beta") as respx_mock:
        respx_mock.post("/models/gemini-2.5-flash:streamGenerateContent").respond(status_code=500)
        with pytest.raises(ProviderError) as exc_info:
            async for _ in llm.generate_stream("hello"):
                pass
        assert exc_info.value.provider == "gemini"
        assert exc_info.value.status_code == 500

    # 4. Transport timeout in generate_stream()
    with respx.mock(base_url="https://generativelanguage.googleapis.com/v1beta") as respx_mock:
        respx_mock.post("/models/gemini-2.5-flash:streamGenerateContent").mock(
            side_effect=httpx.ReadTimeout("timed out")
        )
        with pytest.raises(ProviderError, match="transport error") as exc_info:
            async for _ in llm.generate_stream("hello"):
                pass
        assert exc_info.value.provider == "gemini"
        assert exc_info.value.status_code == 504


def test_factory_wires_base_urls_and_local_split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.com/v1/")
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://llm-host:11434/v1")
    monkeypatch.delenv("LOCAL_EMBEDDING_BASE_URL", raising=False)
    get_settings.cache_clear()
    try:
        openai_embed = get_embedding_provider(provider_type="openai")
        assert isinstance(openai_embed, OpenAIEmbeddingProvider)
        assert openai_embed.base_url == "https://proxy.example.com/v1"

        openai_llm = get_llm_provider(provider_type="openai")
        assert isinstance(openai_llm, OpenAILLMProvider)
        assert openai_llm.base_url == "https://proxy.example.com/v1"

        # Falls back to LOCAL_LLM_BASE_URL when LOCAL_EMBEDDING_BASE_URL is unset
        local_embed = get_embedding_provider(provider_type="local")
        assert isinstance(local_embed, LocalHttpEmbeddingProvider)
        assert local_embed.base_url == "http://llm-host:11434/v1"

        # Uses dedicated LOCAL_EMBEDDING_BASE_URL when set
        monkeypatch.setenv("LOCAL_EMBEDDING_BASE_URL", "http://embed-host:8080/v1/")
        get_settings.cache_clear()
        local_embed_split = get_embedding_provider(provider_type="local")
        assert isinstance(local_embed_split, LocalHttpEmbeddingProvider)
        assert local_embed_split.base_url == "http://embed-host:8080/v1"

        local_llm = get_llm_provider(provider_type="local")
        assert isinstance(local_llm, LocalHttpLLMProvider)
        assert local_llm.base_url == "http://llm-host:11434/v1"
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_async_rate_pacer_disabled_and_throttled(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock

    from app.services.providers.pacer import AsyncRatePacer

    sleep_mock = AsyncMock()
    monkeypatch.setattr("app.services.providers.pacer.asyncio.sleep", sleep_mock)

    # Disabled by default (rpm=0)
    disabled = AsyncRatePacer(rpm=0)
    await disabled.acquire()
    await disabled.acquire()
    sleep_mock.assert_not_awaited()

    # Enabled: 60 RPM => 1.0s minimum interval
    clock = [100.0]
    monkeypatch.setattr("app.services.providers.pacer.time.monotonic", lambda: clock[0])
    pacer = AsyncRatePacer(rpm=60)
    await pacer.acquire()
    assert sleep_mock.await_count == 0
    clock[0] = 100.2
    await pacer.acquire()
    sleep_mock.assert_awaited_once()
    assert sleep_mock.call_args.args[0] == pytest.approx(0.8, rel=1e-3)


@pytest.mark.asyncio
async def test_fallback_llm_and_embedding_providers() -> None:
    from collections.abc import AsyncGenerator

    from app.core.exceptions import ProviderError
    from app.services.providers.fallback import (
        FallbackEmbeddingProvider,
        FallbackLLMProvider,
    )

    class _StubLLM(LLMProvider):
        def __init__(self, name: str, fail: bool = False, mid_fail: bool = False) -> None:
            super().__init__(model_name=name)
            self.fail = fail
            self.mid_fail = mid_fail

        async def generate(
            self, prompt: str, system_prompt: str | None = None, temperature: float = 0.0
        ) -> str:
            if self.fail:
                raise ProviderError("quota exceeded", provider=self.model_name, status_code=429)
            return f"ok-from-{self.model_name}"

        async def generate_stream(
            self, prompt: str, system_prompt: str | None = None, temperature: float = 0.0
        ) -> AsyncGenerator[str, None]:
            if self.fail:
                raise ProviderError("quota exceeded", provider=self.model_name, status_code=429)
            yield f"chunk-{self.model_name}"
            if self.mid_fail:
                raise ProviderError("dropped", provider=self.model_name, status_code=502)

    class _StubEmbed(EmbeddingProvider):
        def __init__(self, name: str, fail: bool = False) -> None:
            super().__init__(model_name=name, dimension=2)
            self.fail = fail

        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            if self.fail:
                raise ProviderError("rate limit", provider=self.model_name, status_code=429)
            return [[1.0, 2.0] for _ in texts]

        async def embed_query(self, query: str) -> list[float]:
            if self.fail:
                raise ProviderError("rate limit", provider=self.model_name, status_code=429)
            return [1.0, 2.0]

    with pytest.raises(ConfigurationError):
        FallbackLLMProvider([])
    with pytest.raises(ConfigurationError):
        FallbackEmbeddingProvider([])

    fb_llm = FallbackLLMProvider([_StubLLM("primary", fail=True), _StubLLM("backup")])
    assert await fb_llm.generate("hi") == "ok-from-backup"
    streamed = [c async for c in fb_llm.generate_stream("hi")]
    assert streamed == ["chunk-backup"]

    # Mid-stream failure must propagate rather than silently splicing backup output
    mid_fb = FallbackLLMProvider([_StubLLM("primary", mid_fail=True), _StubLLM("backup")])
    with pytest.raises(ProviderError, match="dropped"):
        async for _ in mid_fb.generate_stream("hi"):
            pass

    # All providers fail -> re-raises last ProviderError
    all_fail = FallbackLLMProvider([_StubLLM("p1", fail=True), _StubLLM("p2", fail=True)])
    with pytest.raises(ProviderError, match="quota exceeded"):
        await all_fail.generate("hi")

    fb_embed = FallbackEmbeddingProvider([_StubEmbed("e1", fail=True), _StubEmbed("e2")])
    assert await fb_embed.embed_texts(["a"]) == [[1.0, 2.0]]
    assert await fb_embed.embed_query("a") == [1.0, 2.0]


def test_factory_wires_fallback_and_skips_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.providers.fallback import (
        FallbackEmbeddingProvider,
        FallbackLLMProvider,
    )

    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "openai,gemini")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fb-test")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_FALLBACK_PROVIDERS", "openai,gemini")
    get_settings.cache_clear()
    try:
        llm = get_llm_provider()
        assert isinstance(llm, FallbackLLMProvider)
        assert len(llm.providers) == 2
        assert isinstance(llm.providers[0], LocalHttpLLMProvider)
        assert isinstance(llm.providers[1], OpenAILLMProvider)

        embed = get_embedding_provider()
        assert isinstance(embed, FallbackEmbeddingProvider)
        assert len(embed.providers) == 2
        assert isinstance(embed.providers[0], LocalHttpEmbeddingProvider)
        assert isinstance(embed.providers[1], OpenAIEmbeddingProvider)
    finally:
        get_settings.cache_clear()


def test_local_cuda_embedding_provider_removed() -> None:
    from app.services.providers import local_provider

    assert not hasattr(local_provider, "LocalCudaEmbeddingProvider")
