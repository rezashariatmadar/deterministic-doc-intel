"""Cloud provider implementations (OpenAI & Gemini) for embeddings and LLMs."""

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from app.core.exceptions import ConfigurationError, ProviderError
from app.services.providers.base import EmbeddingProvider, LLMProvider

logger = logging.getLogger(__name__)


def _extract_gemini_retry_info(
    response: httpx.Response,
    default_delay: float,
) -> tuple[float, bool]:
    """Parse Gemini rate-limit wait duration and daily-quota indicator from HTTP response."""
    retry_sec = default_delay
    is_daily_quota = False

    retry_after = response.headers.get("Retry-After")
    if retry_after:
        with contextlib.suppress(ValueError):
            retry_sec = max(retry_sec, float(retry_after) + 1.0)

    try:
        err_json = response.json()
        err_obj = err_json.get("error", {})
        for detail in err_obj.get("details", []):
            detail_type = detail.get("@type", "")
            if detail_type == "type.googleapis.com/google.rpc.RetryInfo":
                raw_delay = str(detail.get("retryDelay", "")).strip()
                m = re.match(r"^(\d+(?:\.\d+)?)s$", raw_delay)
                if m:
                    retry_sec = float(m.group(1)) + 1.5
            elif detail_type == "type.googleapis.com/google.rpc.QuotaFailure":
                for violation in detail.get("violations", []):
                    quota_id = str(violation.get("quotaId", ""))
                    if "PerDay" in quota_id:
                        is_daily_quota = True
    except Exception:
        pass

    return retry_sec, is_daily_quota


async def _gemini_post_json_with_retry(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
    operation_label: str,
    max_retries: int = 12,
    base_delay: float = 2.0,
    max_retry_wait_seconds: float = 120.0,
) -> dict[str, Any]:
    """Execute Gemini REST POST with RetryInfo-aware backoff and fail-fast daily quota checks."""
    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                return dict(response.json())
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                fallback_delay = min(60.0, base_delay * (2**attempt))
                retry_sec, is_daily_quota = _extract_gemini_retry_info(
                    exc.response,
                    fallback_delay,
                )
                if is_daily_quota and retry_sec > max_retry_wait_seconds:
                    raise ProviderError(
                        message=(
                            f"Gemini daily quota exhausted for {operation_label} "
                            f"(reset in ~{int(retry_sec)}s)."
                        ),
                        provider="gemini",
                        status_code=429,
                        details={"retry_delay_seconds": round(retry_sec, 1)},
                    ) from exc
                if retry_sec > max_retry_wait_seconds:
                    raise ProviderError(
                        message=(
                            f"Gemini rate limit delay ({retry_sec:.1f}s) exceeds "
                            f"max_retry_wait_seconds={max_retry_wait_seconds:.1f}s "
                            f"for {operation_label}."
                        ),
                        provider="gemini",
                        status_code=429,
                        details={"retry_delay_seconds": round(retry_sec, 1)},
                    ) from exc
                logger.warning(
                    "Gemini %s HTTP %d. Waiting %.1fs (attempt %d/%d)...",
                    operation_label,
                    status,
                    retry_sec,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(retry_sec)
                continue
            raise ProviderError(
                message=f"Gemini {operation_label} failed with HTTP {status}.",
                provider="gemini",
                status_code=status,
                details={"operation": operation_label},
            ) from exc
        except httpx.RequestError as exc:
            status_code = 504 if isinstance(exc, httpx.TimeoutException) else 502
            raise ProviderError(
                message=f"Gemini {operation_label} transport error: {exc}",
                provider="gemini",
                status_code=status_code,
                details={"operation": operation_label},
            ) from exc
    return {}


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI embeddings client supporting text-embedding-3 models."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "text-embedding-3-small",
        dimension: int = 1536,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ConfigurationError("OpenAI API key must be provided via settings or argument.")
        super().__init__(model_name=model_name, dimension=dimension)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        payload: dict[str, object] = {
            "model": self.model_name,
            "input": texts,
        }
        # text-embedding-3 supports dimension shortening
        if "text-embedding-3" in self.model_name and self.dimension:
            payload["dimensions"] = self.dimension

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        # Sort results by index to ensure order matches input
        sorted_data = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in sorted_data]

    async def embed_query(self, query: str) -> list[float]:
        results = await self.embed_texts([query])
        return results[0]


class OpenAILLMProvider(LLMProvider):
    """OpenAI chat completions provider supporting standard and streaming generation."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ConfigurationError("OpenAI API key must be provided via settings or argument.")
        super().__init__(model_name=model_name)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _build_messages(self, prompt: str, system_prompt: str | None) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        messages = self._build_messages(prompt, system_prompt)
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        content = data["choices"][0]["message"]["content"]
        return content or ""

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        messages = self._build_messages(prompt, system_prompt)
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with (
            httpx.AsyncClient(timeout=self.timeout) as client,
            client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            ) as response,
        ):
            response.raise_for_status()
            async for line in response.aiter_lines():
                clean_line = line.strip()
                if not clean_line or clean_line.startswith(":"):
                    continue
                if clean_line.startswith("data: "):
                    data_part = clean_line[6:].strip()
                    if data_part == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(data_part)
                        choices = chunk_data.get("choices")
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {})
                        delta_content = delta.get("content")
                        if delta_content:
                            yield delta_content
                    except json.JSONDecodeError:
                        continue


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini embeddings client supporting gemini-embedding models."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "gemini-embedding-001",
        dimension: int = 1024,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 30.0,
        max_retry_wait_seconds: float = 120.0,
    ) -> None:
        if not api_key:
            raise ConfigurationError("Gemini API key must be provided via settings or argument.")
        super().__init__(model_name=model_name, dimension=dimension)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retry_wait_seconds = max_retry_wait_seconds

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        clean_model = self.model_name.removeprefix("models/")
        requests = [
            {
                "model": f"models/{clean_model}",
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": self.dimension,
            }
            for t in texts
        ]

        url = f"{self.base_url}/models/{clean_model}:batchEmbedContents"
        headers = {"x-goog-api-key": self.api_key}

        data = await _gemini_post_json_with_retry(
            url=url,
            headers=headers,
            payload={"requests": requests},
            timeout=self.timeout,
            operation_label=f"{clean_model}:batchEmbedContents",
            max_retries=25,
            base_delay=15.0,
            max_retry_wait_seconds=self.max_retry_wait_seconds,
        )
        if len(texts) > 1:
            logger.info("Embedded batch of %d chunks with %s", len(texts), clean_model)
            await asyncio.sleep(0.2)
        return [item["values"] for item in data.get("embeddings", [])]

    async def embed_query(self, query: str) -> list[float]:
        results = await self.embed_texts([query])
        return results[0]


class GeminiLLMProvider(LLMProvider):
    """Google Gemini LLM client supporting gemini models with streaming."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 60.0,
        max_retry_wait_seconds: float = 120.0,
    ) -> None:
        if not api_key:
            raise ConfigurationError("Gemini API key must be provided via settings or argument.")
        super().__init__(model_name=model_name)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retry_wait_seconds = max_retry_wait_seconds

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        clean_model = self.model_name.removeprefix("models/")
        url = f"{self.base_url}/models/{clean_model}:generateContent"
        headers = {"x-goog-api-key": self.api_key}

        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        data = await _gemini_post_json_with_retry(
            url=url,
            headers=headers,
            payload=payload,
            timeout=self.timeout,
            operation_label=f"{clean_model}:generateContent",
            max_retries=10,
            base_delay=4.0,
            max_retry_wait_seconds=self.max_retry_wait_seconds,
        )

        candidates = data.get("candidates", [])
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts)

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        clean_model = self.model_name.removeprefix("models/")
        url = f"{self.base_url}/models/{clean_model}:streamGenerateContent"
        headers = {"x-goog-api-key": self.api_key}
        params = {"alt": "sse"}

        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        max_retries = 4
        for attempt in range(max_retries):
            try:
                async with (
                    httpx.AsyncClient(timeout=self.timeout) as client,
                    client.stream(
                        "POST",
                        url,
                        headers=headers,
                        params=params,
                        json=payload,
                    ) as response,
                ):
                    if response.status_code in (429, 500, 502, 503, 504):
                        await response.aread()
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        clean_line = line.strip()
                        if not clean_line or clean_line.startswith(":"):
                            continue
                        if clean_line.startswith("data: "):
                            data_part = clean_line[6:].strip()
                            try:
                                chunk_data = json.loads(data_part)
                                candidates = chunk_data.get("candidates", [])
                                if candidates:
                                    parts = candidates[0].get("content", {}).get("parts", [])
                                    for p in parts:
                                        text_piece = p.get("text")
                                        if text_piece:
                                            yield text_piece
                            except json.JSONDecodeError:
                                continue
                    return
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    retry_sec, is_daily_quota = _extract_gemini_retry_info(
                        exc.response,
                        min(60.0, 2.0 * (2**attempt)),
                    )
                    if is_daily_quota or retry_sec > self.max_retry_wait_seconds:
                        raise ProviderError(
                            message=f"Gemini stream rate limit exceeded ({retry_sec:.0f}s wait).",
                            provider="gemini",
                            status_code=429,
                            details={"retry_delay_seconds": round(retry_sec, 1)},
                        ) from exc
                    await asyncio.sleep(retry_sec)
                    continue
                raise ProviderError(
                    message=f"Gemini stream failed with HTTP {status}.",
                    provider="gemini",
                    status_code=status,
                    details={"model": clean_model},
                ) from exc
            except httpx.RequestError as exc:
                status_code = 504 if isinstance(exc, httpx.TimeoutException) else 502
                raise ProviderError(
                    message=f"Gemini stream transport error: {exc}",
                    provider="gemini",
                    status_code=status_code,
                    details={"model": clean_model},
                ) from exc
