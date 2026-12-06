"""
Ollama LLM client for local model inference.

Provides async HTTP client for chat completions, summarization,
and RAG question answering via Ollama's API.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)


class OllamaClient:
    """
    Async client for Ollama's local LLM API.

    Supports chat, generate, and streaming endpoints.
    Auto-falls back to alternative models if primary is unavailable.
    """

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.llm.base_url
        self._model = settings.llm.model
        self._temperature = settings.llm.temperature
        self._max_tokens = settings.llm.max_tokens
        self._timeout = settings.llm.timeout_seconds
        self._fallback_models = settings.llm.fallback_models
        self._active_model: str | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Create a new async HTTP client."""
        return httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(self._timeout),
        )

    async def is_available(self) -> bool:
        """Check if Ollama server is running."""
        try:
            async with await self._get_client() as client:
                response = await client.get("/api/tags")
                return response.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> list[str]:
        """List all available models in Ollama."""
        try:
            async with await self._get_client() as client:
                response = await client.get("/api/tags")
                if response.status_code == 200:
                    data = response.json()
                    return [m["name"] for m in data.get("models", [])]
        except Exception as e:
            logger.error(f"Failed to list Ollama models: {e}")
        return []

    async def _resolve_model(self) -> str:
        """Find the first available model from primary + fallbacks."""
        if self._active_model:
            return self._active_model

        available = await self.list_models()
        candidates = [self._model] + self._fallback_models

        for model in candidates:
            # Check exact match or partial match (e.g., "llama3.2:3b" in "llama3.2:3b")
            if any(model in a or a.startswith(model.split(":")[0]) for a in available):
                self._active_model = model
                logger.info(f"Using Ollama model: {model}")
                return model

        # If none found, try the primary anyway (Ollama may auto-pull)
        logger.warning(
            f"No pre-downloaded model found. Trying {self._model}. "
            f"Available: {available}"
        )
        self._active_model = self._model
        return self._model

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """
        Generate a completion from the LLM.

        Args:
            prompt: User prompt.
            system_prompt: Optional system instruction.
            temperature: Override default temperature.
            max_tokens: Override default max tokens.

        Returns:
            Generated text string.
        """
        model = await self._resolve_model()

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature or self._temperature,
                "num_predict": max_tokens or self._max_tokens,
            },
        }

        try:
            async with await self._get_client() as client:
                response = await client.post("/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
                return data.get("message", {}).get("content", "")
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama HTTP error: {e.response.status_code}")
            raise RuntimeError(f"Ollama request failed: {e}")
        except httpx.ConnectError:
            raise RuntimeError(
                "Cannot connect to Ollama. Ensure it's running: ollama serve"
            )
        except httpx.TimeoutException:
            raise RuntimeError("Ollama request timed out (increase timeout_seconds)")

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """
        Stream a completion token-by-token.

        Yields:
            Individual tokens/chunks as they are generated.
        """
        model = await self._resolve_model()

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_tokens,
            },
        }

        async with await self._get_client() as client:
            async with client.stream("POST", "/api/chat", json=payload) as response:
                async for line in response.aiter_lines():
                    if line.strip():
                        import json
                        try:
                            data = json.loads(line)
                            content = data.get("message", {}).get("content", "")
                            if content:
                                yield content
                        except json.JSONDecodeError:
                            continue

    async def health_check(self) -> dict[str, Any]:
        """Get Ollama health status and model info."""
        is_available = await self.is_available()
        models = await self.list_models() if is_available else []

        return {
            "ollama_available": is_available,
            "base_url": self._base_url,
            "configured_model": self._model,
            "active_model": self._active_model,
            "available_models": models,
            "fallback_models": self._fallback_models,
        }
