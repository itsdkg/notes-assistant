"""Model clients. Local Ollama by default; an optional cloud chat model when explicitly enabled."""

from __future__ import annotations

import os
from typing import Protocol

import httpx
import numpy as np

from .config import Settings


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class ChatModel(Protocol):
    name: str

    def complete(self, system: str, prompt: str, *, max_tokens: int = 700) -> str: ...


class LLMUnavailable(RuntimeError):
    """Raised when the model server cannot be reached."""


class OllamaEmbedder:
    """nomic-embed-text expects task prefixes; other models get the raw text."""

    def __init__(self, base_url: str, model: str, timeout: float = 120.0, batch: int = 32):
        self.base_url = base_url.rstrip("/")
        self.name = model
        self.batch = batch
        self._client = httpx.Client(timeout=timeout)
        self._prefix = "nomic" in model

    def _embed(self, inputs: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for i in range(0, len(inputs), self.batch):
            part = inputs[i : i + self.batch]
            try:
                resp = self._client.post(
                    f"{self.base_url}/api/embed", json={"model": self.name, "input": part}
                )
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise LLMUnavailable(f"Ollama embed failed at {self.base_url}: {exc}") from exc
            out.extend(np.asarray(v, dtype=np.float32) for v in resp.json()["embeddings"])
        return out

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        pre = "search_document: " if self._prefix else ""
        return self._embed([pre + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        pre = "search_query: " if self._prefix else ""
        return self._embed([pre + text])[0]


class OllamaChat:
    def __init__(self, base_url: str, model: str, timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.name = model
        self._client = httpx.Client(timeout=timeout)

    def complete(self, system: str, prompt: str, *, max_tokens: int = 700) -> str:
        body = {
            "model": self.name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": max_tokens, "num_ctx": 8192},
        }
        try:
            resp = self._client.post(f"{self.base_url}/api/chat", json=body)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"Ollama chat failed at {self.base_url}: {exc}") from exc
        return str(resp.json()["message"]["content"]).strip()


class AnthropicChat:
    """Optional cloud model. Used only when NOTES_LLM_PROVIDER=anthropic and a key is set."""

    def __init__(self, model: str, api_key: str, timeout: float = 120.0):
        self.name = model
        self._key = api_key
        self._client = httpx.Client(timeout=timeout)

    def complete(self, system: str, prompt: str, *, max_tokens: int = 700) -> str:
        try:
            resp = self._client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self._key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.name,
                    "max_tokens": max_tokens,
                    "system": system,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"Cloud model call failed: {exc}") from exc
        data = resp.json()
        return "".join(b.get("text", "") for b in data.get("content", [])).strip()


def make_embedder(settings: Settings) -> Embedder:
    # Embeddings always stay local: the index never leaves the machine.
    return OllamaEmbedder(settings.ollama_url, settings.embed_model)


def make_chat(settings: Settings) -> ChatModel:
    if settings.cloud_enabled():
        return AnthropicChat(settings.cloud_model, os.environ["ANTHROPIC_API_KEY"])
    return OllamaChat(settings.ollama_url, settings.chat_model)


def ollama_up(base_url: str) -> bool:
    try:
        return httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=2.0).status_code == 200
    except httpx.HTTPError:
        return False
