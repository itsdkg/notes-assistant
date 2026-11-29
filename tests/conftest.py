"""Offline fakes: a hashing bag-of-words embedder and a scripted chat model."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from notes_assistant.store import Store

DIM = 256


class FakeEmbedder:
    name = "fake-embed"

    def __init__(self) -> None:
        self.calls = 0
        self.texts: list[str] = []

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        return v

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        self.calls += 1
        self.texts.extend(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class FakeChat:
    name = "fake-chat"

    def __init__(self, reply: str | Callable[[str, str], str] = "ok [1]") -> None:
        self.reply = reply
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system: str, prompt: str, *, max_tokens: int = 700) -> str:
        self.prompts.append((system, prompt))
        return self.reply(system, prompt) if callable(self.reply) else self.reply


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "index.db")


def write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "vault"
    write(
        root,
        "Garden.md",
        "---\ntitle: Garden\ntags: [garden, outdoor]\n---\n"
        "# Garden\n\nIntro text about the garden.\n\n"
        "## Water\nThe water tap is switched off in winter from November to March.\n\n"
        "## Compost\nNo meat in the compost bins.\n- [ ] Order mulch 📅 2026-12-05\n",
    )
    write(
        root,
        "Recipes/Soup.md",
        "# Soup\n\n## Method\nSimmer the lentils for 20 minutes, then add lemon. #cooking\n"
        "- [x] Buy lentils\n- [ ] Buy lemons\n",
    )
    write(
        root,
        "Daily/2026-11-20.md",
        "---\ndate: 2026-11-20\n---\n# Thursday\n\n"
        "## Log\nBackup failed because the disk was full.\n"
        "See [[Garden#Water|the tap note]].\n",
    )
    write(root, ".obsidian/workspace.md", "# hidden\nshould never be indexed\n")
    return root
