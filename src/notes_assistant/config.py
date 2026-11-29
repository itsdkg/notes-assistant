"""Runtime settings, read from environment variables with safe local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines from a local .env file without overriding the real environment."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass
class Settings:
    """All knobs in one place. Every default keeps data on this machine."""

    vault: Path = field(default_factory=lambda: Path(_env("NOTES_VAULT", "sample-vault")))
    db_path: Path = field(default_factory=lambda: Path(_env("NOTES_DB", "data/index.db")))
    # Drafts are only ever written below this folder (relative paths resolve inside the vault).
    output_dir: str = field(default_factory=lambda: _env("NOTES_OUTPUT_DIR", "Inbox"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    chat_model: str = field(default_factory=lambda: _env("NOTES_CHAT_MODEL", "llama3.2:3b"))
    embed_model: str = field(default_factory=lambda: _env("NOTES_EMBED_MODEL", "nomic-embed-text"))
    # "ollama" (default) or "anthropic". The cloud path also needs ANTHROPIC_API_KEY.
    provider: str = field(default_factory=lambda: _env("NOTES_LLM_PROVIDER", "ollama"))
    cloud_model: str = field(default_factory=lambda: _env("NOTES_CLOUD_MODEL", "claude-haiku-5-5"))
    chunk_chars: int = 1200
    top_k: int = 6

    def resolved_output_dir(self) -> Path:
        out = Path(self.output_dir).expanduser()
        if not out.is_absolute():
            out = self.vault / out
        return out.resolve()

    def cloud_enabled(self) -> bool:
        return self.provider == "anthropic" and bool(os.environ.get("ANTHROPIC_API_KEY"))
