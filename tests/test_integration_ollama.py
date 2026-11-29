"""Runs against a real local Ollama. Skipped automatically when it is not reachable."""

from pathlib import Path

import pytest

from notes_assistant.answer import answer_question
from notes_assistant.config import Settings
from notes_assistant.indexer import index_vault
from notes_assistant.llm import make_chat, make_embedder, ollama_up
from notes_assistant.search import Searcher
from notes_assistant.store import Store

SAMPLE = Path(__file__).resolve().parents[1] / "sample-vault"
pytestmark = pytest.mark.integration


@pytest.mark.skipif(not ollama_up(Settings().ollama_url), reason="Ollama is not running")
def test_end_to_end_on_sample_vault(tmp_path):
    settings = Settings(vault=SAMPLE, db_path=tmp_path / "it.db", provider="ollama")
    store = Store(settings.db_path)
    index_vault(SAMPLE, store, make_embedder(settings))
    searcher = Searcher(store, make_embedder(settings))
    ans = answer_question(
        "How many raised plots does the garden have?", searcher, make_chat(settings)
    )
    assert "14" in ans.text
    assert "Projects/Community Garden.md" in ans.cited_paths
