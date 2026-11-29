import os
import time

from conftest import FakeEmbedder, write

from notes_assistant.indexer import index_vault


def test_first_index_skips_hidden_folders(vault, store, embedder):
    stats = index_vault(vault, store, embedder)
    assert stats.added == 3 and not stats.errors
    assert sorted(store.note_paths()) == ["Daily/2026-11-20.md", "Garden.md", "Recipes/Soup.md"]
    assert all("hidden" not in t for t in embedder.texts)


def test_incremental_reindex(vault, store, embedder):
    index_vault(vault, store, embedder)
    first_calls = embedder.calls
    again = index_vault(vault, store, embedder)
    assert again.unchanged == 3 and embedder.calls == first_calls

    # Touch without content change: no re-embedding.
    future = time.time() + 10
    os.utime(vault / "Garden.md", (future, future))
    touched = index_vault(vault, store, embedder)
    assert touched.unchanged == 3 and touched.chunks_embedded == 0

    # Edit one section: only the changed chunk is embedded, the others come from the cache.
    path = vault / "Garden.md"
    path.write_text(path.read_text().replace("No meat", "No meat or bread"))
    os.utime(path, (future + 10, future + 10))
    edited = index_vault(vault, store, embedder)
    assert edited.updated == 1
    assert edited.chunks_embedded == 1 and edited.chunks_reused >= 2

    # Add and delete files.
    write(vault, "New.md", "# New\nfresh note")
    (vault / "Recipes/Soup.md").unlink()
    changed = index_vault(vault, store, embedder)
    assert changed.added == 1 and changed.removed == 1
    assert "Recipes/Soup.md" not in store.note_paths()
    assert not store.bm25("lentils", 5)


def test_changing_embed_model_reembeds_everything(vault, store, embedder):
    index_vault(vault, store, embedder)
    other = FakeEmbedder()
    other.name = "another-model"
    stats = index_vault(vault, store, other)
    assert stats.updated == 3 and stats.chunks_reused == 0


def test_chunks_carry_title_and_heading_into_embedding_text(vault, store, embedder):
    index_vault(vault, store, embedder)
    assert any(t.startswith("Garden > Water") for t in embedder.texts)
    chunk = store.chunks_for_note("Garden.md")[1]
    assert chunk.heading == "Water" and chunk.tags == ["garden", "outdoor"]
