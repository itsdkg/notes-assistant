import pytest

from notes_assistant.indexer import index_vault
from notes_assistant.search import Searcher, feature_score, rrf
from notes_assistant.store import fts_query


@pytest.fixture
def searcher(vault, store, embedder):
    index_vault(vault, store, embedder)
    return Searcher(store, embedder)


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 4]], k=60)
    assert fused[1] > fused[3] > fused[2] > fused[4]
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)


def test_fts_query_is_safe_against_syntax():
    assert fts_query('what "is" AND (the) tap?') == '"what" OR "is" OR "and" OR "the" OR "tap"'
    assert fts_query("?!") == ""


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_each_mode_finds_the_water_section(searcher, mode):
    hits = searcher.search("when is the water tap switched off", mode=mode, rerank="none")
    assert hits[0].chunk.path == "Garden.md"
    assert hits[0].citation == "Garden.md#Water"


def test_feature_rerank_and_signals(searcher):
    hits = searcher.search("lentils lemon simmer")
    assert hits[0].chunk.path == "Recipes/Soup.md"
    assert {"fused", "rerank"} <= set(hits[0].signals)


def test_per_note_cap_diversifies(searcher):
    hits = searcher.search("garden water compost intro", k=6, per_note=1)
    paths = [h.chunk.path for h in hits]
    assert len(paths) == len(set(paths))


def test_feature_score_prefers_term_coverage(searcher, store):
    water, compost = store.chunks_for_note("Garden.md")[1:3]
    assert feature_score("water tap", water, 0.5) > feature_score("water tap", compost, 0.5)


def test_llm_rerank_uses_model_scores(vault, store, embedder):
    from conftest import FakeChat

    index_vault(vault, store, embedder)
    chat = FakeChat(lambda _s, p: "9" if "meat" in p else "1")
    hits = Searcher(store, embedder, chat).search("garden", rerank="llm")
    assert "meat" in hits[0].chunk.text


def test_empty_index_returns_nothing(store, embedder):
    assert Searcher(store, embedder).search("anything") == []
