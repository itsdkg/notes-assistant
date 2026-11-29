from conftest import FakeChat

from notes_assistant.answer import (
    answer_question,
    attribute_sentences,
    extract_citations,
    strip_invalid_citations,
)
from notes_assistant.indexer import index_vault
from notes_assistant.search import Searcher


def test_answer_cites_note_and_heading(vault, store, embedder):
    index_vault(vault, store, embedder)
    chat = FakeChat("The tap is off from November to March [1]. Also [9] is bogus.")
    ans = answer_question("When is the water tap off?", Searcher(store, embedder), chat)
    assert "[9]" not in ans.text
    assert ans.citations[0].ref == "Garden.md#Water"
    assert ans.citations[0].inferred is False
    system, prompt = chat.prompts[0]
    assert "only" in system.lower() and "[1] Garden > Water" in prompt


def test_uncited_sentences_get_attributed(vault, store, embedder):
    index_vault(vault, store, embedder)
    chat = FakeChat("The water tap is switched off from November to March.")
    ans = answer_question("water tap?", Searcher(store, embedder), chat)
    assert ans.cited_paths == ["Garden.md"]
    assert ans.citations[0].inferred is True
    raw = answer_question("water tap?", Searcher(store, embedder), chat, attribute=False)
    assert raw.citations == []


def test_attribution_keeps_formatting_and_skips_unrelated(vault, store, embedder):
    index_vault(vault, store, embedder)
    hits = Searcher(store, embedder).search("water tap")
    text, added = attribute_sentences("- Water tap off from November.\n- Unrelated zebra.", hits)
    assert text.startswith("- Water tap off from November. [1]\n- Unrelated zebra.")
    assert added == {1}


def test_empty_index_gives_honest_answer(store, embedder):
    chat = FakeChat("should not be called")
    ans = answer_question("anything?", Searcher(store, embedder), chat)
    assert "could not find" in ans.text and not chat.prompts


def test_citation_helpers_handle_out_of_range():
    assert strip_invalid_citations("a [1] b [3] c [0]", 2) == "a [1] b  c "
    assert extract_citations("[5]", []) == []
