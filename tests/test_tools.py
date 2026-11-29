from datetime import date

import pytest
from conftest import FakeChat

from notes_assistant.indexer import index_vault
from notes_assistant.search import Searcher
from notes_assistant.tools import (
    daily_brief,
    draft_note,
    find_todos,
    recent_notes,
    resolve_note,
    safe_filename,
    summarize_note,
    write_draft,
)


def test_find_todos_only_open_and_due_first(vault):
    todos = find_todos(vault)
    assert [t.text for t in todos] == ["Order mulch 📅 2026-12-05", "Buy lemons"]
    assert todos[0].due == "2026-12-05" and todos[0].heading == "Compost"
    assert todos[1].path == "Recipes/Soup.md" and todos[1].line == 6


def test_todos_inside_code_fences_are_ignored(tmp_path):
    (tmp_path / "a.md").write_text("```\n- [ ] not real\n```\nTODO: real one\n")
    assert [t.text for t in find_todos(tmp_path)] == ["real one"]


def test_recent_notes_and_extractive_brief(vault):
    found = recent_notes(vault, days=3, today=date(2026, 11, 21))
    assert [p for p, _, _ in found] == ["Daily/2026-11-20.md"]
    brief = daily_brief(vault, None, days=14, today=date(2026, 12, 1))
    assert "2026-11-20" in brief and "Order mulch" in brief  # due in 4 days


def test_brief_uses_model_when_given(vault):
    chat = FakeChat("What happened\n- backup failed [2026-11-20]")
    out = daily_brief(vault, chat, days=3, today=date(2026, 11, 21))
    assert "backup failed" in out
    assert "Backup failed because the disk was full" in chat.prompts[0][1]


def test_resolve_and_summarize(vault, store, embedder):
    index_vault(vault, store, embedder)
    assert resolve_note(vault, store, "soup").name == "Soup.md"
    assert resolve_note(vault, store, "Recipes/Soup.md").name == "Soup.md"
    with pytest.raises(FileNotFoundError):
        resolve_note(vault, store, "../outside")
    chat = FakeChat("- simmer 20 minutes")
    assert "Summary of Recipes/Soup.md" in summarize_note(vault, store, chat, "Soup")


def test_write_draft_never_overwrites_or_escapes(tmp_path):
    out = tmp_path / "Inbox"
    first = write_draft(out, "Plan", "body one", today=date(2026, 1, 1))
    second = write_draft(out, "Plan", "body two")
    assert first.name == "Plan.md" and second.name == "Plan (2).md"
    assert "body one" in first.read_text() and "status: draft" in first.read_text()
    sneaky = write_draft(out, "../../etc/passwd", "x")
    assert sneaky.parent == out.resolve()
    assert safe_filename("a/b\\c:d") == "abcd.md"
    assert safe_filename("///") == "Untitled draft.md"


def test_draft_note_writes_only_into_output_dir(vault, store, embedder, tmp_path):
    index_vault(vault, store, embedder)
    before = {p: p.read_text() for p in vault.rglob("*.md")}
    chat = FakeChat("# Winter garden checklist\n\n## Water\nTap off [[Garden#Water]]\n")
    out = vault / "Inbox"
    path = draft_note(Searcher(store, embedder), chat, out, "garden in winter")
    assert path == out.resolve() / "Winter garden checklist.md"
    assert "[[Garden#Water]]" in chat.prompts[0][1]
    for p, text in before.items():
        assert p.read_text() == text  # existing notes untouched
