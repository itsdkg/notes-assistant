import pytest
from conftest import FakeEmbedder

from notes_assistant import cli
from notes_assistant.config import Settings
from notes_assistant.llm import AnthropicChat, OllamaChat, make_chat


def test_cloud_is_off_by_default(monkeypatch):
    monkeypatch.delenv("NOTES_LLM_PROVIDER", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert isinstance(make_chat(Settings()), OllamaChat)  # a key alone does not switch it on
    monkeypatch.setenv("NOTES_LLM_PROVIDER", "anthropic")
    assert isinstance(make_chat(Settings()), AnthropicChat)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert isinstance(make_chat(Settings()), OllamaChat)


def test_output_dir_resolves_inside_vault(tmp_path):
    s = Settings(vault=tmp_path, output_dir="Inbox")
    assert s.resolved_output_dir() == (tmp_path / "Inbox").resolve()


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("NOTES_DB", str(tmp_path / "cli.db"))
    monkeypatch.setattr(cli, "make_embedder", lambda s: FakeEmbedder())
    return tmp_path


def test_cli_index_search_todo(env, vault, capsys):
    assert cli.main(["index", str(vault)]) == 0
    assert "3 added" in capsys.readouterr().out
    assert cli.main(["search", "water tap", "--mode", "bm25"]) == 0
    assert "1. Garden.md#Water" in capsys.readouterr().out
    assert cli.main(["todo"]) == 0  # vault remembered from the index
    assert "2 open item(s)" in capsys.readouterr().out
    assert cli.main(["brief", "--no-llm", "--today", "2026-12-01", "--days", "14"]) == 0
    assert "Order mulch" in capsys.readouterr().out


def test_cli_ask_on_empty_index(env, capsys):
    assert cli.main(["ask", "hello"]) == 1
    assert "index is empty" in capsys.readouterr().err


def test_serve_refuses_public_bind(env, capsys):
    assert cli.main(["serve", "--host", "0.0.0.0"]) == 2


def test_missing_folder(env, capsys):
    assert cli.main(["index", str(env / "nope")]) == 1


def test_dotenv_does_not_override_real_env(tmp_path, monkeypatch):
    from notes_assistant.config import load_dotenv

    env = tmp_path / ".env"
    env.write_text("# comment\nNOTES_X_A=from_file\nNOTES_X_B='quoted'\n")
    monkeypatch.setenv("NOTES_X_A", "real")
    monkeypatch.delenv("NOTES_X_B", raising=False)
    load_dotenv(env)
    import os

    assert os.environ["NOTES_X_A"] == "real" and os.environ["NOTES_X_B"] == "quoted"
    monkeypatch.delenv("NOTES_X_B")
