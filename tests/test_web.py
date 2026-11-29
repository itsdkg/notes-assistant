import pytest
from conftest import FakeChat
from fastapi.testclient import TestClient

from notes_assistant.indexer import index_vault
from notes_assistant.search import Searcher
from notes_assistant.web import create_app, render_markdown


@pytest.fixture
def client(vault, store, embedder, tmp_path):
    index_vault(vault, store, embedder)
    app = create_app(
        vault, Searcher(store, embedder), FakeChat("Off in winter [1]."), tmp_path / "o"
    )
    return TestClient(app)


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Notes Assistant" in r.text and "fake-chat" in r.text


def test_ask_returns_citation_links(client):
    r = client.post("/api/ask", json={"question": "when is the water tap off?"})
    body = r.json()
    assert body["citations"][0]["url"] == "/note?path=Garden.md#water"
    assert client.post("/api/ask", json={"question": " "}).status_code == 400


def test_note_view_and_traversal_blocked(client):
    r = client.get("/note", params={"path": "Garden.md"})
    assert r.status_code == 200 and 'id="water"' in r.text
    assert client.get("/note", params={"path": "../index.db"}).status_code == 404
    assert client.get("/note", params={"path": ".obsidian/../../vault/x.txt"}).status_code == 404


def test_foreign_host_header_rejected(client):
    assert client.get("/", headers={"host": "evil.example"}).status_code == 403
    assert client.get("/", headers={"host": "127.0.0.1:8765"}).status_code == 200


def test_todos_endpoint(client):
    assert [t["text"] for t in client.get("/api/todos").json()][-1] == "Buy lemons"


def test_render_markdown_escapes_html():
    out = render_markdown("# Hi\n<script>x</script>\n- [ ] task\n")
    assert "<script>" not in out and "&lt;script&gt;" in out and "☐" in out
