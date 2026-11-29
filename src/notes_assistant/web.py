"""A small local chat UI. Binds to 127.0.0.1 and rejects foreign Host headers."""

from __future__ import annotations

import html
import re
from importlib.resources import files
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from .answer import answer_question
from .llm import ChatModel, LLMUnavailable
from .markdown import HEADING_RE, split_front_matter
from .search import Searcher
from .tools import daily_brief, draft_note, find_todos

ALLOWED_HOSTS = {"127.0.0.1", "localhost", "testserver"}


def slug(text: str) -> str:
    return re.sub(r"[^\w]+", "-", text.lower()).strip("-")


def note_url(path: str, anchor: str = "") -> str:
    url = f"/note?path={quote(path)}"
    return f"{url}#{slug(anchor)}" if anchor else url


def render_markdown(text: str) -> str:
    """Just enough Markdown for reading a note: headings (with anchors), lists, tasks, text."""
    _, body, _ = split_front_matter(text)
    out: list[str] = []
    in_code = False
    for line in body.splitlines():
        if line.strip().startswith(("```", "~~~")):
            out.append("</pre>" if in_code else "<pre>")
            in_code = not in_code
            continue
        if in_code:
            out.append(html.escape(line))
            continue
        esc = html.escape(line)
        esc = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"<em>\2</em>", esc)
        esc = re.sub(r"\[\[([^\]]+)\]\]", r"<em>\1</em>", esc)
        m = HEADING_RE.match(line)
        if m:
            level = len(m.group(1))
            title = html.escape(m.group(2))
            out.append(f'<h{level} id="{slug(m.group(2))}">{title}</h{level}>')
        elif re.match(r"^\s*[-*+]\s+\[ \]", line):
            out.append(f"<div class='task'>☐ {esc.split(']', 1)[1]}</div>")
        elif re.match(r"^\s*[-*+]\s+\[x\]", line, re.I):
            out.append(f"<div class='task done'>☑ {esc.split(']', 1)[1]}</div>")
        elif re.match(r"^\s*[-*+]\s+", line):
            out.append(f"<li>{re.sub(r'^\s*[-*+]\s+', '', esc)}</li>")
        elif esc.strip():
            out.append(f"<p>{esc}</p>")
    return "\n".join(out)


class AskBody(BaseModel):
    question: str


class DraftBody(BaseModel):
    topic: str


def create_app(
    vault: Path, searcher: Searcher, chat: ChatModel, output_dir: Path, k: int = 6
) -> FastAPI:
    vault = vault.expanduser().resolve()
    app = FastAPI(title="notes-assistant", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def local_only(request: Request, call_next):  # type: ignore[no-untyped-def]
        host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]")
        if host not in ALLOWED_HOSTS:
            return JSONResponse({"error": "local access only"}, status_code=403)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE.replace("{{MODEL}}", html.escape(chat.name))

    @app.post("/api/ask")
    def ask(body: AskBody) -> dict[str, object]:
        if not body.question.strip():
            raise HTTPException(400, "empty question")
        try:
            ans = answer_question(body.question, searcher, chat, k=k)
        except LLMUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        return {
            "answer": ans.text,
            "model": ans.model,
            "citations": [
                {
                    "n": c.number,
                    "path": c.path,
                    "title": c.title,
                    "heading": c.heading,
                    "url": note_url(c.path, c.anchor),
                }
                for c in ans.citations
            ],
            "sources": [
                {"path": h.chunk.path, "heading": h.chunk.heading, "score": round(h.score, 4)}
                for h in ans.sources
            ],
        }

    @app.get("/api/todos")
    def todos() -> list[dict[str, object]]:
        return [{**t.__dict__, "url": note_url(t.path, t.heading)} for t in find_todos(vault)]

    @app.get("/api/brief")
    def brief(days: int = 3) -> dict[str, str]:
        return {"brief": daily_brief(vault, chat, days=max(1, min(days, 31)))}

    @app.post("/api/draft")
    def draft(body: DraftBody) -> dict[str, str]:
        try:
            path = draft_note(searcher, chat, output_dir, body.topic, k=k)
        except LLMUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        return {"path": str(path)}

    @app.get("/note", response_class=HTMLResponse)
    def note(path: str) -> str:
        target = (vault / path).resolve()
        if not target.is_relative_to(vault) or target.suffix != ".md" or not target.is_file():
            raise HTTPException(404, "note not found")
        body = render_markdown(target.read_text(encoding="utf-8", errors="replace"))
        return NOTE_PAGE.replace("{{TITLE}}", html.escape(path)).replace("{{BODY}}", body)

    return app


STATIC = files("notes_assistant") / "static"
PAGE = (STATIC / "index.html").read_text(encoding="utf-8")
NOTE_PAGE = (STATIC / "note.html").read_text(encoding="utf-8")
