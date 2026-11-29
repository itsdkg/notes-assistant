"""Assistant tools: open TODOs, daily brief, note summaries and Inbox drafts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from .indexer import iter_markdown
from .llm import ChatModel, LLMUnavailable
from .markdown import FENCE_RE, HEADING_RE, note_date, split_front_matter
from .search import Searcher
from .store import Store

TODO_RE = re.compile(r"^\s*[-*+]\s+\[ \]\s+(.+)$")
TODO_WORD_RE = re.compile(r"\b(?:TODO|FIXME)[:\s]+(.+)$")
DUE_RE = re.compile(r"(?:📅\s*|due[:\s]+)(\d{4}-\d{2}-\d{2})", re.IGNORECASE)


@dataclass
class Todo:
    path: str
    line: int
    heading: str
    text: str
    due: str | None

    def render(self) -> str:
        due = f"  (due {self.due})" if self.due else ""
        where = f"{self.path}#{self.heading}" if self.heading else self.path
        return f"[ ] {self.text}{due}\n    {where}:{self.line}"


def find_todos(vault: Path) -> list[Todo]:
    """Unchecked Markdown tasks ("- [ ] ...") and TODO:/FIXME: lines, outside code blocks."""
    vault = vault.expanduser().resolve()
    todos: list[Todo] = []
    for file in iter_markdown(vault):
        rel = file.relative_to(vault).as_posix()
        heading = ""
        in_fence = False
        for no, line in enumerate(
            file.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            if FENCE_RE.match(line):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            h = HEADING_RE.match(line)
            if h:
                heading = h.group(2).strip()
                continue
            m = TODO_RE.match(line) or TODO_WORD_RE.search(line)
            if m:
                text = m.group(1).strip()
                due = DUE_RE.search(text)
                todos.append(Todo(rel, no, heading, text, due.group(1) if due else None))
    # Due items first (soonest first), then the rest by file.
    return sorted(todos, key=lambda t: (t.due is None, t.due or "", t.path, t.line))


def recent_notes(vault: Path, days: int, today: date) -> list[tuple[str, str, str]]:
    """(path, date, body) for notes dated, or modified, within the last `days` days."""
    vault = vault.expanduser().resolve()
    start = today - timedelta(days=days - 1)
    found = []
    for file in iter_markdown(vault):
        rel = file.relative_to(vault).as_posix()
        text = file.read_text(encoding="utf-8", errors="replace")
        front, body, _ = split_front_matter(text)
        when = note_date(front, rel)
        if when is None:
            when = datetime.fromtimestamp(file.stat().st_mtime).date().isoformat()
        if start.isoformat() <= when <= today.isoformat():
            found.append((rel, when, body.strip()))
    return sorted(found, key=lambda x: x[1], reverse=True)


BRIEF_SYSTEM = (
    "You write a short morning brief from the user's own recent notes. Use only the notes given. "
    "Sections: 'What happened' (3-5 bullets), 'Open loops' (bullets), 'Suggested focus today' "
    "(1-3 bullets). Mention note names in brackets like [Note name]. No preamble."
)


def daily_brief(
    vault: Path, chat: ChatModel | None, *, days: int = 3, today: date | None = None
) -> str:
    today = today or date.today()
    notes = recent_notes(vault, days, today)
    todos = [t for t in find_todos(vault) if t.due and t.due <= (today + timedelta(7)).isoformat()]
    if not notes and not todos:
        return f"No notes dated in the last {days} days and nothing due this week."
    todo_lines = "\n".join(f"- {t.text} ({t.path})" for t in todos[:15]) or "- none"
    material = "\n\n".join(f"## [{Path(p).stem}] {d}\n{b[:1500]}" for p, d, b in notes[:8])
    header = f"Brief for {today.isoformat()} from {len(notes)} recent note(s)\n"
    if chat is not None:
        try:
            prompt = f"Today is {today.isoformat()}.\n\nRecent notes:\n{material}\n\n"
            prompt += f"Tasks due within a week:\n{todo_lines}\n\nWrite the brief."
            return header + "\n" + chat.complete(BRIEF_SYSTEM, prompt, max_tokens=600)
        except LLMUnavailable:
            pass
    # Fallback without a model: an extractive brief.
    lines = [header, "Recent notes:"]
    lines += [f"- {d}  {Path(p).stem}" for p, d, _ in notes]
    lines += ["", "Due within a week:", todo_lines]
    return "\n".join(lines)


def resolve_note(vault: Path, store: Store | None, name: str) -> Path:
    """Find a note by vault-relative path, file name or title (case-insensitive)."""
    vault = vault.expanduser().resolve()
    direct = (vault / name).resolve()
    if direct.is_file() and direct.is_relative_to(vault):
        return direct
    if not name.endswith(".md") and (vault / f"{name}.md").is_file():
        return (vault / f"{name}.md").resolve()
    wanted = name.lower().removesuffix(".md")
    titles: dict[str, str] = {}
    if store is not None:
        titles = {r["title"].lower(): r["path"] for r in store.notes()}
    if wanted in titles:
        return vault / titles[wanted]
    for file in iter_markdown(vault):
        if file.stem.lower() == wanted:
            return file
    raise FileNotFoundError(f"No note named '{name}' in {vault}")


SUMMARY_SYSTEM = (
    "Summarise the user's note in 3-6 bullet points, then one line 'Open questions:' if any. "
    "Use only what the note says."
)


def summarize_note(vault: Path, store: Store | None, chat: ChatModel, name: str) -> str:
    path = resolve_note(vault, store, name)
    text = path.read_text(encoding="utf-8", errors="replace")
    rel = path.relative_to(vault.expanduser().resolve()).as_posix()
    return f"Summary of {rel}\n\n" + chat.complete(SUMMARY_SYSTEM, text[:12000], max_tokens=500)


SLUG_RE = re.compile(r"[^\w\- ]+", re.UNICODE)


def safe_filename(title: str) -> str:
    cleaned = SLUG_RE.sub("", title).strip().replace("  ", " ")
    return (cleaned[:80].strip() or "Untitled draft") + ".md"


def write_draft(output_dir: Path, title: str, body: str, *, today: date | None = None) -> Path:
    """Create a NEW file inside output_dir. Never overwrites, never writes outside it."""
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base = safe_filename(title)
    target = (output_dir / base).resolve()
    n = 2
    while target.exists():
        target = (output_dir / f"{base[:-3]} ({n}).md").resolve()
        n += 1
    if not target.is_relative_to(output_dir):  # defence in depth; safe_filename strips separators
        raise PermissionError(f"Refusing to write outside {output_dir}")
    stamp = (today or date.today()).isoformat()
    front = (
        f"---\ntitle: {title!r}\ncreated: {stamp}\nstatus: draft\nsource: notes-assistant\n---\n\n"
    )
    with target.open("x", encoding="utf-8") as fh:  # 'x' fails if the file appeared meanwhile
        fh.write(front + body.strip() + "\n")
    return target


DRAFT_SYSTEM = (
    "You draft a new Markdown note for the user from their existing notes (numbered sources). "
    "Write a '# Title' line, then sections with '##' headings. Use only facts from the sources. "
    "When you use a source, link it as an Obsidian wikilink exactly as given in its label, "
    "for example [[Note name#Heading]]. Tasks marked [x] are already done. "
    "Do not invent currencies or units. End with a '## Next steps' list of '- [ ]' tasks."
)


def draft_note(
    searcher: Searcher, chat: ChatModel, output_dir: Path, topic: str, *, k: int = 6
) -> Path:
    hits = searcher.search(topic, k=k)
    sources = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        link = f"[[{Path(c.path).stem}#{c.anchor}]]" if c.anchor else f"[[{Path(c.path).stem}]]"
        sources.append(f"[{i}] {link}\n{c.text[:900]}")
    prompt = f"Topic: {topic}\n\nSources:\n\n" + "\n\n".join(sources) + "\n\nWrite the note."
    body = chat.complete(DRAFT_SYSTEM, prompt, max_tokens=900)
    title = topic.strip().rstrip("?.!")[:80]
    m = re.match(r"\s*#\s+(.+)", body)
    if m:
        title = m.group(1).strip()
    return write_draft(output_dir, title, body)
