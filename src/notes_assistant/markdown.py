"""Parse Obsidian-flavoured Markdown into notes and heading-based chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml

FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
# [[Target]], [[Target|Alias]], [[Target#Heading]], ![[Embed]]
WIKILINK_RE = re.compile(r"!?\[\[([^\]\|#]+)(#[^\]\|]*)?(?:\|([^\]]+))?\]\]")
# Inline #tag (not a heading, not inside a word, not a pure number like #1)
TAG_RE = re.compile(r"(?<![\w/#&])#([A-Za-z_][\w\-/]*)")
DATE_IN_NAME_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


@dataclass
class Chunk:
    heading: str  # full heading path, e.g. "Trip plan > Day 2"
    anchor: str  # last heading text, used for links (note#anchor)
    text: str  # text with wikilinks resolved to readable words
    ordinal: int
    start_line: int


@dataclass
class ParsedNote:
    path: str  # vault-relative POSIX path
    title: str
    front_matter: dict[str, Any]
    tags: list[str]
    links: list[str]
    note_date: str | None
    chunks: list[Chunk] = field(default_factory=list)


def split_front_matter(text: str) -> tuple[dict[str, Any], str, int]:
    """Return (front matter dict, body, number of lines consumed)."""
    match = FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text, 0
    try:
        data = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    consumed = text[: match.end()].count("\n")
    return data, text[match.end() :], consumed


def resolve_wikilinks(text: str) -> str:
    """Turn [[Note|alias]] into 'alias' and [[Note#H]] into 'Note H' so text reads naturally."""

    def repl(m: re.Match[str]) -> str:
        target, section, alias = m.group(1), m.group(2), m.group(3)
        if alias:
            return alias.strip()
        label = target.strip().rsplit("/", 1)[-1]
        if section:
            label += " " + section.lstrip("#").strip()
        return label

    return WIKILINK_RE.sub(repl, text)


def extract_links(text: str) -> list[str]:
    seen: dict[str, None] = {}
    for m in WIKILINK_RE.finditer(text):
        seen[m.group(1).strip()] = None
    return list(seen)


def _normalise_tags(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = re.split(r"[,\s]+", raw)
    elif isinstance(raw, list):
        items = [str(x) for x in raw]
    else:
        items = [str(raw)]
    return [t.lstrip("#").strip().lower() for t in items if t and t.strip("# ")]


def extract_tags(front_matter: dict[str, Any], body: str) -> list[str]:
    tags = _normalise_tags(front_matter.get("tags")) + _normalise_tags(front_matter.get("tag"))
    in_fence = False
    for line in body.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence or HEADING_RE.match(line):
            continue
        tags.extend(t.lower() for t in TAG_RE.findall(line))
    return list(dict.fromkeys(tags))


def _to_date_str(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        m = DATE_IN_NAME_RE.search(value)
        return m.group(1) if m else None
    return None


def note_date(front_matter: dict[str, Any], rel_path: str) -> str | None:
    for key in ("date", "created", "day"):
        if key in front_matter:
            found = _to_date_str(front_matter[key])
            if found:
                return found
    return _to_date_str(Path(rel_path).name)


def _split_long(text: str, limit: int) -> list[str]:
    """Split on blank lines, packing paragraphs up to `limit` characters."""
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    buf = ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if buf and len(buf) + len(para) + 2 > limit:
            parts.append(buf)
            buf = ""
        while len(para) > limit:  # a single giant paragraph: hard wrap on whitespace
            cut = para.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            parts.append(para[:cut].strip())
            para = para[cut:].strip()
        buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        parts.append(buf)
    return parts


def chunk_body(title: str, body: str, line_offset: int, limit: int) -> list[Chunk]:
    """Chunk by heading. Each chunk keeps its heading path for citations."""
    sections: list[tuple[list[str], int, list[str]]] = []
    stack: list[tuple[int, str]] = []
    current: list[str] = []
    start = line_offset + 1
    in_fence = False

    def flush(next_start: int) -> None:
        nonlocal current, start
        sections.append(([h for _, h in stack], start, current))
        current = []
        start = next_start

    for i, line in enumerate(body.splitlines()):
        if FENCE_RE.match(line):
            in_fence = not in_fence
        m = None if in_fence else HEADING_RE.match(line)
        if m:
            flush(line_offset + i + 1)
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2).strip()))
        else:
            current.append(line)
    flush(start)

    chunks: list[Chunk] = []
    for headings, first_line, lines in sections:
        text = "\n".join(lines).strip()
        if not text:
            continue
        # Drop a top-level H1 equal to the title from the path: it adds nothing.
        path = [h for h in headings if h != title] or []
        heading = " > ".join(path)
        anchor = path[-1] if path else ""
        for piece in _split_long(resolve_wikilinks(text), limit):
            chunks.append(Chunk(heading, anchor, piece, len(chunks), first_line))
    return chunks


def parse_note(rel_path: str, text: str, chunk_chars: int = 1200) -> ParsedNote:
    front, body, consumed = split_front_matter(text)
    title = str(front.get("title") or Path(rel_path).stem)
    note = ParsedNote(
        path=rel_path,
        title=title,
        front_matter=front,
        tags=extract_tags(front, body),
        links=extract_links(body),
        note_date=note_date(front, rel_path),
    )
    note.chunks = chunk_body(title, body, consumed, chunk_chars)
    return note
