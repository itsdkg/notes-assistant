"""Incremental indexing of a Markdown folder, plus a file watcher."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .llm import Embedder
from .markdown import ParsedNote, parse_note
from .store import Store


@dataclass
class IndexStats:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    chunks_embedded: int = 0
    chunks_reused: int = 0
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{self.added} added, {self.updated} updated, {self.unchanged} unchanged, "
            f"{self.removed} removed; embedded {self.chunks_embedded} chunks "
            f"(reused {self.chunks_reused} from cache)"
        )


def iter_markdown(vault: Path) -> Iterator[Path]:
    """Yield .md files, skipping hidden folders such as .obsidian and .trash."""
    for path in sorted(vault.rglob("*.md")):
        rel = path.relative_to(vault)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if path.is_file():
            yield path


def embed_text(note: ParsedNote, heading: str, text: str) -> str:
    """What the embedder sees: note title and heading give each chunk its context."""
    head = f"{note.title} > {heading}" if heading else note.title
    tags = f"\nTags: {', '.join(note.tags)}" if note.tags else ""
    return f"{head}{tags}\n\n{text}"


def _sha(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def index_vault(
    vault: Path,
    store: Store,
    embedder: Embedder,
    *,
    chunk_chars: int = 1200,
    progress: Callable[[str], None] | None = None,
) -> IndexStats:
    vault = vault.expanduser().resolve()
    if not vault.is_dir():
        raise FileNotFoundError(f"Not a folder: {vault}")
    stats = IndexStats()
    say = progress or (lambda _msg: None)

    force = store.get_meta("embed_model") != embedder.name or store.get_meta("vault") != str(vault)
    if force and store.get_meta("vault") not in (None, str(vault)):
        for old in store.note_paths():  # a different vault: start clean
            store.delete_note(old)
    known = store.note_states()
    seen: set[str] = set()

    for file in iter_markdown(vault):
        rel = file.relative_to(vault).as_posix()
        seen.add(rel)
        mtime = file.stat().st_mtime
        prev = known.get(rel)
        if prev and not force and prev[0] == mtime:
            stats.unchanged += 1
            continue
        try:
            raw = file.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            stats.errors.append(f"{rel}: {exc}")
            continue
        sha = _sha(raw)
        if prev and not force and prev[1] == sha:
            store.touch_note(rel, mtime)
            stats.unchanged += 1
            continue

        note = parse_note(rel, raw, chunk_chars)
        texts = [embed_text(note, c.heading, c.text) for c in note.chunks]
        hashes = [_sha(t) for t in texts]
        cached = store.cached_embeddings(hashes, embedder.name)
        missing = [i for i, h in enumerate(hashes) if h not in cached]
        if missing:
            vecs = embedder.embed_documents([texts[i] for i in missing])
            fresh = {hashes[i]: v for i, v in zip(missing, vecs, strict=True)}
            store.cache_embeddings(fresh, embedder.name)
            cached.update(fresh)
        stats.chunks_embedded += len(missing)
        stats.chunks_reused += len(hashes) - len(missing)

        store.upsert_note(
            path=rel,
            title=note.title,
            tags=note.tags,
            links=note.links,
            note_date=note.note_date,
            mtime=mtime,
            sha=sha,
            chunks=[
                {
                    "ordinal": c.ordinal,
                    "heading": c.heading,
                    "anchor": c.anchor,
                    "text": c.text,
                    "start_line": c.start_line,
                    "content_hash": h,
                    "embedding": cached[h],
                }
                for c, h in zip(note.chunks, hashes, strict=True)
            ],
        )
        if prev:
            stats.updated += 1
        else:
            stats.added += 1
        say(f"indexed {rel} ({len(note.chunks)} chunks)")

    for gone in set(known) - seen:
        store.delete_note(gone)
        stats.removed += 1
        say(f"removed {gone}")

    store.set_meta("embed_model", embedder.name)
    store.set_meta("vault", str(vault))
    store.commit()
    return stats


def watch_vault(
    vault: Path,
    store: Store,
    embedder: Embedder,
    *,
    chunk_chars: int = 1200,
    on_update: Callable[[IndexStats], None] | None = None,
    stop_event: object | None = None,
) -> None:
    """Re-run the (cheap, incremental) indexer whenever a Markdown file changes."""
    from watchfiles import watch

    def only_md(_change: object, path: str) -> bool:
        return path.endswith(".md") and "/." not in path

    for _changes in watch(vault, watch_filter=only_md, debounce=800, stop_event=stop_event):  # type: ignore[arg-type]
        stats = index_vault(vault, store, embedder, chunk_chars=chunk_chars)
        if on_update:
            on_update(stats)
