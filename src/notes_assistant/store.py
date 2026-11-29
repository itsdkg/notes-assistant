"""Local SQLite store: notes, chunks, an FTS5 index (BM25) and float32 embeddings."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '',
    links TEXT NOT NULL DEFAULT '[]',
    note_date TEXT,
    mtime REAL NOT NULL,
    sha TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    note_id INTEGER NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    heading TEXT NOT NULL,
    anchor TEXT NOT NULL,
    text TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS chunks_note ON chunks(note_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title, heading, tags, text, tokenize = 'porter unicode61'
);
CREATE TABLE IF NOT EXISTS embed_cache (
    content_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    embedding BLOB NOT NULL,
    PRIMARY KEY (content_hash, model)
);
"""

WORD_RE = re.compile(r"[\w']+", re.UNICODE)


@dataclass
class ChunkRow:
    id: int
    path: str
    title: str
    heading: str
    anchor: str
    text: str
    tags: list[str]
    start_line: int
    note_date: str | None


def to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def fts_query(text: str) -> str:
    """Build a safe FTS5 query: every word quoted, OR-ed (BM25 does the ranking)."""
    words = [w.replace('"', "") for w in WORD_RE.findall(text.lower()) if len(w) > 1]
    return " OR ".join(f'"{w}"' for w in words)


class Store:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self._matrix: tuple[np.ndarray, list[int]] | None = None

    # --- meta -----------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    # --- notes ----------------------------------------------------------
    def note_states(self) -> dict[str, tuple[float, str]]:
        rows = self.conn.execute("SELECT path, mtime, sha FROM notes")
        return {r["path"]: (r["mtime"], r["sha"]) for r in rows}

    def touch_note(self, path: str, mtime: float) -> None:
        self.conn.execute("UPDATE notes SET mtime = ? WHERE path = ?", (mtime, path))

    def delete_note(self, path: str) -> None:
        row = self.conn.execute("SELECT id FROM notes WHERE path = ?", (path,)).fetchone()
        if not row:
            return
        ids = [r[0] for r in self.conn.execute("SELECT id FROM chunks WHERE note_id=?", (row[0],))]
        self.conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(i,) for i in ids])
        self.conn.execute("DELETE FROM notes WHERE id = ?", (row[0],))
        self._matrix = None

    def upsert_note(
        self,
        *,
        path: str,
        title: str,
        tags: list[str],
        links: list[str],
        note_date: str | None,
        mtime: float,
        sha: str,
        chunks: list[dict[str, object]],
    ) -> None:
        """Replace a note and all its chunks. Each chunk dict carries an 'embedding' array."""
        self.delete_note(path)
        cur = self.conn.execute(
            "INSERT INTO notes(path, title, tags, links, note_date, mtime, sha) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (path, title, " ".join(tags), json.dumps(links), note_date, mtime, sha),
        )
        note_id = cur.lastrowid
        for c in chunks:
            emb = c.get("embedding")
            cur = self.conn.execute(
                "INSERT INTO chunks(note_id, ordinal, heading, anchor, text, start_line, "
                "content_hash, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    note_id,
                    c["ordinal"],
                    c["heading"],
                    c["anchor"],
                    c["text"],
                    c["start_line"],
                    c["content_hash"],
                    to_blob(emb) if emb is not None else None,  # type: ignore[arg-type]
                ),
            )
            self.conn.execute(
                "INSERT INTO chunks_fts(rowid, title, heading, tags, text) VALUES (?, ?, ?, ?, ?)",
                (cur.lastrowid, title, c["heading"], " ".join(tags), c["text"]),
            )
        self._matrix = None

    def commit(self) -> None:
        self.conn.commit()

    # --- embedding cache ------------------------------------------------
    def cached_embeddings(self, hashes: list[str], model: str) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i in range(0, len(hashes), 500):
            part = hashes[i : i + 500]
            marks = ",".join("?" * len(part))
            rows = self.conn.execute(
                f"SELECT content_hash, embedding FROM embed_cache "
                f"WHERE model = ? AND content_hash IN ({marks})",
                (model, *part),
            )
            out.update({r[0]: from_blob(r[1]) for r in rows})
        return out

    def cache_embeddings(self, items: dict[str, np.ndarray], model: str) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO embed_cache(content_hash, model, embedding) VALUES (?, ?, ?)",
            [(h, model, to_blob(v)) for h, v in items.items()],
        )

    # --- reads ----------------------------------------------------------
    def _row(self, r: sqlite3.Row) -> ChunkRow:
        return ChunkRow(
            id=r["id"],
            path=r["path"],
            title=r["title"],
            heading=r["heading"],
            anchor=r["anchor"],
            text=r["text"],
            tags=[t for t in r["tags"].split(" ") if t],
            start_line=r["start_line"],
            note_date=r["note_date"],
        )

    _SELECT = (
        "SELECT c.id, n.path, n.title, c.heading, c.anchor, c.text, n.tags, c.start_line, "
        "n.note_date FROM chunks c JOIN notes n ON n.id = c.note_id"
    )

    def chunks_by_ids(self, ids: list[int]) -> dict[int, ChunkRow]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self.conn.execute(f"{self._SELECT} WHERE c.id IN ({marks})", ids)
        return {r["id"]: self._row(r) for r in rows}

    def chunks_for_note(self, path: str) -> list[ChunkRow]:
        rows = self.conn.execute(f"{self._SELECT} WHERE n.path = ? ORDER BY c.ordinal", (path,))
        return [self._row(r) for r in rows]

    def bm25(self, query: str, limit: int) -> list[tuple[int, float]]:
        q = fts_query(query)
        if not q:
            return []
        # Column weights: title, heading, tags, text. bm25() is lower-is-better.
        rows = self.conn.execute(
            "SELECT rowid, bm25(chunks_fts, 3.0, 2.0, 2.0, 1.0) AS score FROM chunks_fts "
            "WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
            (q, limit),
        )
        return [(r[0], -r[1]) for r in rows]

    def vectors(self) -> tuple[np.ndarray, list[int]]:
        """All chunk embeddings as a normalised matrix (cached until the index changes)."""
        if self._matrix is None:
            rows = self.conn.execute("SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL")
            ids, vecs = [], []
            for r in rows:
                ids.append(r[0])
                vecs.append(from_blob(r[1]))
            if vecs:
                mat = np.vstack(vecs)
                mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
            else:
                mat = np.zeros((0, 0), dtype=np.float32)
            self._matrix = (mat, ids)
        return self._matrix

    def notes(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM notes ORDER BY path"))

    def note_paths(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT path FROM notes ORDER BY path")]

    def stats(self) -> dict[str, int]:
        n = self.conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
        c = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"notes": n, "chunks": c}

    def close(self) -> None:
        self.conn.close()
