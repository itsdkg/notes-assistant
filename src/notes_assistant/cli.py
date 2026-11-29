"""Command line: notes index | ask | search | todo | brief | summarize | draft | serve | eval."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from datetime import date
from pathlib import Path

from .config import Settings, load_dotenv
from .llm import LLMUnavailable, make_chat, make_embedder
from .store import Store


def _vault(settings: Settings, store: Store, arg: str | None) -> Path:
    if arg:
        return Path(arg).expanduser().resolve()
    indexed = store.get_meta("vault")
    return Path(indexed) if indexed else settings.vault.expanduser().resolve()


def cmd_index(args: argparse.Namespace, s: Settings) -> int:
    from .indexer import index_vault, watch_vault

    store = Store(s.db_path)
    vault = Path(args.path).expanduser().resolve()
    embedder = make_embedder(s)
    say = print if args.verbose else None
    stats = index_vault(vault, store, embedder, chunk_chars=s.chunk_chars, progress=say)
    st = store.stats()
    print(
        f"{vault}: {stats.summary()}. Index now holds {st['notes']} notes, {st['chunks']} chunks."
    )
    for err in stats.errors:
        print("  error:", err, file=sys.stderr)
    if args.watch:
        print("Watching for changes (Ctrl+C to stop)...")
        with contextlib.suppress(KeyboardInterrupt):
            watch_vault(
                vault,
                store,
                embedder,
                chunk_chars=s.chunk_chars,
                on_update=lambda x: print("  update:", x.summary(), flush=True),
            )
    return 0


def _searcher(s: Settings, store: Store, with_chat: bool = False):  # type: ignore[no-untyped-def]
    from .search import Searcher

    return Searcher(store, make_embedder(s), make_chat(s) if with_chat else None)


def cmd_search(args: argparse.Namespace, s: Settings) -> int:
    store = Store(s.db_path)
    searcher = _searcher(s, store, with_chat=args.rerank == "llm")
    for i, h in enumerate(
        searcher.search(args.query, k=args.k, mode=args.mode, rerank=args.rerank), 1
    ):
        print(f"{i}. {h.citation}  score={h.score:.4f}  {h.signals}")
        if args.show:
            print("   " + h.chunk.text[:200].replace("\n", " "))
    return 0


def cmd_ask(args: argparse.Namespace, s: Settings) -> int:
    from .answer import answer_question

    store = Store(s.db_path)
    if store.stats()["chunks"] == 0:
        print("The index is empty. Run: notes index PATH", file=sys.stderr)
        return 1
    chat = make_chat(s)
    ans = answer_question(args.question, _searcher(s, store), chat, k=args.k)
    if args.json:
        print(
            json.dumps(
                {"answer": ans.text, "citations": [c.__dict__ for c in ans.citations]}, indent=2
            )
        )
        return 0
    print(ans.text)
    if ans.citations:
        print("\nSources:")
        vault = _vault(s, store, None)
        for c in ans.citations:
            print(f"  [{c.number}] {c.ref}  ({vault / c.path}:{c.line})")
    return 0


def cmd_todo(args: argparse.Namespace, s: Settings) -> int:
    from .tools import find_todos

    store = Store(s.db_path)
    todos = find_todos(_vault(s, store, args.vault))
    for t in todos:
        print(t.render())
    print(f"\n{len(todos)} open item(s).")
    return 0


def cmd_brief(args: argparse.Namespace, s: Settings) -> int:
    from .tools import daily_brief

    store = Store(s.db_path)
    today = date.fromisoformat(args.today) if args.today else None
    chat = None if args.no_llm else make_chat(s)
    print(daily_brief(_vault(s, store, args.vault), chat, days=args.days, today=today))
    return 0


def cmd_summarize(args: argparse.Namespace, s: Settings) -> int:
    from .tools import summarize_note

    store = Store(s.db_path)
    print(summarize_note(_vault(s, store, args.vault), store, make_chat(s), args.note))
    return 0


def cmd_draft(args: argparse.Namespace, s: Settings) -> int:
    from .tools import draft_note

    store = Store(s.db_path)
    vault = _vault(s, store, None)
    s.vault = vault
    out = s.resolved_output_dir()
    path = draft_note(_searcher(s, store), make_chat(s), out, args.topic, k=args.k)
    print(f"Draft written to {path}")
    return 0


def cmd_serve(args: argparse.Namespace, s: Settings) -> int:
    import uvicorn

    from .web import create_app

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            "Refusing to bind a non-loopback address: this UI exposes your notes.", file=sys.stderr
        )
        return 2
    store = Store(s.db_path)
    vault = _vault(s, store, None)
    s.vault = vault
    app = create_app(vault, _searcher(s, store), make_chat(s), s.resolved_output_dir(), s.top_k)
    print(f"Notes Assistant on http://{args.host}:{args.port}  (vault: {vault})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_eval(args: argparse.Namespace, s: Settings) -> int:
    from .evaluate import run_eval

    store = Store(s.db_path)
    report = run_eval(
        Path(args.questions), store, s, answers=not args.retrieval_only, llm_rerank=args.llm_rerank
    )
    print(report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="notes", description="Ask your own notes, locally.")
    sub = p.add_subparsers(dest="cmd", required=True)

    x = sub.add_parser("index", help="index (or re-index) a folder of Markdown notes")
    x.add_argument("path")
    x.add_argument("--watch", action="store_true", help="keep running and re-index on change")
    x.add_argument("-v", "--verbose", action="store_true")
    x.set_defaults(fn=cmd_index)

    x = sub.add_parser("ask", help="answer a question with citations")
    x.add_argument("question")
    x.add_argument("-k", type=int, default=6)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_ask)

    x = sub.add_parser("search", help="show retrieval results only (no LLM)")
    x.add_argument("query")
    x.add_argument("-k", type=int, default=6)
    x.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="hybrid")
    x.add_argument("--rerank", choices=["none", "features", "llm"], default="features")
    x.add_argument("--show", action="store_true", help="print a snippet of each hit")
    x.set_defaults(fn=cmd_search)

    x = sub.add_parser("todo", help="list open TODOs across the vault")
    x.add_argument("--vault")
    x.set_defaults(fn=cmd_todo)

    x = sub.add_parser("brief", help="daily brief from recent notes")
    x.add_argument("--days", type=int, default=3)
    x.add_argument("--today", help="pretend today is YYYY-MM-DD")
    x.add_argument("--vault")
    x.add_argument("--no-llm", action="store_true", help="extractive brief without a model")
    x.set_defaults(fn=cmd_brief)

    x = sub.add_parser("summarize", help="summarise one note (path, file name or title)")
    x.add_argument("note")
    x.add_argument("--vault")
    x.set_defaults(fn=cmd_summarize)

    x = sub.add_parser("draft", help="draft a new note into the output folder (Inbox)")
    x.add_argument("topic")
    x.add_argument("-k", type=int, default=6)
    x.set_defaults(fn=cmd_draft)

    x = sub.add_parser("serve", help="local web chat UI")
    x.add_argument("--host", default="127.0.0.1")
    x.add_argument("--port", type=int, default=8765)
    x.set_defaults(fn=cmd_serve)

    x = sub.add_parser("eval", help="retrieval and citation evaluation on a question set")
    x.add_argument("--questions", default="eval/questions.json")
    x.add_argument("--retrieval-only", action="store_true")
    x.add_argument("--llm-rerank", action="store_true", help="also score the slow LLM reranker")
    x.set_defaults(fn=cmd_eval)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()
    try:
        return int(args.fn(args, Settings()))
    except LLMUnavailable as exc:
        print(f"{exc}\nIs Ollama running? Try: ollama serve", file=sys.stderr)
        return 3
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
