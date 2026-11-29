"""Evaluation: retrieval hit-rate / MRR per search setting, and answer citation accuracy."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .answer import answer_question
from .config import Settings
from .llm import make_chat, make_embedder
from .search import Searcher
from .store import Store

NOT_FOUND_RE = re.compile(
    r"(could not|couldn't|can't|cannot|unable to) find|not (mentioned|in the)|no information", re.I
)


def _norm(text: str) -> str:
    """Lowercase and drop spaces so '50 g' matches '50g'."""
    return re.sub(r"\s+", "", text.lower())


@dataclass
class Question:
    q: str
    expected: list[str]  # vault-relative paths; empty list = not answerable from the notes
    keywords: list[str]
    set: str = "direct"


def load_questions(path: Path) -> list[Question]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        Question(d["q"], d.get("expected", []), d.get("keywords", []), d.get("set", "direct"))
        for d in data
    ]


def retrieval_metrics(ranked_paths: list[list[str]], questions: list[Question]) -> dict[str, float]:
    hit1 = hit3 = hit5 = mrr = 0.0
    n = 0
    for paths, q in zip(ranked_paths, questions, strict=True):
        if not q.expected:
            continue
        n += 1
        notes = list(dict.fromkeys(paths))
        rank = next((i for i, p in enumerate(notes, 1) if p in q.expected), None)
        if rank:
            hit1 += rank <= 1
            hit3 += rank <= 3
            hit5 += rank <= 5
            mrr += 1 / rank
    n = max(n, 1)
    return {"hit@1": hit1 / n, "hit@3": hit3 / n, "hit@5": hit5 / n, "mrr": mrr / n}


def run_eval(
    questions_path: Path,
    store: Store,
    settings: Settings,
    *,
    answers: bool = True,
    llm_rerank: bool = False,
    out_dir: Path = Path("eval"),
) -> str:
    questions = load_questions(questions_path)
    embedder = make_embedder(settings)
    chat = make_chat(settings)
    searcher = Searcher(store, embedder, chat)
    configs: list[tuple[str, dict[str, Any]]] = [
        ("BM25 only", {"mode": "bm25", "rerank": "none"}),
        ("Vector only", {"mode": "vector", "rerank": "none"}),
        ("Hybrid (RRF)", {"mode": "hybrid", "rerank": "none"}),
        ("Hybrid + feature rerank (default)", {"mode": "hybrid", "rerank": "features"}),
    ]
    if llm_rerank:
        configs.append(("Hybrid + LLM rerank", {"mode": "hybrid", "rerank": "llm"}))

    results: dict[str, Any] = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "questions": len(questions),
        "answerable": sum(1 for q in questions if q.expected),
        "embed_model": embedder.name,
        "chat_model": chat.name,
        "retrieval": {},
    }
    subsets = sorted({q.set for q in questions if q.expected})
    results["subsets"] = {name: sum(q.set == name for q in questions) for name in subsets}
    for name, kw in configs:
        t0 = time.perf_counter()
        ranked = [[h.chunk.path for h in searcher.search(q.q, k=8, **kw)] for q in questions]
        elapsed = time.perf_counter() - t0
        m: dict[str, Any] = retrieval_metrics(ranked, questions)
        m["ms_per_query"] = 1000 * elapsed / len(questions)
        for sub_name in subsets:
            idx = [i for i, q in enumerate(questions) if q.set == sub_name]
            m[sub_name] = retrieval_metrics([ranked[i] for i in idx], [questions[i] for i in idx])
        results["retrieval"][name] = m

    if answers:
        rows: list[dict[str, Any]] = []
        for q in questions:
            t0 = time.perf_counter()
            ans = answer_question(q.q, searcher, chat, k=settings.top_k)
            secs = time.perf_counter() - t0
            cited = ans.cited_paths
            text = ans.text.lower()
            rows.append(
                {
                    "q": q.q,
                    "expected": q.expected,
                    "cited": cited,
                    "model_cited": list(
                        dict.fromkeys(c.path for c in ans.citations if not c.inferred)
                    ),
                    "answerable": bool(q.expected),
                    "cited_expected": bool(set(cited) & set(q.expected)),
                    "precision": (
                        len([c for c in cited if c in q.expected]) / len(cited) if cited else 0.0
                    ),
                    "keyword_hit": all(_norm(k) in _norm(text) for k in q.keywords)
                    if q.keywords
                    else None,
                    "said_not_found": bool(NOT_FOUND_RE.search(ans.text)),
                    "seconds": round(secs, 2),
                    "answer": ans.text,
                }
            )
        ans_rows = [r for r in rows if r["answerable"]]
        kw_rows = [r for r in ans_rows if r["keyword_hit"] is not None]
        neg = [r for r in rows if not r["answerable"]]
        results["answers"] = {
            "citation_accuracy": sum(r["cited_expected"] for r in ans_rows) / max(len(ans_rows), 1),
            "model_citation_accuracy": sum(
                bool(set(r["model_cited"]) & set(r["expected"])) for r in ans_rows
            )
            / max(len(ans_rows), 1),
            "citation_precision": sum(r["precision"] for r in ans_rows) / max(len(ans_rows), 1),
            "uncited_answers": sum(1 for r in ans_rows if not r["cited"]),
            "keyword_accuracy": sum(bool(r["keyword_hit"]) for r in kw_rows) / max(len(kw_rows), 1),
            "unanswerable_declined": f"{sum(r['said_not_found'] for r in neg)}/{len(neg)}",
            "avg_seconds": sum(r["seconds"] for r in rows) / max(len(rows), 1),
        }
        results["answer_rows"] = rows

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return format_report(results)


def format_report(r: dict[str, Any]) -> str:
    lines = [
        f"Eval run {r['date']} | {r['questions']} questions ({r['answerable']} answerable) | "
        f"embed={r['embed_model']} chat={r['chat_model']}",
        "",
        "| Retrieval setting | Hit@1 | Hit@3 | Hit@5 | MRR | "
        + " | ".join(f"Hit@1 {s} ({n})" for s, n in r["subsets"].items())
        + " | ms/query |",
        "|---|---|---|---|---|" + "---|" * len(r["subsets"]) + "---|",
    ]
    for name, m in r["retrieval"].items():
        per = " | ".join(f"{m[s]['hit@1']:.2f}" for s in r["subsets"])
        lines.append(
            f"| {name} | {m['hit@1']:.2f} | {m['hit@3']:.2f} | {m['hit@5']:.2f} | "
            f"{m['mrr']:.2f} | {per} | {m['ms_per_query']:.0f} |"
        )
    if "answers" in r:
        a = r["answers"]
        lines += [
            "",
            "| Answer metric | Value |",
            "|---|---|",
            f"| Citation accuracy (cites an expected note) | {a['citation_accuracy']:.2f} |",
            f"| Same, counting only citations the model wrote itself | "
            f"{a['model_citation_accuracy']:.2f} |",
            f"| Citation precision (share of cited notes that are expected) | "
            f"{a['citation_precision']:.2f} |",
            f"| Answerable questions with no citation | {a['uncited_answers']} |",
            f"| Keyword accuracy (answer contains key facts) | {a['keyword_accuracy']:.2f} |",
            f"| Unanswerable questions declined | {a['unanswerable_declined']} |",
            f"| Avg seconds per answer | {a['avg_seconds']:.1f} |",
        ]
    return "\n".join(lines)
