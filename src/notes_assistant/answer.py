"""Retrieval-augmented answers with numbered citations back to note and heading."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import ChatModel
from .search import Hit, Searcher, terms

SYSTEM = (
    "You are a private assistant that answers ONLY from the user's own notes, given as numbered "
    "sources. Rules: 1) Use only facts from the sources. 2) After every sentence that uses a "
    "source, cite it with its number in square brackets, like [1] or [2][3]. 3) If the sources "
    "do not contain the answer, say you could not find it in the notes. 4) Be concise: a short "
    "paragraph or a few bullet points."
)

CITE_RE = re.compile(r"\[(\d{1,2})\]")


@dataclass
class Citation:
    number: int
    path: str
    title: str
    heading: str
    anchor: str
    line: int
    inferred: bool = False  # added by attribution, not written by the model

    @property
    def ref(self) -> str:
        return f"{self.path}#{self.anchor}" if self.anchor else self.path


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    sources: list[Hit] = field(default_factory=list)
    model: str = ""

    @property
    def cited_paths(self) -> list[str]:
        return list(dict.fromkeys(c.path for c in self.citations))


def format_sources(hits: list[Hit], max_chars: int = 1100) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        c = h.chunk
        where = f"{c.title} > {c.heading}" if c.heading else c.title
        date = f" (dated {c.note_date})" if c.note_date else ""
        blocks.append(f"[{i}] {where}{date}\n{c.text[:max_chars]}")
    return "\n\n".join(blocks)


def extract_citations(text: str, hits: list[Hit]) -> list[Citation]:
    out: dict[int, Citation] = {}
    for m in CITE_RE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= len(hits) and n not in out:
            c = hits[n - 1].chunk
            out[n] = Citation(n, c.path, c.title, c.heading, c.anchor, c.start_line)
    return [out[n] for n in sorted(out)]


SENTENCE_SPLIT_RE = re.compile(r"((?<=[.!?])[ \t]+|\n+)")


def attribute_sentences(text: str, hits: list[Hit], threshold: float = 0.5) -> tuple[str, set[int]]:
    """Small models often forget to cite. For each uncited sentence, add the source whose words
    overlap it most, if at least `threshold` of the sentence's content words appear in it.
    Line breaks and bullets are kept as they are."""
    if not hits:
        return text, set()
    source_terms = [terms(f"{h.chunk.title} {h.chunk.heading} {h.chunk.text}") for h in hits]
    added: set[int] = set()
    parts = SENTENCE_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):  # even indices are sentences, odd are separators
        sentence = parts[i]
        words = terms(sentence)
        if CITE_RE.search(sentence) or len(words) < 3:
            continue
        scores = [len(words & st) / len(words) for st in source_terms]
        best = max(range(len(hits)), key=lambda j: scores[j])
        if scores[best] >= threshold:
            parts[i] = f"{sentence.rstrip()} [{best + 1}]"
            added.add(best + 1)
    return "".join(parts), added


def strip_invalid_citations(text: str, n_sources: int) -> str:
    return CITE_RE.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= n_sources else "", text)


def answer_question(
    question: str,
    searcher: Searcher,
    chat: ChatModel,
    *,
    k: int = 6,
    attribute: bool = True,
    **search_kwargs: object,
) -> Answer:
    hits = searcher.search(question, k=k, **search_kwargs)  # type: ignore[arg-type]
    if not hits:
        return Answer(
            question, "I could not find anything about this in your notes.", model=chat.name
        )
    prompt = f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}\n\nAnswer with citations:"
    raw = chat.complete(SYSTEM, prompt)
    text = strip_invalid_citations(raw, len(hits))
    model_cited = {c.number for c in extract_citations(text, hits)}
    if attribute:
        text, _ = attribute_sentences(text, hits)
    citations = extract_citations(text, hits)
    for c in citations:
        c.inferred = c.number not in model_cited
    return Answer(question, text, citations, hits, chat.name)
