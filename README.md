# notes-assistant

Ask questions about your own Markdown notes and get answers with citations, using a local LLM, so your notes never leave your laptop.

![Notes Assistant web chat answering a question from the sample vault, with a citation to the note and heading](docs/screenshot.png)

*Real screenshot of `notes serve` on the bundled synthetic sample vault, answered by llama3.2:3b running in Ollama.*

## Features

- **Incremental indexing** of a folder of Markdown files or an Obsidian vault. Only changed files are re-read, and only changed chunks are re-embedded (embeddings are cached by content hash). `--watch` re-indexes on every save.
- **Obsidian aware**: YAML front matter, `tags:` plus inline `#tags`, `[[wikilinks]]` (with `|alias` and `#heading`), headings inside code fences ignored, hidden folders like `.obsidian` skipped.
- **Chunking by heading**: every chunk keeps its heading path (`Trip > Day by day > Day 2`) and line number.
- **Local store**: one SQLite file. FTS5 gives BM25 keyword search, float32 embeddings sit in the same database.
- **Hybrid search**: BM25 and vector results fused with Reciprocal Rank Fusion, then reranked (a fast feature reranker by default, an optional LLM reranker).
- **Answers with citations** that link to the exact note and heading. If the small model forgets to cite a sentence, a word-overlap attribution step adds the citation and marks it as inferred.
- **Assistant tools**: daily brief from recent notes, open TODOs (`- [ ]`, `TODO:`, due dates like `📅 2026-12-05`), summarize a note, draft a new note into an Inbox folder.
- **CLI and a small web chat** on `127.0.0.1`.
- **Optional cloud model** for answers, off by default.

## Quick start

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) with two models pulled.

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text

git clone <this repo> notes-assistant && cd notes-assistant
uv sync

uv run notes index sample-vault                 # builds data/index.db
uv run notes ask "When is the garden water tap switched off?"
uv run notes todo
uv run notes brief --today 2026-11-21 --days 5  # the sample vault's daily notes are from Nov 2026
uv run notes summarize "Lisbon Trip Plan"
uv run notes draft "Winter checklist for the community garden"   # writes sample-vault/Inbox/...
uv run notes serve                              # http://127.0.0.1:8765
```

Point it at your own vault with `uv run notes index ~/path/to/vault` (add `--watch` to keep it fresh). Later commands remember the indexed folder.

Example output from the run above:

```text
$ uv run notes ask "When is the shared water tap in the community garden switched off, and why?"
The shared water tap in the community garden is switched off from 1 November to 31 March to prevent the pipe from freezing [1].

Sources:
  [1] Projects/Community Garden.md#Water and compost  (.../sample-vault/Projects/Community Garden.md:15)
```

Other commands: `notes search "query" --mode bm25|vector|hybrid --rerank none|features|llm --show` shows retrieval only, and `notes eval` runs the evaluation below.

## How it works

```mermaid
flowchart LR
    V[Markdown vault] -->|changed files only| P[Parse: front matter, tags, wikilinks]
    P --> C[Chunk by heading]
    C -->|new chunk hashes| E[nomic-embed-text via Ollama]
    C --> F[(SQLite FTS5<br/>BM25)]
    E --> S[(SQLite<br/>embeddings)]
    Q[Question] --> F
    Q --> E2[query embedding] --> S
    F --> R[RRF fusion]
    S --> R
    R --> RR[Rerank<br/>features or LLM]
    RR --> L[llama3.2:3b<br/>numbered sources]
    L --> A[Answer with citations<br/>note#heading]
    W[watchfiles] -.->|on save| P
```

1. **Index.** Each note is parsed, split at headings (long sections are split again at paragraph breaks) and embedded with the title, heading path and tags prepended. The store keeps the file mtime and SHA-256, so a second `notes index` with no changes does no work.
2. **Retrieve.** The question goes to BM25 (FTS5, title and heading columns weighted higher) and to cosine similarity over all chunk vectors. The two rankings are merged with RRF (k=60), then reranked. At most two chunks per note are kept so the context covers more notes.
3. **Answer.** The top 6 chunks are given to the model as numbered sources with strict rules: use only the sources, cite with `[n]`, say so when the answer is missing. Invalid citation numbers are removed, and each citation is mapped back to `path#heading` and a line number.

## Evaluation

Run on 2026-11-29 on an Apple Silicon Mac, `uv run notes eval --llm-rerank`, over [`eval/questions.json`](eval/questions.json) and the bundled [`sample-vault/`](sample-vault) (32 invented notes, 115 chunks). Models: `nomic-embed-text` for embeddings, `llama3.2:3b` for answers, both in Ollama. Full per-question output is in [`eval/results.json`](eval/results.json).

The question set has three parts: 29 **direct** questions that reuse words from the note, 16 **paraphrase** questions written to avoid the note's wording ("Which months can't I use the hose at the allotment?"), and 4 **unanswerable** questions. A retrieval hit means the expected note appears among the top results.

| Retrieval setting | Hit@1 | Hit@3 | Hit@5 | MRR | Hit@1 direct (29) | Hit@1 paraphrase (16) | ms/query |
|---|---|---|---|---|---|---|---|
| BM25 only | 0.78 | 0.84 | 0.91 | 0.83 | 0.97 | 0.44 | 0 |
| Vector only | 0.91 | 0.98 | 0.98 | 0.94 | 0.97 | 0.81 | 7 |
| Hybrid (RRF) | 0.91 | 0.93 | 0.98 | 0.93 | 1.00 | 0.75 | 8 |
| Hybrid + feature rerank (default) | 0.89 | 0.96 | 1.00 | 0.93 | 0.97 | 0.75 | 8 |
| Hybrid + LLM rerank | 0.91 | 0.98 | 0.98 | 0.94 | 1.00 | 0.75 | 858 |

| Answer metric (45 answerable + 4 unanswerable questions) | Value |
|---|---|
| Citation accuracy (answer cites an expected note) | 0.96 |
| Same, counting only citations the model wrote itself | 0.91 |
| Citation precision (share of cited notes that are expected) | 0.93 |
| Answerable questions with no citation at all | 1 |
| Keyword accuracy (answer contains the key fact) | 0.96 |
| Unanswerable questions declined | 4/4 |
| Average seconds per answer | 0.7 |

What this says, honestly:

- **Hybrid search does not beat vector-only search here.** On paraphrased questions BM25 hurts (0.44 Hit@1) and fusing it in pulls hybrid below vectors alone (0.75 vs 0.81). On direct questions hybrid is best (1.00). The feature reranker does not improve Hit@1 or MRR on this set; it only lifts Hit@5 to 1.00, which matters because the model sees the top 6 chunks. The LLM reranker matches vector-only on MRR at about 100 times the latency, and its numbers move slightly between runs.
- The defaults stay hybrid + feature rerank because real notes are full of names, numbers and exact terms where keyword search helps, and because Hit@5 is what feeds the answer. That reasoning is not proven by this small set.
- **The set is small and easy.** 32 short notes on distinct topics is far kinder than a real vault with thousands of overlapping notes. Treat these numbers as a regression check, not as a benchmark.
- The attribution step raises citation accuracy from 0.91 to 0.96 by adding citations the model forgot. Those are marked `inferred` in the API and JSON output.
- One label was corrected after inspecting the first run: the Spanish practice question also accepts `People/Contacts Overview.md`, which states the same fact.
- Tool output is not scored. In manual runs the draft and brief tools sometimes add facts the notes do not support, for example a currency symbol or listing a task that is already checked off. Always review drafts.

## Privacy

- **Everything runs locally by default.** Embeddings and answers come from Ollama on `localhost:11434`. The index is a single SQLite file under `data/` (gitignored).
- **Read only on your notes.** The indexer and tools only read. The single write path is `notes draft`, which creates a *new* file inside the configured output folder (`Inbox/` by default), never overwrites (it adds ` (2)`), strips path separators from titles and checks the final path stays inside that folder.
- **The web UI is local only.** `notes serve` refuses to bind anything except a loopback address, the server rejects requests whose `Host` header is not `127.0.0.1`/`localhost` (a guard against DNS rebinding), and the note viewer refuses paths outside the vault.
- **Cloud is opt-in.** Answers use a cloud model only when you set both `NOTES_LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`. A key alone does nothing. When enabled, the question and the retrieved note excerpts are sent to the provider; embeddings still stay local.
- **No telemetry**, no analytics, no network calls besides Ollama (and the cloud model if you turned it on).
- This repo was built and tested only on the synthetic `sample-vault/`. Every name and number in it is invented.

## Configuration

Environment variables (or a local `.env`, see [`.env.example`](.env.example)):

| Variable | Default | Meaning |
|---|---|---|
| `NOTES_DB` | `data/index.db` | Index location |
| `NOTES_OUTPUT_DIR` | `Inbox` | Where drafts go (relative to the vault, or absolute) |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `NOTES_CHAT_MODEL` | `llama3.2:3b` | Answer model |
| `NOTES_EMBED_MODEL` | `nomic-embed-text` | Embedding model (changing it re-embeds everything) |
| `NOTES_LLM_PROVIDER` | `ollama` | Set to `anthropic` to opt in to the cloud |
| `NOTES_CLOUD_MODEL` | `claude-haiku-4-5` | Cloud model id |

## Development

```bash
uv sync
uv run pytest -q                    # 49 tests; the one Ollama test skips itself when Ollama is down
uv run pytest -q -m "not integration"
uv run ruff check . && uv run ruff format --check . && uv run mypy src
```

Unit tests use a hashing bag-of-words embedder and a scripted chat model, so they run offline in about a second. CI runs lint, types and tests on GitHub Actions.

## Limitations

- Vector search is brute force in NumPy. That is instant for thousands of chunks; past roughly 100k chunks an ANN index (sqlite-vec, LanceDB) would be the next step.
- No cross-encoder reranker, to avoid extra model downloads. The feature reranker is a heuristic.
- A 3B model follows the citation format most of the time, not always, and can still misread a source. Citations tell you where to check; they are not a guarantee.
- The note viewer renders a small subset of Markdown. Tables, images and callouts show as text.
- The watcher re-runs the incremental indexer on any change; it does not stream partial updates to an already running `notes serve` process (restart it, or run the watcher in the same process in a future version).
- English stop words and stemming only.

## Roadmap

- Run the watcher inside `notes serve` so the UI always sees fresh notes.
- Use the wikilink graph during retrieval (pull in linked notes as extra context).
- A larger, harder eval set with overlapping notes, and answer faithfulness scoring.
- Optional sqlite-vec backend for large vaults.
- Streaming answers in the web UI.

## Credits

Built on [Ollama](https://ollama.com), [SQLite FTS5](https://www.sqlite.org/fts5.html), [NumPy](https://numpy.org), [FastAPI](https://fastapi.tiangolo.com) and [Uvicorn](https://www.uvicorn.org), [watchfiles](https://github.com/samuelcolvin/watchfiles), [PyYAML](https://pyyaml.org) and [HTTPX](https://www.python-httpx.org). Models: Meta's Llama 3.2 3B and Nomic's nomic-embed-text. Reciprocal Rank Fusion follows Cormack, Clarke and Büttcher (2009).

## License

MIT, see [LICENSE](LICENSE).
