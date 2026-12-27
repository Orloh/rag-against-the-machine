# Plan 001 — Lexical Retrieval MVP

## Context and goal

Implement the mandatory lexical retrieval pipeline end-to-end:

```
corpus -> chunking -> tokenization -> inverted index -> BM25F retrieval -> JSON output
```

This plan covers everything needed to produce valid `StudentSearchResults` outputs for the public datasets and to measure local recall@5 against the ground truth. Generation (`answer` / `answer_dataset`) and all bonuses are out of scope.

## Non-goals

- No Qwen generation, no prompt assembly, no token-budget fitting.
- No semantic embeddings, hybrid retrieval, caching, HTTP API, or incremental indexing.
- No changes to the subject PDF, datasets, corpus, or moulinette binary.
- `answer` and `answer_dataset` may exist only as clean, explicit "not implemented yet" placeholders.

## Constraints and invariants

- Python 3.10+, **uv only** (`pyproject.toml` + `uv.lock` at root).
- CLI via **Python Fire**, runnable as `uv run python -m src <command>`.
- **Pydantic** for every model exchanged between stages.
- **tqdm** progress bars for indexing and dataset processing.
- All paths are CLI arguments; nothing hard-coded.
- Every emitted source span must satisfy:
  - `file_path` verbatim relative to project root: `data/raw/vllm-0.10.1/...`
  - `0 <= first_character_index <= last_character_index <= len(raw_file_text)`
  - `last_character_index - first_character_index <= 2000`
  - Offsets are character offsets into the raw file.
  - Use **half-open intervals `[first, last)`** for all internal math.
- Deterministic result ordering: score descending, then `file_path` ascending, then `first_character_index` ascending.
- Indexing must complete in <= 5 minutes for the whole corpus.
- Retrieval must complete in <= 90 seconds for 200 questions, loading the index once per `search_dataset` run.
- Never import or call the moulinette inside `src/`.
- No unhandled tracebacks and no partially written output files.

## Design

### Module boundaries

```
src/
  __init__.py
  __main__.py          # Fire entry point
  cli.py               # command wiring only
  models.py            # required Pydantic models
  chunking.py          # Python AST, Markdown, text fallback chunkers
  tokenizer.py         # shared code-aware tokenizer
  index.py             # index build/load/persist
  retrieval.py         # BM25F scorer + top-k search
  evaluate.py          # IoU + recall@k reporting
```

Service/orchestration classes do not have to be Pydantic; everything crossing a stage boundary does.

### Chunk record schema (internal)

Each chunk is one JSON line in `chunks.jsonl`:

```json
{
  "chunk_id": 0,
  "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
  "first_character_index": 0,
  "last_character_index": 1200,
  "kind": "markdown",
  "heading_path": ["LoRA Adapters", "Serving"],
  "identifiers": [],
  "docstring": "",
  "body": "<raw span text>",
  "path_tokens": ["docs", "features", "lora", "md"],
  "content_hash": "<sha256 of body>"
}
```

- `kind` is one of `python`, `markdown`, `text`.
- `body` is the exact raw text of the span (needed later for generation).
- `identifiers`, `docstring`, and `heading_path` are enrichment fields for BM25F.
- `path_tokens` are derived from `file_path`.
- `content_hash` is the deterministic SHA-256 hex digest of `body`, used for
  deduplication, cache keys, and incremental invalidation.

### Offset semantics

- All offsets are character offsets into the raw file.
- All intervals are half-open: `[first_character_index, last_character_index)`.
- Width is always `last_character_index - first_character_index`.
- Never emit an empty span (`first == last`) or a span wider than `--max_chunk_size`.
- Offsets must be valid within the raw file bounds, even if enrichment text extends beyond the span.

### Tokenizer

One tokenizer, used identically at index and query time.

Pipeline:

1. Extract candidate tokens with a permissive identifier regex:
   `[A-Za-z_][A-Za-z0-9_]*` plus alphanumeric runs for config/JSON keys.
2. For each candidate, emit:
   - the raw token (lowercased for matching),
   - `snake_case` / `camelCase` / `UPPER_SNAKE` split parts,
   - dunder-stripped variants (`__init__` -> `init`).
3. For file paths, split on `/`, `.`, `-`, and `_` to produce path tokens.
4. Drop punctuation-only and empty tokens.
5. Do **not** use a prose stopword list; code words like `self`, `def`, and `return` are allowed.
6. Tag each token with the field it came from (`identifier`, `signature`, `docstring`, `body`, `heading_path`, `path`) so BM25F can weight them.

### Index persistence format

Persist under `data/processed/index/`:

- `manifest.json` — index version/hash, chunker/tokenizer/scorer versions, corpus
  stats, timestamps, and per-file source hashes (`files`: relative path -> SHA-256
  of raw file bytes) for cache invalidation and incremental indexing.
- `chunks.jsonl` — one chunk record per line.
- `postings.json` — inverted index mapping each term to its postings list.

Write atomically: build in a temporary directory, then rename into place. A failed index run must never leave a partial or corrupt index.

### Scoring

Implement BM25F over field-tagged term frequencies:

- Code chunks: `identifier` 4.0, `signature` 3.0, `docstring` 2.0, `body` 1.0, `path` 1.5.
- Markdown chunks: `heading_path` 3.0, `body` 1.0, `path` 1.5.
- `k1 = 1.5`, `b = 0.75`.
- Field weights are initial values; tune only with `evaluate` after the baseline works.

### Future-proofing for bonuses

Keep plan 001 mandatory-only (do not implement bonuses yet), but preserve these
hooks so later bonus plans do not require rework:

- Persist deterministic version/hash metadata (`manifest.json`) and per-file/per-chunk
  hashes for cache invalidation and incremental indexing.
- Keep raw `body` and enrichment fields so the semantic embedding text contract can
  be defined later without re-chunking or re-reading the corpus.
- Keep chunker, tokenizer, and scorer boundaries modular so hybrid/vector scoring can
  be added alongside BM25F without rewriting indexing or retrieval plumbing.
- Keep the persistence layout extensible: future vector index files can sit beside
  `postings.json` under `data/processed/index/`; lexical retrieval must not assume it
  is the only index.
- Document cache-key inputs now: query, `k`, and index version/hash (plus model/config
  version for semantic caches later).

### CLI and output naming

Required commands in this plan:

- `index --max_chunk_size <int>`
- `search <query> --k <int>`
- `search_dataset --dataset_path <path> --k <int> --save_directory <dir>`
- `evaluate --student_search_results_path <path> --dataset_path <path>`

`search_dataset` writes:

```
<save_directory>/<dataset_basename>.json
```

Example:

```
data/output/search_results/UnansweredQuestions/dataset_docs_public.json
```

`answer` and `answer_dataset` are placeholders that print a clean "not implemented yet" message and exit non-zero without traceback.

### Evaluation

- Match rule: same verbatim `file_path` AND IoU of half-open char ranges >= 0.05.
- Classify docs vs code by ground-truth source path: any source under `.../docs/...` counts as docs; otherwise code.
- Report recall@1, @3, @5, @10 per class, plus per-question details for debugging.

## Task breakdown

### Task 0 — Docs alignment

Update `docs/02-architecture.md` and `summary.md` only:

- Fix wording: "two mandatory structure-aware strategies plus a plain-text fallback."
- Document the half-open offset convention.
- Document the persistence file names and schemas.
- Add a one-line pointer in `summary.md` to `docs/02-architecture.md`.

**Verification:** docs read cleanly; no code changes.

### Task 1 — Project scaffold

Create:

- `pyproject.toml` with `pydantic`, `fire`, `tqdm`, and dev deps `pytest`, `flake8`, `mypy`.
- `uv.lock`.
- `src/__init__.py`, `src/__main__.py`.
- `Makefile` with `install`, `run`, `debug`, `clean`, `lint`.
- README skeleton with required section headings.

**Verification:** all four AGENTS commands pass:

```
uv sync
uv run pytest
uv run flake8 .
uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
```

### Task 2 — Pydantic models

Implement `src/models.py` with the exact required models.

**Verification:** tests cover serialization, inheritance, and field-name differences (`sources` vs `retrieved_sources`).

### Task 3 — Chunkers

Implement in `src/chunking.py`:

- Python AST chunker for `.py`.
- Markdown chunker for `.md`.
- Plain-text fallback for everything else.
- Skip rules for binaries, images, `.git`, and other non-text files.
- Recursive splitting for oversized units.
- Enrichment fields: `heading_path`, `identifiers`, `docstring`, `path_tokens`.

**Verification:** tests prove every chunk satisfies the offset and size invariants, and that fenced code blocks and tables are never split.

### Task 4 — Tokenizer

Implement `src/tokenizer.py` exactly as specified above.

**Verification:** parity tests prove the same input produces the same tokens at index and query time.

### Task 5 — Index build/load

Implement `src/index.py`:

- Walk the corpus deterministically (sorted paths).
- Build chunk records (including per-chunk `content_hash`) and postings.
- Persist `manifest.json` (with per-file source hashes), `chunks.jsonl`,
  `postings.json` atomically.
- Load the index once per `search_dataset` run.

**Verification:** indexing the full corpus completes within 5 minutes; a failed run leaves no partial index; manifest and chunk records contain deterministic hashes.

### Task 6 — Retrieval

Implement `src/retrieval.py`:

- BM25F scorer over field-tagged term frequencies.
- Deterministic score/path/offset ordering.
- `search` and `search_dataset` commands.

**Verification:**

- Empty query returns an empty result list.
- `k=0` returns an empty result list with `k: 0`.
- Missing index produces a clean user-facing error, no traceback.
- `search_dataset` writes the correct output filename and schema.

### Task 7 — Evaluate

Implement `src/evaluate.py`:

- IoU calculation on half-open intervals.
- Recall@k per question and per class.
- Docs/code classification by ground-truth source path.
- Clean errors for missing or malformed files.

**Verification:** unit tests cover IoU edge cases and recall math; the command runs against the public datasets.

### Task 8 — Baseline + tuning

Run:

```
uv run python -m src index --max_chunk_size 2000
uv run python -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions
uv run python -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions
uv run python -m src evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
uv run python -m src evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json
```

Record recall@5 docs/code and timings.

**Verification:**

- Docs recall@5 >= 80%.
- Code recall@5 >= 50%.
- Retrieval for 200 questions <= 90 seconds.

If below target, iterate only on chunking, tokenizer, and field weights — not on adding new retrieval methods.

### Task 9 — README and performance notes

Document in `README.md`:

- Baseline recall@5 for docs and code.
- Indexing and retrieval timings.
- Chunking and tokenization trade-offs.
- Design decisions and challenges.

**Verification:** README contains the required sections and reflects actual measured numbers.
