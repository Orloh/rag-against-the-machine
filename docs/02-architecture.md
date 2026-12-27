# Architecture

## Pipeline and Module Boundaries

The required end-to-end flow is:

```
corpus -> chunking -> indexing -> retrieval -> augmentation -> generation -> JSON
```

Suggested module boundaries under `src/` (run `uv run python -m src` as the entry
point):

- `models.py` — Pydantic models exchanged between stages (see below).
- `chunking/` — Python AST/structure chunker and Markdown/text chunker, returning
  chunk spans with raw-file offsets and enriched searchable text.
- `tokenizer.py` — code-aware tokenizer shared identically by indexing and query
  time.
- `index.py` — corpus ingestion, chunk metadata, sparse inverted index, persistence
  under `data/processed/`, and index version/hash metadata.
- `retrieval.py` — pluggable scorer interface (TF-IDF and BM25/BM25F), top-k
  retrieval, deterministic ordering.
- `augmentation.py` / `generation.py` — token-budget selection, prompt assembly,
  Qwen `Qwen/Qwen3-0.6B` generation, deterministic fallback.
- `evaluate.py` — local recall@k / IoU evaluation and report.
- `cli.py` / `__main__.py` — Python Fire CLI; parses all paths/flags and orchestrates
  services.
- Bonus modules (only after mandatory passes) — semantic index/hybrid fusion,
  caching/HTTP API, incremental indexing.

Boundary rules:

- All input/output paths are CLI arguments, never hard-coded.
- Pydantic models are used for all data exchanged between stages; service and
  orchestration classes do not have to be Pydantic.
- Chunking reports raw-file offsets and a `MinimalSource`; enriched searchable text
  is internal to indexing and need not be inside the reported span.
- Retrieval returns `MinimalSource` objects only; it never loads Qwen and never
  rebuilds/scans the whole corpus per query.
- Generation consumes retrieved sources, fits the Qwen token budget, and produces
  answers; it does not invent context.
- Never import or call the moulinette.
- Use context managers for files/resources; never leave partially written outputs.

## Required Pydantic Models (`src/models.py` or similar)

All inherit from `pydantic.BaseModel`; extra fields/models may be added if the minimal
basis remains compatible.

```python
class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int

class UnansweredQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str

class AnsweredQuestion(UnansweredQuestion):
    sources: List[MinimalSource]
    answer: str

class RagDataset(BaseModel):
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]

class MinimalSearchResults(BaseModel):
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]

class MinimalAnswer(MinimalSearchResults):
    answer: str

class StudentSearchResults(BaseModel):
    search_results: List[MinimalSearchResults]
    k: int

class StudentSearchResultsAndAnswer(BaseModel):
    search_results: List[MinimalAnswer]
    k: int
```

Inheritance links: `AnsweredQuestion -> UnansweredQuestion`, `MinimalAnswer ->
MinimalSearchResults`. `UnansweredQuestion` and `MinimalSearchResults` are parallel
input/output structures, not parent/child; field names differ: `sources` on
`AnsweredQuestion` and `retrieved_sources` on `MinimalSearchResults`.

## CLI Contract (`uv run python -m src <command> [options]`)

- `index --max_chunk_size <int>`: ingest `data/raw/`, build index under
  `data/processed/`. Default max chunk size 2000.
- `search <query> --k <int>`: top-k sources for one query.
- `search_dataset --dataset_path <path> --k <int> --save_directory <dir>`: search a
  dataset (`RagDataset`), write `StudentSearchResults` JSON.
- `answer <query> --k <int>`: answer a single query using retrieved context.
- `answer_dataset --student_search_results_path <path> --save_directory <dir>`:
  generate answers for a dataset from precomputed search results, write
  `StudentSearchResultsAndAnswer` JSON.
- `evaluate --student_search_results_path <path> --dataset_path <path>`: local
  recall@k report against a ground-truth dataset. For own iteration only.

Always scope `--save_directory` by dataset (`UnansweredQuestions` or
`AnsweredQuestions`) so same-named files do not overwrite each other.

Edge cases must be handled cleanly with user-facing messages and no unhandled
traceback: empty query, unknown/nonsensical query, `k=0`, missing files/index,
malformed JSON, invalid dataset. Never leave partially written output. Validate at
boundaries, catch `FileNotFoundError`/`OSError`, `json.JSONDecodeError`, and Pydantic
`ValidationError`.

## Tooling and Deliverables

- Python 3.10+.
- **uv only**: `pyproject.toml` and `uv.lock` at repo root; `uv sync` must work from
  root (evaluator only runs `uv sync`).
- CLI built with **Python Fire**; progress bars with **tqdm** for long operations.
- flake8 and mypy must pass:
  - `flake8 .`
  - `mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs`
- `Makefile` rules: `install`, `run`, `debug`, `clean`, `lint` (optional
  `lint-strict`).
- Type hints for function params/returns/variables; docstrings per PEP 257;
  exceptions handled gracefully.
- `.gitignore` excluding Python artifacts.
- `README.md` at root with required sections: first italic line with 42 login(s),
  Description, Instructions, Resources incl. AI usage, architecture, chunking,
  retrieval, performance analysis, design decisions, challenges, examples.

## Corpus Profile

The supplied corpus (`data/raw/vllm-0.10.1/`) is a polyglot codebase. Sampled
survey (not exhaustive counts):

- `vllm/` — main Python package (engine, models, entrypoints, v1, lora, attention);
  includes Triton GPU kernels written in Python (`@triton.jit`).
- `csrc/` — CUDA/C++ kernels and bindings (`.cu`, `.cuh`, `.cpp`, `.h`, `.hpp`),
  including CUTLASS extensions and HIP/ROCm conditionals; often large single units.
- `tests/` — large pytest suite mirroring source, kernels, models, entrypoints.
- `docs/` — MkDocs Markdown site: features, configuration, design, serving, training;
  YAML front matter, fenced code blocks, tables, admonitions, snippet includes,
  cross-references; some `.js` theme helpers.
- `examples/` — Python scripts, `.sh` launchers, `.jinja` chat/tool templates, Helm
  charts; `benchmarks/` — scripts and JSON configs/schemas.
- `cmake/`, `tools/`, `docker/`, `requirements/`, `.github/`, `.buildkite/`, root
  configs (`pyproject.toml`, `setup.py`, `mkdocs.yaml`, `README.md`).

Dominant languages/formats: Python (largest share, modern typed Python with
decorators/dataclasses/Pydantic), CUDA/C++/HIP/CUTLASS, shell, Markdown, Jinja,
TOML/YAML/JSON/JSONL/TXT, CMake/Dockerfiles/INI.

## Chunking

Two mandatory structure-aware strategies plus a plain-text fallback:

- **Python** (AST/structure): module -> class -> function/method. Keep decorators
  (e.g. `@triton.jit`, `@support_torch_compile`, `@pytest.fixture`), signature,
  docstring, and body together; handle nested classes, dataclasses, long modules, and
  license headers; preserve identifiers verbatim; split oversized units further and
  never exceed max size.
- **Markdown/text**: headings -> paragraphs. Never split fenced code blocks or
  tables; carry the nearest heading/full heading path so fragments remain
  self-contained and searchable. Preserve MkDocs-specific syntax: YAML front matter,
  indented admonition code blocks (`??? code` + 4-space indent), tables
  (`compatibility_matrix.md`), and snippet includes (`--8<--`). Split oversized units
  further.

Extension dispatch for the corpus:

- `.py` -> Python AST/structure chunker (including Triton-in-Python files).
- `.md` -> Markdown/text-aware chunker.
- `.cu`, `.cuh`, `.cpp`, `.h`, `.hpp`, `.sh`, `.jinja`, `.cmake`, `CMakeLists.txt`,
  and config/data formats (`.toml`, `.yaml`, `.yml`, `.json`, `.jsonl`, `.txt`,
  Dockerfiles) -> text/fallback chunker honoring `--max_chunk_size` and raw-file
  offsets, enriched with path/top-level context.

All chunkers honour `--max_chunk_size` (default 2000 characters). Smaller chunks are allowed;
report their effect on recall@k. Overlap is optional and small (e.g. 10-20% only where
structure gives no clean cut); it counts toward max size and duplicate coverage can
crowd top-k. Prefer structure-aware boundaries.

Offsets (`first_character_index` / `last_character_index`) are character offsets into
the raw file (not line/token numbers), must be valid within file bounds, and every
emitted span must satisfy `last_character_index - first_character_index <= 2000`
(grader `max_context_length`). One over-long source invalidates the entire output.
Intervals are **half-open** `[first_character_index, last_character_index)`: width is
`last - first`, bounds require `0 <= first <= last <= len(raw_file_text)`, and empty
spans (`first == last`) must never be emitted.

## Index Persistence Format

Persist the index under `data/processed/index/`:

- `manifest.json` — index version/hash, chunker/tokenizer/scorer versions, corpus
  stats, timestamps, and per-file source hashes (`files`: relative path -> SHA-256
  of raw file bytes).
- `chunks.jsonl` — one chunk record per line:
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
- `postings.json` — inverted index mapping each term to its postings list.

`kind` is one of `python`, `markdown`, or `text`. `content_hash` and per-file source
hashes provide deterministic cache/incremental-invalidation keys. Write the index
atomically (build in a temporary directory, then rename into place) so a failed run
never leaves a partial or corrupt index. Future vector index files sit alongside
`postings.json` under the same directory.

## Retrieval Requirements and Invariants

- Mandatory retrieval implements at least one of **TF-IDF** or **BM25** (baseline
  direction: BM25/BM25F for both corpora; TF-IDF acceptable). Share tokenizer,
  inverted-index postings, chunk metadata, and a pluggable scorer so scoring swaps
  without rewriting indexing/plumbing.
- Lexical index structure: chunk records (`file_path`, offsets, doc length,
  heading/context fields) plus inverted index `term -> postings`; keep structures
  sparse/inverted and persist under `data/processed/` using the format above.
- Indexing: at most 5 minutes for whole corpus; one pass, avoid dense matrices.
- Retrieval: at most 90 seconds for 200 questions; load index once per
  `search_dataset`, never per query; do not load Qwen during retrieval.
- Recall@5 thresholds: **>= 80% docs**, **>= 50% code**. Quality is the main risk;
  chunking, tokenization, enrichment, and field boosts drive it.
- `file_path` must match the corpus path verbatim relative to project root:
  `data/raw/vllm-0.10.1/...` (grader compares strings; another prefix never matches,
  and a result in another file never counts).
- Code-aware indexing: emit raw identifiers and split variants using the **same
  tokenizer at index and query time**; index docstrings/comments, full heading paths,
  class/module names, path tokens; avoid naive prose stopword lists (code contains
  `self`/`def`/`return`). Handle identifier styles across the corpus: Python
  `snake_case`, `__dunder__`, `TYPE_CHECKING`; CUDA/C++ `camelCase`, `UPPER_SNAKE`,
  CUTLASS/namespace/template symbols, `__nv_bfloat16`, `sm100_mla`; Jinja/YAML/JSON
  keys (`max_tokens`, `tensor_parallel_size`); keep raw tokens.
- Path tokens are high-value (`llama.py`, `lora.md`, `automatic_prefix_caching.md`,
  kernel config filenames such as `E=8,N=14336,...`). Handle corpus noise: repeated
  SPDX/license headers carry little signal, and tests/examples can near-duplicate
  library source; rely on BM25 length normalization and field weighting, and prefer
  source over tests on score ties.
- Field weighting (e.g. BM25F/weighted TF): code identifier/signature > docstring >
  body > path; docs heading path > body > path. Validate changes with `evaluate`.
- Enrichment is indexed/searchable but reported spans remain valid raw-file offsets.
- Deterministic ordering: sort by score, then path, then offset.
- Bonus retrieval directions (after mandatory): exact-symbol boost for quoted
  identifiers, char n-grams, semantic embeddings (`all-MiniLM-L6-v2`) + hybrid
  fusion with Reciprocal Rank Fusion `score = sum 1/(60 + rank)`.

## recall@k Definition (local `evaluate`)

For each question: `recall@k = (# ground-truth sources matched among top-k retrieved
sources) / (# ground-truth sources)`. A retrieved source matches a ground-truth
source iff same verbatim `file_path` AND IoU of char ranges >= 0.05
(intersection/union). Dataset score is the average across questions, reported
separately for docs and code.

## Generation (`Qwen/Qwen3-0.6B`)

- Use `Qwen/Qwen3-0.6B` by default; other models allowed only if everything still
  works with Qwen3-0.6B.
- Retrieval quality is paramount; keep only few relevant chunks. Wrong/noisy chunks
  hurt a 0.6B model more than missing minor detail.
- Fit system prompt + question + context + reserved output in the model token budget
  using Qwen's tokenizer (characters != tokens); select fewer/trim chunks instead of
  blindly truncating instructions; be mindful of lost-in-the-middle and keep the
  strongest context early.
- Simple explicit prompt: answer only from provided context, say when context is
  insufficient, delimit sources with file markers, cite relevant files; low
  temperature; avoid complex multi-step instructions.
- Empty/no-context must return a deterministic fallback answer (e.g. insufficient
  information) rather than hallucination.
- Answers must be coherent, grounded in retrieved sources with no major hallucination,
  and on point. Grading prioritizes retrieval quality, grounding, and prompt strategy.

## Bonuses (only after mandatory fully passes and is robust)

Agreed priority order:

1. Semantic embeddings (`all-MiniLM-L6-v2`) + hybrid retrieval (RRF fusion).
2. Caching (index + query results, keyed by query/k/index version) + local HTTP API.
3. Incremental indexing (re-index changed files only; update inverted + vector
   indexes; invalidate caches; remove stale chunks).

The five subject bonuses are semantic embeddings, hybrid retrieval, incremental
indexing, caching, and local HTTP API. Each must be implemented and demonstrable, not
just documented; bonus files must also pass flake8. Keep CPU/time budgets and do not
destabilize the mandatory pipeline. Design an index version/hash early for cache and
incremental invalidation.

## Testing and Iteration

Add pytest/unittest coverage for: chunk size limits, raw-file offset validity,
tokenizer parity, IoU/recall calculation, Pydantic model serialization, empty
query/k=0/missing files/malformed JSON handling, output schema validity, deterministic
ordering, graceful error paths, and no partial outputs.

Evaluate locally against public datasets with `evaluate` and the supplied
`moulinette` binary for own iteration; always scope output dirs by dataset. Time full
index and 200-question `search_dataset` runs to verify budgets, and report recall@k
for docs/code, timings, and chunking/retrieval trade-offs in the README.
