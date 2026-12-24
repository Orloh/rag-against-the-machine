# AGENTS.md

Guidance for coding agents working in this repository.

## Project

RAG desktop/CLI system answering questions about the vLLM codebase
(`data/raw/vllm-0.10.1/`) by combining lexical retrieval with a local generator:

1. Indexing: chunk the corpus, build a lexical index, persist under `data/processed/`.
2. Retrieval: TF-IDF or BM25 (mandatory), return top-k `MinimalSource` spans.
3. Augmentation: fit retrieved context in the model token budget.
4. Generation: answer with `Qwen/Qwen3-0.6B`, produce structured JSON.

`en.subject.rag.pdf` is the authoritative subject. `questions.md` and `summary.md`
record the study notes and design decisions. Do not commit subject materials, data,
model weights, generated outputs, or the moulinette binary.

## Layout

```
src/                                # Python module, runnable as `uv run python -m src`
tests/                              # local tests (not graded)
data/raw/vllm-0.10.1/               # supplied corpus (given at evaluation)
data/processed/                     # generated index (ignored)
data/datasets/AnsweredQuestions/    # ground truth datasets (public ones available)
data/datasets/UnansweredQuestions/  # question datasets
data/output/search_results/<Scope>/ # search_dataset outputs
data/output/search_results_and_answer/<Scope>/ # answer_dataset outputs
moulinette/                         # local evaluator binary + README (ignored)
```

All input/output paths must be CLI arguments, never hard-coded. Always scope
`--save_directory` by dataset (`UnansweredQuestions` or `AnsweredQuestions`) so
same-named files do not overwrite each other.

## Required tooling (common instructions)

- Python 3.10+.
- **uv only**: `pyproject.toml` and `uv.lock` at repo root; `uv sync` must work from
  root (moulinette/evaluator only runs `uv sync`).
- Pydantic for all data models exchanged between stages; service/orchestration classes
  do not have to be pydantic.
- CLI built with **Python Fire**; progress bars with **tqdm** for long operations.
- flake8 and mypy must pass:
  - `flake8 .`
  - `mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs`
- `Makefile` rules: `install`, `run`, `debug`, `clean`, `lint` (optional `lint-strict`).
- Handle exceptions gracefully; never crash with an unhandled traceback; use context
  managers for resources.
- Type hints for function params/returns/variables; docstrings per PEP 257.
- `README.md` at root must follow the subject's required sections (first italic line
  with 42 login(s), Description, Instructions, Resources incl. AI usage, architecture,
  chunking, retrieval, performance analysis, design decisions, challenges, examples).
- `.gitignore` excluding Python artifacts.

## Required pydantic models (`src/models.py` or similar)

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
MinimalSearchResults`. `source` field is `sources` on `AnsweredQuestion` and
`retrieved_sources` on `MinimalSearchResults`.

## CLI (`uv run python -m src <command> [options]`)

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

Edge cases must be handled cleanly with user-facing messages and no unhandled
traceback: empty query, unknown/nonsensical query, `k=0`, missing files/index,
malformed JSON, invalid dataset. Never leave partially written output.

Never import or call the moulinette; official scoring is external.

## Retrieval requirements and invariants

- Mandatory retrieval must implement at least one of **TF-IDF** or **BM25**.
  Agreed direction: implement **TF-IDF first**, then **BM25**, sharing tokenizer,
  inverted-index postings, chunk metadata, and a pluggable scorer so scoring swaps
  without rewriting indexing/plumbing. Evaluate both and keep the better one.
- Index in at most 5 minutes for the whole corpus; retrieval in at most 90 seconds for
  200 questions (load index once per `search_dataset`, never per query; do not load
  Qwen during retrieval; keep structures sparse/inverted).
- Recall@5 thresholds: **>= 80% docs**, **>= 50% code**. Quality is the main risk;
  chunking, tokenization, enrichment, and field boosts drive it.
- **`file_path` must match corpus path verbatim** relative to project root:
  `data/raw/vllm-0.10.1/...` (grader compares strings; another prefix never matches).
- **Every source span must be <= 2000 characters**:
  `last_character_index - first_character_index <= 2000` (grader's
  `max_context_length`). One over-long source invalidates the entire output. Never
  emit >2000-char chunks; honour `--max_chunk_size`.
- `first_character_index` / `last_character_index` are character offsets into the
  **raw file** (not line/token numbers). Even if searchable text is enriched, report
  valid raw-file offsets within file bounds.
- Chunking must use two strategies: **Python** (AST/structure: module -> class ->
  function/method; keep decorators, signature, docstring, body together; preserve
  identifiers) and **Markdown/text** (headings -> paragraphs; never split fenced code
  blocks/tables; carry heading path). Split oversized units further; never exceed max
  size. Overlap optional/small (counts toward max size); avoid duplicates crowding
  top-k.
- Lexical indexing should be code-aware: emit raw identifiers and snake_case/camelCase
  split variants using the **same tokenizer at index and query time**; index docstrings
  and full heading paths as searchable context; avoid naive prose stopword lists.
- Field weighting (e.g. BM25F/weighted TF): code identifier/signature > docstring >
  body > path; docs heading path > body > path. Validate changes with `evaluate`.
- Deterministic ordering: sort by score then path then offset.

## recall@k definition (for local `evaluate`)

For each question, recall@k = (# ground-truth sources matched among top-k retrieved
sources) / (# ground-truth sources). A retrieved source matches a ground-truth source
iff same verbatim `file_path` AND IoU of char ranges >= 0.05 (interval intersection/
union). A result in a different file never counts. Dataset score = average across
questions, separate for docs and code.

## Generation (`Qwen/Qwen3-0.6B`)

- Use `Qwen/Qwen3-0.6B` by default; other models allowed only if everything still
  works with Qwen3-0.6B.
- Retrieval quality is paramount; keep only few relevant chunks. Fit system prompt +
  question + context + reserved output in the model token budget using Qwen's
  tokenizer; truncate/select context if needed. Simple explicit prompt: answer only
  from provided context, say when context is insufficient, delimit sources with file
  markers, cite relevant files; low temperature. Handle empty/no-context with a
  deterministic fallback answer (e.g. insufficient information), not hallucination.
- Answers must be coherent, grounded in retrieved sources with no major hallucination,
  and on point. Grading prioritizes retrieval quality, grounding, and prompt strategy.

## Bonuses (only after mandatory fully passes and is robust)

Priority order agreed:
1. Semantic embeddings (`all-MiniLM-L6-v2`) + hybrid retrieval (RRF fusion).
2. Caching (index + query results, keyed by query/k/index version) + local HTTP API.
3. Incremental indexing (re-index changed files only; update inverted + vector
   indexes; invalidate caches; remove stale chunks).

Each bonus must be implemented and working (demonstrable), not just documented; bonus
files must also pass flake8. Keep CPU/time budgets; do not destabilize the mandatory
pipeline. Design an index version/hash for cache and incremental invalidation.

## Testing

- Add pytest/unittest coverage for: chunk size limits, raw-file offset validity,
  tokenizer parity, IoU/recall calculation, pydantic model serialization, empty
  query/k=0/missing files/malformed JSON handling, output schema validity, deterministic
  ordering.
- Evaluate locally against public datasets using `evaluate` and the supplied
  `moulinette` binary; always scope output dirs by dataset.
