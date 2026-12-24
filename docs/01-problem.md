# Problem Statement

## Goal

Build a desktop/CLI Retrieval-Augmented Generation (RAG) system that answers
questions about the vLLM codebase (`data/raw/vllm-0.10.1/`) by combining lexical
retrieval with a local generator.

The system follows the four RAG stages:

1. **Indexing** — chunk the corpus and build a searchable lexical index persisted
   under `data/processed/`.
2. **Retrieval** — match a question against the index and return top-k
   `MinimalSource` spans.
3. **Augmentation** — select/filter retrieved context to fit the model token budget.
4. **Generation** — answer with `Qwen/Qwen3-0.6B` and produce structured JSON.

The subject is a needle-in-a-haystack retrieval problem over thousands of files. The
model stays frozen; the external corpus is indexed and retrieved, and only selected
snippets are injected into the prompt. Grading prioritizes retrieval quality,
grounding, and prompt strategy over perfect final phrasing.

The corpus is polyglot: Python-dominant (including Triton GPU kernels written as
Python), plus CUDA/C++/CUTLASS/HIP sources, shell scripts, MkDocs Markdown, Jinja
templates, and TOML/YAML/JSON/CMake/Docker configs. Chunking and tokenization must
therefore be code-aware beyond Python (see `docs/02-architecture.md`).

## Authoritative References

- `en.subject.rag.pdf` — authoritative subject specification.
- `questions.md` — study/defense questions.
- `summary.md` — design notes and answers grounded in the subject.
- `AGENTS.md` — operational commands, workflow, and hard invariants for coding
  agents.
- `docs/02-architecture.md` — module boundaries, schemas, and implementation
  contracts.

Subject materials, data, model weights, generated outputs, and the moulinette binary
must not be committed.

## Scope

In scope:

- Mandatory lexical retrieval using at least one of **TF-IDF** or **BM25**.
- Two chunking strategies: Python AST/structure-aware and Markdown/text-aware.
- Pydantic data models for all data exchanged between stages.
- Python Fire CLI runnable as `uv run python -m src <command> [options]`, with tqdm
  progress bars for long operations.
- Dataset search and answer commands with configurable input/output paths, scoped by
  dataset so outputs do not overwrite each other.
- Local `evaluate` command for recall@k iteration; official scoring is external.
- Graceful handling of degenerate inputs and errors with no unhandled traceback and no
  partially written outputs.
- Tooling and documentation: `pyproject.toml`, `uv.lock`, `Makefile`, `README.md`,
  `.gitignore`, and tests covering chunking, offsets, tokenizer parity, recall/IoU,
  model serialization, edge cases, output validity, and deterministic ordering.
- Bonuses only after the mandatory system fully passes and remains robust:
  semantic embeddings + hybrid retrieval, caching + local HTTP API, and incremental
  indexing.

Out of scope / non-goals:

- Fine-tuning or training the generation model.
- Using a neural model as mandatory retrieval (semantic embeddings are a bonus only).
- Treating Qwen token embeddings as retrieval representations, or using Qwen as a
  retrieval model.
- Using the moulinette inside the solution: never import or call it.
- Hard-coding corpus, dataset, index, or output paths.
- Sacrificing mandatory pipeline correctness or CPU/time budgets for bonuses.
- Running two heavy neural models on CPU; keep within indexing/retrieval budgets.
- Exact phrasing of answers at the expense of retrieval quality, grounding, or prompt
  strategy.

## Success Criteria

- **Recall@5**: at least **80%** on docs questions and **50%** on code questions.
- **Indexing**: at most **5 minutes** for the whole corpus.
- **Retrieval**: at most **90 seconds** for 200 questions (index loaded once per
  `search_dataset`, Qwen not loaded during retrieval).
- Every returned source has verbatim `data/raw/vllm-0.10.1/...` `file_path`, valid
  raw-file character offsets, and width `<= 2000` characters.
- Outputs match the required Pydantic schemas, are deterministic, and pass the
  external evaluator/moulinette.
- `uv sync`, `flake8 .`, the required `mypy` command, tests, and `make` rules work
  from repo root.
- Answers are coherent, grounded in retrieved sources, and avoid major
  hallucination; insufficient/empty context yields a deterministic fallback.
