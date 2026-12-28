# Project Rules

## Commands (run verbatim before finishing a task)
- Install: `uv sync`
- Test: `uv run pytest`
- Lint (primary, run first): `uv run ruff check .`
- Lint (authoritative gate, run last): `uv run flake8 .`
- Typecheck: `uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs`

Ruff (`ruff.toml`) is the main linter for development and enforces E/W/F parity
with flake8 plus UP/B/C4/SIM/I rules; flake8 (`.flake8`) must pass as the final
gate. Mypy strictness options live in `[tool.mypy]` (`pyproject.toml`).
`make lint` runs ruff, mypy, then flake8 last.

## Repository Structure
- `docs/01-problem.md`: Problem statement, scope, and non-goals.
- `docs/02-architecture.md`: Core modules, schemas, contracts, and detailed requirements.
- `docs/plans/`: Step-by-step feature plans created by the `plan` agent.
- `src/`: Implementation code, runnable as `uv run python -m src`.
- `tests/`: Unit and integration tests mirroring `src/`.
- `data/raw/vllm-0.10.1/`: Supplied corpus (ignored; given at evaluation).
- `data/processed/`: Generated index (ignored).
- `data/datasets/` and `data/output/`: Datasets and generated outputs (ignored; always scope outputs by dataset).
- `moulinette/`: Local evaluator binary/README (ignored; never import or call it).
- `questions.md`, `summary.md`: Study questions and grounded design notes.

## Plan -> Build Workflow
- **Plan agent** (`opencode/glm-5.3`): Define interfaces, data structures, edge cases, and atomic numbered tasks with clear verification criteria in `docs/plans/` (see `docs/plans/README.md`). It may edit `docs/**` (including `docs/01-problem.md` and `docs/02-architecture.md`) plus OpenCode's internal plan files under `~/.opencode/plan/`; do not modify `src/` or `tests/`.
- **Build agent** (`opencode/deepseek-v4.1-flash`, default): Follow the referenced file in `docs/plans/` one task at a time. Run the test, lint, and typecheck commands after each task, and stop and ask (or suggest the `debug` subagent) if the same error fails twice in a row.
- **Debug subagent** (`opencode/kimi-k3.1-pro`, read-only): Invoke only for stubborn bugs. Give it the failing command, error output, relevant paths, and expected invariant; it cannot edit files, so Build applies the fix.
- Root `opencode.jsonc` configures agent models/permissions; do not work around agent permission rules.

## Conventions
- Keep changes minimal and scoped strictly to the active plan task.
- Do not add new dependencies without noting why in the plan or asking first.
- External docs: Load `docs/02-architecture.md` with the Read tool only when designing or changing module boundaries, schemas, CLI contracts, or retrieval/generation rules. Load `docs/01-problem.md` for scope/non-goals questions.
- Pydantic for data exchanged between stages; Python Fire CLI; tqdm for long operations; type hints and PEP 257 docstrings; use context managers and never crash with an unhandled traceback.
- Never hard-code paths; all inputs/outputs are CLI arguments; never leave partially written outputs.
- Do not commit subject materials, data, model weights, generated outputs, or the moulinette binary.
- Keep modules cohesive and focused on a single responsibility; when a module handles distinct formats or domains (e.g, docs vs code), split it into a subpackage with a thin `__init__.py` public interface.
- Name recurring domain shapes with type aliases (`Kind`, `_Chunker`, `_Span`): when a compound type (tuple, Callable, Literal) appears in several signatures or hides field-order semantics, define one alias beside the concept and use it everywhere; keep aliases private (leading underscore) unless exported, and do not alias primitives that clear parameter names already document.

## Hard Invariants (always apply)
- `file_path` must match corpus path verbatim: `data/raw/vllm-0.10.1/...`.
- Every source span must be `<= 2000` characters; offsets are character offsets into the raw file and must be valid. Honour `--max_chunk_size` (default 2000).
- Mandatory retrieval uses TF-IDF or BM25; deterministic ordering by score, path, offset; recall@5 targets: `>= 80%` docs, `>= 50%` code; indexing `<= 5 min`, retrieval `<= 90 s` for 200 questions.
- Generation uses `Qwen/Qwen3-0.6B`, grounded only in retrieved context, with a deterministic no-context fallback.
