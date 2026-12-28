# Chunking Type Aliases and Alias Convention

## Context and goal

The chunking package repeats compound tuple types whose meaning is hidden in
field order: `tuple[int, int]` is a character span, `tuple[int, int, str]` is
a line span, `tuple[int, int, list[str]]` is a Markdown block. The kind
registry refactor already introduced two named shapes — `Kind` (base.py) and
`_Chunker` (router.py) — and showed how much readability they buy. Goals:

1. Introduce named aliases for the recurring span/block shapes in
   `src/chunking/` and use them at every site (code and doc).
2. Codify the practice as a durable convention bullet in `AGENTS.md` so the
   Build agent applies it when writing future code.

No behavior change: every module uses `from __future__ import annotations`,
so aliases are annotation-only and runtime output is identical.

## Constraints and invariants

- All Hard Invariants from `AGENTS.md` apply unchanged (raw-file character
  offsets, spans <= 2000 chars, deterministic ordering).
- Alias definitions must be fully parameterized for mypy
  (`disallow_any_generics`): `tuple[int, int]`, never bare `tuple`.
- Line length 79 (ruff and flake8).
- Aliases are for function signatures and locals only; `Chunk` (pydantic
  model) fields stay exactly as they are.
- None of the new aliases are exported from `src/chunking/__init__.py`; the
  public API is unchanged.

## Design

| Alias | Definition | Home | Sites |
| --- | --- | --- | --- |
| `_Span` | `tuple[int, int]` — inclusive start, exclusive end character offsets into raw file text | `base.py` (leaf module, next to `Kind`) | `base._split_span` return + `spans` local; `code._node_span` return; `code._PythonCollector.span_of` return |
| `_LineSpan` | `tuple[int, int, str]` — `(start, end, raw_line)`, end exclusive | `documents.py` | `_line_spans` return + `spans` local |
| `_Block` | `tuple[int, int, list[str]]` — `(start, end, heading_path)`, end exclusive | `documents.py` | `_markdown_blocks` return + `blocks` local |

Rationale:

- `_Span` lives in `base.py` because both `base.py` and `code.py` need it and
  `base` is the leaf module — mirroring how `_emit_span` is shared today.
- `_LineSpan` and `_Block` stay in `documents.py` because no other module
  uses those shapes.
- The underscore prefix follows the existing private-but-shared pattern
  (`_emit_span`, `_plain_chunks`, `_python_chunks` are imported across
  modules with leading underscores) and keeps the public API stable.
- `Kind` and `_Chunker` already exist and are the precedent; this plan
  extends the pattern to them, it does not rename them.
- Each alias gets a one-line comment above it documenting field order —
  aliases have no docstring slot, so the comment is the contract.
- Explicitly out of scope: `NewType` for char-offset vs byte-column ints in
  `code.py` (runtime wrapping cost, no checker benefit for this codebase).

## Edge cases and failure modes

- Annotation-only change; `from __future__ import annotations` guarantees no
  runtime evaluation, no import cycles, no perf cost.
- Tuple unpacking sites (`for start, end, heading_path in blocks`) are
  unchanged — the alias names the type, not the values.
- If mypy flags unused imports or unreachable code after the change, fix the
  import lists; never add `# type: ignore` (`warn_unused_ignores` is on).
- Keep changes minimal: only alias definitions, comments, import lists,
  annotation lines, doc text, and the `AGENTS.md` bullet.

## Task breakdown

0. **Move this plan into the repo (canonical home).**
   - Copy this file to `docs/plans/002-chunking-type-aliases.md` — the next
     `NNN` after `001-lexical-retrieval-mvp.md`, per `docs/plans/README.md` —
     and work from the repo copy. `~/.opencode/plan/` is only the Plan
     agent's drafting area; it is outside the repo and uncommitted.
   - Commit: `docs: add chunking type aliases plan`.
   - Verify: the file exists under `docs/plans/` with this content.

1. **`src/chunking/base.py`: define `_Span` and use it.**
   - After `Kind = Literal[...]` (line 12) add:
     ```python
     # Inclusive start and exclusive end character offsets into raw text.
     _Span = tuple[int, int]
     ```
   - `_split_span` return annotation (line 94) and the `spans` local
     (line 103) become `list[_Span]`.
   - Verify: `uv run ruff check .` and the mypy command below both pass.

2. **`src/chunking/code.py`: import `_Span`, annotate span returns.**
   - Extend the `.base` import (line 9) with `_Span`.
   - `_node_span` return (line 49) and `_PythonCollector.span_of` return
     (line 156) become `_Span`.
   - Verify: no `tuple[int, int]` remains in `code.py`; mypy passes.

3. **`src/chunking/documents.py`: define `_LineSpan` and `_Block`.**
   - After the imports add:
     ```python
     # (start, end, raw_line) character span of one line, end exclusive.
     _LineSpan = tuple[int, int, str]

     # (start, end, heading_path) block span, end exclusive.
     _Block = tuple[int, int, list[str]]
     ```
   - `_line_spans` (lines 15, 17) uses `list[_LineSpan]`;
     `_markdown_blocks` (lines 59, 62) uses `list[_Block]`.
   - Verify: no `tuple[int, int,` remains in `documents.py`; mypy passes.

4. **`docs/chunking-data-flow.md`: keep the doc in sync.**
   - Update the five mentions (lines ~94, 143, 247, 261, 306) to the aliased
     names.
   - Add `_Span`, `_LineSpan`, `_Block` to the private-helpers list in the
     Public API section; add a `_Span` row to the base.py constants table.
   - Verify: `grep -n "tuple\[int, int" docs/chunking-data-flow.md` is empty.

5. **`AGENTS.md`: add the durable convention.**
   - Append one bullet to "Conventions" (matching existing terse style):
     > Name recurring domain shapes with type aliases (`Kind`, `_Chunker`,
     > `_Span`): when a compound type (tuple, Callable, Literal) appears in
     > several signatures or hides field-order semantics, define one alias
     > beside the concept and use it everywhere; keep aliases private
     > (leading underscore) unless exported, and do not alias primitives
     > that clear parameter names already document.
   - Verify: bullet present under Conventions, wrapped within 79 columns.

6. **Full gate and commits.**
   - Run, in order: `uv sync`, `uv run pytest`, `uv run ruff check .`,
     `uv run mypy . --warn-return-any --warn-unused-ignores
     --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs`,
     then `uv run flake8 .` last.
   - Expect the existing suite to pass unchanged (no new tests — zero
     runtime change; the annotation surface is covered by mypy).
   - Suggested commits, matching repo history style:
     - `refactor: name chunking span and block types`
     - `docs: document type alias convention` (doc + AGENTS.md bullet)

## Validation

- Gates: pytest, ruff, mypy, flake8 (flake8 last, per `AGENTS.md`).
- After tasks 1-4: `grep -rn "tuple\[int, int" src/ docs/` returns no hits.
- Manual diff review: only annotation lines, alias definitions, comments,
  import lists, doc text, and the `AGENTS.md` bullet change.

## Open questions

- `_Span` vs public `Span`: the plan recommends the underscore (private,
  consistent with `_emit_span` sharing); flip only if a consumer outside
  `src/chunking` ever needs the alias.
