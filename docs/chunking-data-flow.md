# Chunking Package Data Flow

This document walks through `src/chunking/` module by module and traces how raw
corpus files become `Chunk` records.

## Package Layout

```text
src/chunking/
├── __init__.py    Public API re-exports
├── base.py        Chunk model, type aliases, constants, span splitting and construction
├── router.py      File discovery, reading, kind registry/dispatch, chunk ids
├── documents.py   Markdown block detection and plain-text chunking
└── code.py        Python AST chunking via _PythonCollector
```

Dependency direction:

```text
__init__.py
   ├── base.py
   ├── documents.py ──► base.py
   └── router.py ─────► base.py, documents.py, code.py
                         code.py ──► base.py, documents.py (_plain_chunks)
```

`base.py` is the leaf module: every chunker emits through `_emit_span`, which
uses `_split_span` and `_make_chunk` to build `Chunk` objects.

## Public API: `__init__.py`

`__init__.py` is a thin public interface with `__all__` sorted alphabetically.
It re-exports:

- Model and constants: `Chunk`, `Kind`, `MAX_SOURCE_CHARS`, `PATH_TOKEN_RE`,
  `SKIP_DIRS`, `BINARY_EXTENSIONS`
- Helpers: `path_tokens_for`
- Entry points: `discover_files`, `read_text_file`, `infer_kind`, `chunk_file`,
  `chunk_text`
- Markdown regexes: `HEADING_RE`, `ADMONITION_RE`, `FENCE_OPEN_RE`

Private helpers (`_emit_span`, `_split_span`, `_make_chunk`, `_markdown_blocks`,
`_markdown_chunks`, `_plain_chunks`, `_python_chunks`, `_PythonCollector`,
`_KindSpec`, `_chunk_python`, `_chunk_markdown`, `_KIND_SPECS`, `_Span`,
`_LineSpan`, `_Block`) stay inside their modules.

## End-to-End Flow

```mermaid
flowchart TD
    A["discover_files(root)"] --> B["list[Path], sorted by POSIX path"]
    B --> C["chunk_file(path, max_chunk_size, start_chunk_id)"]
    C --> D{"_is_skipped_path(path)?"}
    D -- yes --> Z["return []"]
    D -- no --> E["read_text_file(path)"]
    E --> F{"OSError / NUL byte / non-UTF-8?"}
    F -- yes: None --> Z
    F -- no: text --> G["chunk_text(text, str(file_path), max_chunk_size, kind, start_chunk_id)"]
    G --> H["Validate max_chunk_size > 0; limit = min(max_chunk_size, 2000)"]
    H --> I["path_tokens_for(file_path)"]
    I --> J{"_KIND_SPECS lookup selected kind"}
    J -- python --> K["_chunk_python -> _python_chunks(...)"]
    J -- markdown --> L["_chunk_markdown -> _markdown_chunks(...)"]
    J -- text / unknown --> M["_plain_chunks(...)"]
    K -. "SyntaxError or no chunks" .-> M
    K --> N["_emit_span -> _split_span -> _make_chunk"]
    L --> N
    M --> N
    N --> O["list[Chunk]"]
    O --> P["Assign chunk_id sequentially from start_chunk_id"]
    P --> Q["return list[Chunk]"]
```

Two entry styles exist:

1. **Directory walk:** `discover_files(root)` returns filtered `Path` objects,
   then the caller invokes `chunk_file` per path.
2. **Direct text:** `chunk_text(text, file_path, ...)` skips filesystem checks
   and chunks an in-memory string.

## Common Emission Pipeline

All chunkers (currently Python, Markdown, and plain text) converge on
`base._emit_span`:

```text
semantic span [start, end) + metadata
        │
        ▼
_emit_span(chunks, text, file_path, start, end, kind, heading_path,
           identifiers, docstring, path_tokens, max_chunk_size)
        │
        ├── _split_span(text, start, end, max_chunk_size)
        │       returns list[_Span] of trimmed, non-empty spans
        │
        └── for each (span_start, span_end):
                _make_chunk(...)
                    ├── trims whitespace again, skips empty spans
                    ├── body = text[span_start:span_end]
                    ├── content_hash = sha256(body.encode("utf-8")).hexdigest()
                    └── builds Chunk(chunk_id=0 placeholder, ...)
                append non-None Chunk to chunks
```

The router later overwrites `chunk_id` for every returned chunk, so the
placeholder `0` from `_make_chunk` is temporary.

## Module: `base.py`

### Constants and model

| Name | Purpose |
| --- | --- |
| `Kind` | `Literal["python", "markdown", "text"]` discriminant. |
| `_Span` | Alias for `tuple[int, int]`: inclusive start, exclusive end character offsets into raw text. |
| `MAX_SOURCE_CHARS` | Hard maximum span width, `2000`, matching the evaluator invariant. |
| `SKIP_DIRS` | Directory names ignored by discovery/skip checks (`.git`, caches, `.venv`, `node_modules`, etc.). |
| `BINARY_EXTENSIONS` | Suffix allow/deny list for obvious binary assets (`.png`, `.zip`, `.safetensors`, `.pt`, etc.). |
| `PATH_TOKEN_RE` | `[A-Za-z0-9]+` regex used to tokenize paths. |
| `Chunk` | Pydantic model carried between stages. |

`Chunk` fields:

| Field | Meaning |
| --- | --- |
| `chunk_id` | Sequential id assigned by router (or by caller of `_make_chunk` later). |
| `file_path` | Corpus-relative path passed verbatim by caller. |
| `first_character_index` | Inclusive start offset in raw file text. |
| `last_character_index` | Exclusive end offset in raw file text. |
| `kind` | `"python"`, `"markdown"`, or `"text"`. |
| `heading_path` | Module/class/function qualname for Python, heading stack for Markdown, `[]` for plain text. |
| `identifiers` | Ordered unique identifiers extracted from Python AST; `[]` for docs/text. |
| `docstring` | Raw docstring (`clean=False`) for Python definitions; `""` otherwise. |
| `body` | Exact slice `text[first_character_index:last_character_index]`. |
| `path_tokens` | Lowercase alphanumeric tokens from `file_path`. |
| `content_hash` | SHA-256 hex digest of `body.encode("utf-8")`, computed in `_make_chunk`. |

### Functions

- **`path_tokens_for(file_path: str) -> list[str]`**
  Normalizes backslashes to `/`, then returns all regex matches of
  `[A-Za-z0-9]+` lowercased. Example:
  `data/raw/vllm-0.10.1/docs/lora.md` →
  `["data", "raw", "vllm", "0", "10", "1", "docs", "lora", "md"]`.

- **`_split_span(text, start, end, max_size) -> list[_Span]`**
  Turns one raw span into span slices fitting `max_size`:
  1. Trim leading/trailing whitespace from the input bounds; return `[]` if
     empty.
  2. Repeatedly advance over whitespace from `pos`.
  3. If remaining text fits (`end - pos <= max_size`), take the rest.
  4. Otherwise set `limit = pos + max_size` and search backwards for a split:
     - last newline in `[pos, limit)`; split at newline and consume it;
     - else last whitespace in `(pos, limit)`; split there and consume it;
     - else hard cut at `limit`.
  5. Trim trailing whitespace from the resulting end; append only non-empty
     spans; guarantee forward progress.

  Guarantees: spans are non-overlapping, stripped at both ends, and each span
  width is `<= max_size`.

- **`_make_chunk(text, file_path, start, end, kind, heading_path,
  identifiers, docstring, path_tokens) -> Chunk | None`**
  Re-trims `[start, end)`, returns `None` for empty spans, otherwise creates a
  `Chunk` with `body = text[start:end]`, copies sequence metadata into lists,
  computes `content_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()`,
  and leaves `chunk_id = 0`.

- **`_emit_span(chunks, text, file_path, start, end, *, kind, heading_path,
  identifiers, docstring, path_tokens, max_chunk_size) -> None`**
  Runs `_split_span` over the semantic span, builds each piece with
  `_make_chunk`, and appends non-`None` chunks in place. It is the single choke
  point shared by Python, Markdown, and plain-text chunkers.

## Module: `router.py`

### Kind registry

Chunker dispatch is table-driven rather than branching on kind strings:

- **`_Chunker`** is the shared callable signature
  `(text, file_path, max_chunk_size, start_chunk_id, kind, path_tokens) ->
  list[Chunk]`.
- **`_KindSpec(suffixes, chunker)`** is a frozen dataclass pairing one `Kind`
  with its lowercase file suffixes and chunker function.
- **`_chunk_python`** and **`_chunk_markdown`** adapt `_python_chunks` and
  `_markdown_chunks` (which do not need a `kind` argument) to the `_Chunker`
  signature. `_plain_chunks` already matches it directly.
- **`_KIND_SPECS: dict[Kind, _KindSpec]`** is the single registration point:
  - `"python"`: `(".py",)` → `_chunk_python`
  - `"markdown"`: `(".md", ".markdown")` → `_chunk_markdown`
  - `"text"`: `()` → `_plain_chunks` (suffixless default/fallback)
- **`_DEFAULT_KIND: Kind = "text"`** is used when no suffix matches.
- **`_KIND_BY_SUFFIX: dict[str, Kind]`** is derived from `_KIND_SPECS` by
  inverting each spec's `suffixes` tuple, so suffix routing and chunker
  dispatch cannot drift apart.

To add a new kind (for example C code or another document format): add the
value to `Kind` in `base.py`, implement a chunker matching `_Chunker`, and add
one `_KindSpec` entry to `_KIND_SPECS` with its suffixes and chunker.
`infer_kind` and `chunk_text` require no changes.

### Functions

- **`infer_kind(file_path: str) -> Kind`**
  Lowercases `Path(file_path).suffix` and looks it up in `_KIND_BY_SUFFIX`:
  `.py` → `"python"`; `.md`/`.markdown` → `"markdown"`; everything else falls
  back to `_DEFAULT_KIND` (`"text"`).

- **`_is_skipped_path(path: Path) -> bool`**
  Returns `True` when any path part is in `SKIP_DIRS`, the filename is
  `.DS_Store`/`Thumbs.db`, or the lowercased suffix is in `BINARY_EXTENSIONS`.

- **`discover_files(root: Path) -> list[Path]`**
  Walks `root` with `os.walk`, pruning skipped directory names and sorting both
  directory and filename lists for deterministic traversal. Applies
  `_is_skipped_path` to files and returns a final list sorted by
  `Path.as_posix()`.

- **`read_text_file(path: Path) -> str | None`**
  Reads bytes in a context manager. Returns `None` on `OSError`, if a NUL byte
  is present (binary heuristic), or on `UnicodeDecodeError`; otherwise returns
  the UTF-8-decoded string.

- **`chunk_text(text, file_path, max_chunk_size=MAX_SOURCE_CHARS, kind=None,
  start_chunk_id=0) -> list[Chunk]`**
  1. Raises `ValueError` when `max_chunk_size <= 0`.
  2. Caps the effective limit with `min(max_chunk_size, MAX_SOURCE_CHARS)`.
  3. Selects `kind` if supplied, else infers from `file_path`.
  4. Computes `path_tokens_for(file_path)`.
  5. Looks up `_KIND_SPECS[selected_kind]` and dispatches through the spec's
     `chunker` with the shared `_Chunker` arguments; falls back to
     `_plain_chunks` if no spec is registered.
  6. Reassigns `chunk.chunk_id` using `enumerate(chunks, start=start_chunk_id)`.
  7. Returns the chunks.

- **`chunk_file(file_path: str | Path, max_chunk_size=MAX_SOURCE_CHARS,
  start_chunk_id=0) -> list[Chunk]`**
  Converts to `Path`, returns `[]` if `_is_skipped_path`, reads text via
  `read_text_file` (returns `[]` if `None`), then calls `chunk_text` with the
  original `str(file_path)`, inferred kind, and both limits/offset arguments.

## Module: `documents.py`

### Type aliases and regexes

- **`_LineSpan`** is `tuple[int, int, str]`: `(start, end, raw_line)` with an
  exclusive end offset.
- **`_Block`** is `tuple[int, int, list[str]]`: `(start, end, heading_path)`
  with an exclusive end offset.
- **`HEADING_RE`** matches ATX headings `#`..`######` with optional up-to-3
  leading spaces and closing hashes.
- **`ADMONITION_RE`** matches `???`, `???+`, or `!!!` admonition starts.
- **`FENCE_OPEN_RE`** captures indentation and fence run (backticks or tildes).
- **`_line_spans(text) -> list[_LineSpan]`** splits with
  `keepends=True`, accumulating `(line_start, line_end, raw_line)` character
  offsets; handles a trailing chunk if needed.
- **`_line_content(raw_line) -> str`** strips only `\r`/`\n`, preserving
  indentation.
- **`_is_fence_close(line, fence_char, fence_len) -> bool`** builds a regex
  requiring the same fence character repeated at least `fence_len` times.
- **`_is_table_line(line) -> bool`** requires a pipe and either a leading `|`
  after stripping or at least two pipes.
- **`_is_special_line(line) -> bool`** true for blank lines, fence openers,
  headings, admonitions, and table lines; used to stop paragraph gathering.

### Markdown block parsing

- **`_markdown_blocks(text) -> list[_Block]`**
  Scans lines and produces `(start, end, heading_path)` blocks:
  1. **YAML front matter:** if line 0 strips to `---`, scan to a closing `---`
     or `...`; emit the whole block with heading path `[]`.
  2. **Blank lines:** skipped.
  3. **Fenced code:** from opening fence through the matching close (or EOF);
     headings inside fences are ignored because the whole fence is consumed.
  4. **Heading:** updates `heading_stack` by popping entries with level
     `>= new level`, pushes `(level, title)`, and emits the heading line with
     the updated path.
  5. **Admonition:** consumes following blank lines and lines indented at least
     4 spaces; stops at a non-blank line with indent `< 4`.
  6. **Table:** consumes consecutive `_is_table_line` lines.
  7. **Paragraph fallback:** consumes lines until the next `_is_special_line`.

- **`_markdown_chunks(text, file_path, max_chunk_size, start_chunk_id,
  path_tokens) -> list[Chunk]`**
  Iterates blocks, grouping consecutive blocks that share the same
  `heading_path` while the combined span stays `<= max_chunk_size`. A block
  larger than `max_chunk_size` flushes any open group and is emitted alone
  through `_emit_span` (which may split it to satisfy the size invariant). Each
  emitted group uses `kind="markdown"`, `identifiers=[]`, `docstring=""`.
  `start_chunk_id` is accepted for signature parity but ids are assigned in
  `chunk_text`.

- **`_plain_chunks(text, file_path, max_chunk_size, start_chunk_id, kind,
  path_tokens) -> list[Chunk]`**
  Emits the entire `[0, len(text))` span with `_emit_span`, empty
  heading/identifiers/docstring, and the supplied `kind`. Used for plain-text
  files and as the Python fallback when parsing fails or yields nothing.

## Module: `code.py`

### Position and metadata helpers

- **`_line_starts(text) -> list[int]`**
  Returns character offsets of line starts: starts at `0`, appends `index + 1`
  for each `\n`.

- **`_ast_position(text, line_starts, lineno, col_bytes) -> int`**
  Converts a 1-based AST line and UTF-8 byte column into a character offset.
  Clamps out-of-range lines to `len(text)`. Slices the line, encodes it to UTF-8,
  takes `[:col_bytes]`, decodes back to characters (falling back to
  `errors="ignore"` for a cut multibyte sequence), and adds the line start.

- **`_node_span(text, line_starts, node) -> _Span`**
  Gets node start from `lineno`/`col_offset`. If the node has decorators, moves
  the start back to the first decorator's line start. Gets the end from
  `end_lineno`/`end_col_offset` when present, else `len(text)`. Returns
  `(start, max(start, end))`.

- **`_node_docstring(node) -> str`**
  For `Module`, `ClassDef`, `FunctionDef`, and `AsyncFunctionDef`, returns
  `ast.get_docstring(node, clean=False) or ""`; otherwise `""`.

- **`_identifiers_for_nodes(nodes) -> list[str]`**
  Walks each AST node with `ast.walk`, collecting unique identifiers in
  first-seen order: definition names (`FunctionDef`, `AsyncFunctionDef`,
  `ClassDef`), `ast.arg`, `ast.Name`, `ast.Attribute`, `ast.keyword.arg`,
  `ast.alias.name`, and `ast.ExceptHandler.name` when present.

### Collector

- **`_PythonCollector`**
  Stateful collector initialized with `text`, `file_path`, `max_chunk_size`,
  `path_tokens`, `line_starts`, `module_name = Path(file_path).stem`, and
  `chunks = []`.

  - **`emit(start, end, qualname, identifiers, docstring)`**
    Builds `heading_path = [module_name, *qualname]` and calls `_emit_span`
    with `kind="python"`.

  - **`span_of(node)`**
    Delegates to `_node_span(self.text, self.line_starts, node)`.

  - **`emit_statements(statements, qualname, docstring="")`**
    No-op for empty statements. Computes the bounding span from min start to
    max end across statements (covering whitespace/comments between them),
    collects identifiers via `_identifiers_for_nodes`, and emits one chunk group.

  - **`collect_module(module)`**
    Buffers non-definition top-level statements in `pending`. A `ClassDef`
    flushes pending then calls `collect_class` with `[name]`; a `FunctionDef` /
    `AsyncFunctionDef` flushes pending then calls `collect_function` with
    `[name]`; everything else is pending. Pending statements are emitted with
    empty qualname; the module docstring is attached to that first group only
    when `pending[0] is module.body[0]`.

  - **`collect_function(node, qualname)`**
    Emits the function/method node span (including decorators), identifiers
    collected from the node, docstring, and qualified path.

  - **`collect_class(node, qualname)`**
    Collects direct member definitions (`FunctionDef`, `AsyncFunctionDef`,
    `ClassDef`).
    - If there are no members, emits the whole class as one chunk.
    - Otherwise finds the first member's index, treats preceding statements as
      `header_statements`, computes `header_end` as the earliest member start,
      combines `[node.name]` with identifiers from decorators, bases, and header
      statements, and emits the class header span up to `header_end` with the
      class docstring.
    - Iterates over `node.body[first_index:]`: nested classes and methods are
      flushed/recursed with `[*qualname, name]`; other statements are grouped
      into `pending` and emitted with the class `qualname`. A final fallback
      emits the whole class if the collector is still empty.

- **`_python_chunks(text, file_path, max_chunk_size, start_chunk_id,
  path_tokens) -> list[Chunk]`**
  Parses with `ast.parse(text)`. On `SyntaxError`, returns `_plain_chunks(...,
  kind="python", ...)`. Otherwise runs `_PythonCollector.collect_module(tree)`;
  if no chunks were produced, falls back to `_plain_chunks` with
  `kind="python"`. Returns the collector's chunks.

## Invariants and Edge Cases

- Offsets are raw-file character offsets: `body == text[first:last]`.
- Spans are trimmed (`body.strip() == body`), non-empty, and non-overlapping.
- Width is capped at `min(requested_max_chunk_size, 2000)`.
- `content_hash` is the SHA-256 hex digest of the chunk's UTF-8 `body`, so it is
  stable for identical chunk text.
- `max_chunk_size <= 0` raises `ValueError`.
- `chunk_file` returns `[]` for skipped, binary, undecodable, or unreadable
  files; invalid Python still yields `kind="python"` plain-text chunks.
- Markdown keeps fences/tables/admonitions as structural blocks; blocks larger
  than `max_chunk_size` can still be split by `_emit_span`.
- Python chunks keep decorators and docstrings with their definitions; module
  docstrings attach to the first top-level statement group.
- Discovery and input/intra-chunk ordering are deterministic.

## Test Coverage Map

- `tests/test_chunking.py` exercises path tokenization, suffix-to-kind
  inference for known and unknown extensions, Python decorators and docstrings,
  class headers/methods, oversized splits, syntax-error fallback, Markdown
  heading paths and protected blocks, fence heading suppression, plain-text
  fallback, the 2000-character cap, empty input, chunk id offsets, and
  discovery/skip rules.
