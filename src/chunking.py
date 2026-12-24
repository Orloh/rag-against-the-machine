"""Corpus chunkers for Python, Markdown, and plain text files."""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

Kind = Literal["python", "markdown", "text"]

MAX_SOURCE_CHARS = 2000

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".venv",
    "venv",
    "node_modules",
}

BINARY_EXTENSIONS = {
    ".a",
    ".bin",
    ".bmp",
    ".bz2",
    ".class",
    ".ckpt",
    ".dll",
    ".dylib",
    ".eot",
    ".exe",
    ".gif",
    ".gz",
    ".ico",
    ".jar",
    ".jpeg",
    ".jpg",
    ".mov",
    ".mp4",
    ".o",
    ".pdf",
    ".png",
    ".pyc",
    ".pyo",
    ".pth",
    ".pt",
    ".safetensors",
    ".so",
    ".tar",
    ".ttf",
    ".webp",
    ".whl",
    ".woff",
    ".woff2",
    ".xz",
    ".zip",
}

PATH_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
ADMONITION_RE = re.compile(r"^\s*(?:\?\?\?\+?|!!!)(?:\s|$)")
FENCE_OPEN_RE = re.compile(r"^(\s*)(`{3,}|~{3,})")


class Chunk(BaseModel):
    """Raw-file span with enriched fields for lexical indexing."""

    chunk_id: int
    file_path: str
    first_character_index: int
    last_character_index: int
    kind: Kind
    heading_path: List[str] = Field(default_factory=list)
    identifiers: List[str] = Field(default_factory=list)
    docstring: str = ""
    body: str
    path_tokens: List[str] = Field(default_factory=list)


def path_tokens_for(file_path: str) -> List[str]:
    """Split a file path into lowercase alphanumeric tokens."""
    normalized = file_path.replace("\\", "/")
    return [token.lower() for token in PATH_TOKEN_RE.findall(normalized)]


def infer_kind(file_path: str) -> Kind:
    """Infer the chunker kind from a file path."""
    suffix = Path(file_path).suffix.lower()
    if suffix == ".py":
        return "python"
    if suffix in {".md", ".markdown"}:
        return "markdown"
    return "text"


def _is_skipped_path(path: Path) -> bool:
    """Return True for directories/files that should not be indexed."""
    if any(part in SKIP_DIRS for part in path.parts):
        return True
    if path.name in {".DS_Store", "Thumbs.db"}:
        return True
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    return False


def discover_files(root: Path) -> List[Path]:
    """Walk root deterministically and return non-skipped file paths."""
    root_path = Path(root)
    discovered: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if not _is_skipped_path(path):
                discovered.append(path)
    return sorted(discovered, key=lambda item: item.as_posix())


def read_text_file(path: Path) -> Optional[str]:
    """Read a UTF-8 text file, returning None for binaries/undecodable data."""
    try:
        with path.open("rb") as handle:
            data = handle.read()
    except OSError:
        return None
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _line_starts(text: str) -> List[int]:
    """Return character offsets of the start of every line."""
    starts = [0]
    for index, char in enumerate(text):
        if char == "\n":
            starts.append(index + 1)
    return starts


def _line_spans(text: str) -> List[Tuple[int, int, str]]:
    """Return (start, end, raw_line) for every line in text."""
    spans: List[Tuple[int, int, str]] = []
    start = 0
    for line in text.splitlines(keepends=True):
        end = start + len(line)
        spans.append((start, end, line))
        start = end
    if start < len(text):
        spans.append((start, len(text), text[start:]))
    return spans


def _ast_position(
    text: str,
    line_starts: Sequence[int],
    lineno: int,
    col_bytes: int,
) -> int:
    """Convert an AST (line, UTF-8 byte column) into a char offset."""
    if lineno < 1 or lineno > len(line_starts):
        return len(text)
    line_start = line_starts[lineno - 1]
    if lineno < len(line_starts):
        line_end = line_starts[lineno] - 1
    else:
        line_end = len(text)
    line_text = text[line_start:line_end]
    prefix = line_text.encode("utf-8")[:col_bytes]
    try:
        char_count = len(prefix.decode("utf-8"))
    except UnicodeDecodeError:
        char_count = len(prefix.decode("utf-8", errors="ignore"))
    return line_start + char_count


def _node_span(
    text: str,
    line_starts: Sequence[int],
    node: ast.AST,
) -> Tuple[int, int]:
    """Compute the raw character span of an AST node, including decorators."""
    start = _ast_position(
        text,
        line_starts,
        getattr(node, "lineno", 1),
        getattr(node, "col_offset", 0),
    )
    decorators = getattr(node, "decorator_list", None)
    if decorators:
        first_decorator = decorators[0]
        dec_line = getattr(first_decorator, "lineno", 1)
        if 1 <= dec_line <= len(line_starts):
            start = min(start, line_starts[dec_line - 1])
    end_lineno = getattr(node, "end_lineno", None)
    end_col = getattr(node, "end_col_offset", None)
    if end_lineno is not None and end_col is not None:
        end = _ast_position(text, line_starts, end_lineno, end_col)
    else:
        end = len(text)
    return start, max(start, end)


def _node_docstring(node: ast.AST) -> str:
    """Return the raw docstring for module/class/function nodes."""
    if isinstance(
        node,
        (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
    ):
        return ast.get_docstring(node, clean=False) or ""
    return ""


def _identifiers_for_nodes(nodes: Sequence[ast.AST]) -> List[str]:
    """Collect code identifiers used inside the given AST nodes."""
    identifiers: List[str] = []
    seen: set[str] = set()

    def add(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            identifiers.append(name)

    for node in nodes:
        for child in ast.walk(node):
            if isinstance(
                child,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                add(child.name)
            elif isinstance(child, ast.arg):
                add(child.arg)
            elif isinstance(child, ast.Name):
                add(child.id)
            elif isinstance(child, ast.Attribute):
                add(child.attr)
            elif isinstance(child, ast.keyword) and child.arg:
                add(child.arg)
            elif isinstance(child, ast.alias):
                add(child.name)
            elif isinstance(child, ast.ExceptHandler) and child.name:
                add(child.name)
    return identifiers


def _split_span(
    text: str,
    start: int,
    end: int,
    max_size: int,
) -> List[Tuple[int, int]]:
    """Split [start, end) into non-empty, non-whitespace spans <= max_size."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return []

    spans: List[Tuple[int, int]] = []
    pos = start
    while pos < end:
        while pos < end and text[pos].isspace():
            pos += 1
        if pos >= end:
            break
        if end - pos <= max_size:
            span_end = end
            next_pos = end
        else:
            limit = pos + max_size
            newline = text.rfind("\n", pos, limit)
            if newline > pos:
                span_end = newline
                next_pos = newline + 1
            else:
                space = -1
                for index in range(limit - 1, pos, -1):
                    if text[index].isspace():
                        space = index
                        break
                if space > pos:
                    span_end = space
                    next_pos = space + 1
                else:
                    span_end = limit
                    next_pos = limit
        while span_end > pos and text[span_end - 1].isspace():
            span_end -= 1
        if span_end > pos:
            spans.append((pos, span_end))
        if next_pos <= pos:
            next_pos = pos + 1
        pos = next_pos
    return spans


def _make_chunk(
    text: str,
    file_path: str,
    start: int,
    end: int,
    kind: Kind,
    heading_path: Sequence[str],
    identifiers: Sequence[str],
    docstring: str,
    path_tokens: Sequence[str],
) -> Optional[Chunk]:
    """Build a chunk from a raw span, trimming surrounding whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return Chunk(
        chunk_id=0,
        file_path=file_path,
        first_character_index=start,
        last_character_index=end,
        kind=kind,
        heading_path=list(heading_path),
        identifiers=list(identifiers),
        docstring=docstring,
        body=text[start:end],
        path_tokens=list(path_tokens),
    )


def _emit_span(
    chunks: List[Chunk],
    text: str,
    file_path: str,
    start: int,
    end: int,
    *,
    kind: Kind,
    heading_path: Sequence[str],
    identifiers: Sequence[str],
    docstring: str,
    path_tokens: Sequence[str],
    max_chunk_size: int,
) -> None:
    """Split a span and append chunks with enrichment metadata."""
    for span_start, span_end in _split_span(text, start, end, max_chunk_size):
        chunk = _make_chunk(
            text,
            file_path,
            span_start,
            span_end,
            kind,
            heading_path,
            identifiers,
            docstring,
            path_tokens,
        )
        if chunk is not None:
            chunks.append(chunk)


class _PythonCollector:
    """Collect semantic Python chunks from an AST."""

    def __init__(
        self,
        text: str,
        file_path: str,
        max_chunk_size: int,
    ) -> None:
        self.text = text
        self.file_path = file_path
        self.max_chunk_size = max_chunk_size
        self.path_tokens = path_tokens_for(file_path)
        self.line_starts = _line_starts(text)
        self.module_name = Path(file_path).stem
        self.chunks: List[Chunk] = []

    def emit(
        self,
        start: int,
        end: int,
        qualname: Sequence[str],
        identifiers: Sequence[str],
        docstring: str,
    ) -> None:
        """Emit chunks for a raw span under a qualified name."""
        heading_path = [self.module_name, *qualname]
        _emit_span(
            self.chunks,
            self.text,
            self.file_path,
            start,
            end,
            kind="python",
            heading_path=heading_path,
            identifiers=identifiers,
            docstring=docstring,
            path_tokens=self.path_tokens,
            max_chunk_size=self.max_chunk_size,
        )

    def span_of(self, node: ast.AST) -> Tuple[int, int]:
        """Return the node span including decorators."""
        return _node_span(self.text, self.line_starts, node)

    def emit_statements(
        self,
        statements: Sequence[ast.stmt],
        qualname: Sequence[str],
        docstring: str = "",
    ) -> None:
        """Emit a contiguous group of non-definition statements."""
        if not statements:
            return
        spans = [self.span_of(statement) for statement in statements]
        start = min(span[0] for span in spans)
        end = max(span[1] for span in spans)
        identifiers = _identifiers_for_nodes(list(statements))
        self.emit(start, end, qualname, identifiers, docstring)

    def collect_module(self, module: ast.Module) -> None:
        """Collect chunks for a parsed module."""
        pending: List[ast.stmt] = []
        module_doc = _node_docstring(module)

        def flush_pending() -> None:
            if pending:
                is_first_group = bool(module.body) and (
                    pending[0] is module.body[0]
                )
                self.emit_statements(
                    pending,
                    [],
                    module_doc if is_first_group else "",
                )
                pending.clear()

        for statement in module.body:
            if isinstance(statement, ast.ClassDef):
                flush_pending()
                self.collect_class(statement, [statement.name])
            elif isinstance(
                statement, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                flush_pending()
                self.collect_function(statement, [statement.name])
            else:
                pending.append(statement)
        flush_pending()

    def collect_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        qualname: Sequence[str],
    ) -> None:
        """Emit a function/method span."""
        start, end = self.span_of(node)
        identifiers = _identifiers_for_nodes([node])
        docstring = _node_docstring(node)
        self.emit(start, end, qualname, identifiers, docstring)

    def collect_class(
        self,
        node: ast.ClassDef,
        qualname: Sequence[str],
    ) -> None:
        """Emit a class header plus its methods/nested classes."""
        members = [
            statement
            for statement in node.body
            if isinstance(
                statement,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            )
        ]
        if not members:
            start, end = self.span_of(node)
            identifiers = _identifiers_for_nodes([node])
            docstring = _node_docstring(node)
            self.emit(start, end, qualname, identifiers, docstring)
            return

        first_index = next(
            index
            for index, statement in enumerate(node.body)
            if statement is members[0]
        )
        header_statements = node.body[:first_index]
        class_start, class_end = self.span_of(node)
        header_end = min(self.span_of(member)[0] for member in members)
        header_identifiers = [node.name]
        header_nodes: List[ast.AST] = [
            *node.decorator_list,
            *node.bases,
        ]
        header_nodes.extend(header_statements)
        header_identifiers.extend(_identifiers_for_nodes(header_nodes))
        self.emit(
            class_start,
            header_end,
            qualname,
            header_identifiers,
            _node_docstring(node),
        )

        pending: List[ast.stmt] = []

        def flush_pending() -> None:
            if pending:
                self.emit_statements(pending, qualname)
                pending.clear()

        for statement in node.body[first_index:]:
            if isinstance(statement, ast.ClassDef):
                flush_pending()
                self.collect_class(statement, [*qualname, statement.name])
            elif isinstance(
                statement, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                flush_pending()
                self.collect_function(
                    statement, [*qualname, statement.name]
                )
            else:
                pending.append(statement)
        flush_pending()
        if not self.chunks:
            self.emit(class_start, class_end, qualname, header_identifiers, "")


def _python_chunks(
    text: str,
    file_path: str,
    max_chunk_size: int,
    start_chunk_id: int,
    path_tokens: Sequence[str],
) -> List[Chunk]:
    """Chunk a Python file via AST, falling back on syntax errors."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return _plain_chunks(
            text,
            file_path,
            max_chunk_size,
            start_chunk_id,
            "python",
            path_tokens,
        )
    collector = _PythonCollector(text, file_path, max_chunk_size)
    collector.collect_module(tree)
    if not collector.chunks:
        return _plain_chunks(
            text,
            file_path,
            max_chunk_size,
            start_chunk_id,
            "python",
            path_tokens,
        )
    return collector.chunks


def _line_content(raw_line: str) -> str:
    """Strip line endings only, preserving indentation."""
    return raw_line.rstrip("\r\n")


def _is_fence_close(line: str, fence_char: str, fence_len: int) -> bool:
    """Return True if line closes a fenced code block."""
    pattern = rf"^\s*{re.escape(fence_char)}{{{fence_len},}}\s*$"
    return re.match(pattern, line) is not None


def _is_table_line(line: str) -> bool:
    """Heuristic check for Markdown table rows."""
    if "|" not in line:
        return False
    stripped = line.strip()
    return stripped.startswith("|") or line.count("|") >= 2


def _is_special_line(line: str) -> bool:
    """Return True if line starts a non-paragraph Markdown block."""
    if not line.strip():
        return True
    if FENCE_OPEN_RE.match(line):
        return True
    if HEADING_RE.match(line):
        return True
    if ADMONITION_RE.match(line):
        return True
    if _is_table_line(line):
        return True
    return False


def _markdown_blocks(text: str) -> List[Tuple[int, int, List[str]]]:
    """Split Markdown text into structural blocks with heading paths."""
    lines = _line_spans(text)
    blocks: List[Tuple[int, int, List[str]]] = []
    heading_stack: List[Tuple[int, str]] = []
    index = 0
    total = len(lines)

    if total and _line_content(lines[0][2]).strip() == "---":
        close = 1
        while close < total:
            if _line_content(lines[close][2]).strip() in {"---", "..."}:
                break
            close += 1
        if close < total:
            blocks.append((lines[0][0], lines[close][1], []))
            index = close + 1

    while index < total:
        line = _line_content(lines[index][2])
        if not line.strip():
            index += 1
            continue
        current_path = [title for _, title in heading_stack]
        fence_match = FENCE_OPEN_RE.match(line)
        if fence_match:
            fence = fence_match.group(2)
            start = lines[index][0]
            cursor = index + 1
            while cursor < total:
                if _is_fence_close(
                    _line_content(lines[cursor][2]),
                    fence[0],
                    len(fence),
                ):
                    cursor += 1
                    break
                cursor += 1
            end = lines[cursor - 1][1]
            blocks.append((start, end, current_path))
            index = cursor
            continue
        heading_match = HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            path = [item for _, item in heading_stack]
            blocks.append((lines[index][0], lines[index][1], path))
            index += 1
            continue
        if ADMONITION_RE.match(line):
            start = lines[index][0]
            cursor = index + 1
            last_included = index
            while cursor < total:
                content = _line_content(lines[cursor][2])
                if not content.strip():
                    cursor += 1
                    continue
                indent = len(content) - len(content.lstrip(" \t"))
                if indent < 4:
                    break
                last_included = cursor
                cursor += 1
            end = lines[last_included][1]
            blocks.append((start, end, current_path))
            index = cursor
            continue
        if _is_table_line(line):
            start = lines[index][0]
            cursor = index + 1
            while cursor < total:
                if not _is_table_line(_line_content(lines[cursor][2])):
                    break
                cursor += 1
            end = lines[cursor - 1][1]
            blocks.append((start, end, current_path))
            index = cursor
            continue

        start = lines[index][0]
        cursor = index + 1
        while cursor < total:
            if _is_special_line(_line_content(lines[cursor][2])):
                break
            cursor += 1
        end = lines[cursor - 1][1]
        blocks.append((start, end, current_path))
        index = cursor
    return blocks


def _markdown_chunks(
    text: str,
    file_path: str,
    max_chunk_size: int,
    start_chunk_id: int,
    path_tokens: Sequence[str],
) -> List[Chunk]:
    """Chunk Markdown/text documents using headings and protected blocks."""
    chunks: List[Chunk] = []
    blocks = _markdown_blocks(text)
    group_start: Optional[int] = None
    group_end: Optional[int] = None
    group_path: List[str] = []

    def flush_group() -> None:
        nonlocal group_start, group_end, group_path
        if group_start is None or group_end is None:
            return
        _emit_span(
            chunks,
            text,
            file_path,
            group_start,
            group_end,
            kind="markdown",
            heading_path=group_path,
            identifiers=[],
            docstring="",
            path_tokens=path_tokens,
            max_chunk_size=max_chunk_size,
        )
        group_start = None
        group_end = None
        group_path = []

    for start, end, path in blocks:
        if end - start > max_chunk_size:
            flush_group()
            _emit_span(
                chunks,
                text,
                file_path,
                start,
                end,
                kind="markdown",
                heading_path=path,
                identifiers=[],
                docstring="",
                path_tokens=path_tokens,
                max_chunk_size=max_chunk_size,
            )
            continue
        if group_start is None:
            group_start, group_end, group_path = start, end, path
        elif path == group_path and end - group_start <= max_chunk_size:
            group_end = end
        else:
            flush_group()
            group_start, group_end, group_path = start, end, path
    flush_group()
    return chunks


def _plain_chunks(
    text: str,
    file_path: str,
    max_chunk_size: int,
    start_chunk_id: int,
    kind: Kind,
    path_tokens: Sequence[str],
) -> List[Chunk]:
    """Chunk arbitrary text by line/whitespace splitting."""
    chunks: List[Chunk] = []
    _emit_span(
        chunks,
        text,
        file_path,
        0,
        len(text),
        kind=kind,
        heading_path=[],
        identifiers=[],
        docstring="",
        path_tokens=path_tokens,
        max_chunk_size=max_chunk_size,
    )
    return chunks


def chunk_text(
    text: str,
    file_path: str,
    max_chunk_size: int = MAX_SOURCE_CHARS,
    kind: Optional[Kind] = None,
    start_chunk_id: int = 0,
) -> List[Chunk]:
    """Chunk raw file text using the strategy for the file kind."""
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be positive")
    limit = min(max_chunk_size, MAX_SOURCE_CHARS)
    selected_kind = kind if kind is not None else infer_kind(file_path)
    tokens = path_tokens_for(file_path)
    if selected_kind == "python":
        chunks = _python_chunks(
            text, file_path, limit, start_chunk_id, tokens
        )
    elif selected_kind == "markdown":
        chunks = _markdown_chunks(
            text, file_path, limit, start_chunk_id, tokens
        )
    else:
        chunks = _plain_chunks(
            text,
            file_path,
            limit,
            start_chunk_id,
            selected_kind,
            tokens,
        )
    for offset, chunk in enumerate(chunks, start=start_chunk_id):
        chunk.chunk_id = offset
    return chunks


def chunk_file(
    file_path: str | Path,
    max_chunk_size: int = MAX_SOURCE_CHARS,
    start_chunk_id: int = 0,
) -> List[Chunk]:
    """Read and chunk one file, returning [] for skipped/non-text files."""
    path = Path(file_path)
    if _is_skipped_path(path):
        return []
    text = read_text_file(path)
    if text is None:
        return []
    path_str = str(file_path)
    return chunk_text(
        text,
        path_str,
        max_chunk_size=max_chunk_size,
        kind=infer_kind(path_str),
        start_chunk_id=start_chunk_id,
    )
