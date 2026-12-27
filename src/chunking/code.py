"""Python source chunking driven by the ast module."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from pathlib import Path

from .base import Chunk, _emit_span, path_tokens_for
from .documents import _plain_chunks


def _line_starts(text: str) -> list[int]:
    """Return character offsets of the start of every line."""
    starts = [0]
    for index, char in enumerate(text):
        if char == "\n":
            starts.append(index + 1)
    return starts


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
) -> tuple[int, int]:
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


def _identifiers_for_nodes(nodes: Sequence[ast.AST]) -> list[str]:
    """Collect code identifiers used inside the given AST nodes."""
    identifiers: list[str] = []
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
            elif (
                isinstance(child, (ast.alias, ast.ExceptHandler))
                and child.name
            ):
                add(child.name)
    return identifiers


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
        self.chunks: list[Chunk] = []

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

    def span_of(self, node: ast.AST) -> tuple[int, int]:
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
        pending: list[ast.stmt] = []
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
        header_nodes: list[ast.AST] = [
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

        pending: list[ast.stmt] = []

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
) -> list[Chunk]:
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
