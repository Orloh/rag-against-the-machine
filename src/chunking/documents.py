"""Markdown and plain-text document chunking."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .base import Chunk, Kind, _emit_span

# (start, end, raw_line) character span of one line, end exclusive.
_LineSpan = tuple[int, int, str]

# (start, end, heading_path) block span, end exclusive.
_Block = tuple[int, int, list[str]]

HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
ADMONITION_RE = re.compile(r"^\s*(?:\?\?\?\+?|!!!)(?:\s|$)")
FENCE_OPEN_RE = re.compile(r"^(\s*)(`{3,}|~{3,})")


def _line_spans(text: str) -> list[_LineSpan]:
    """Return (start, end, raw_line) for every line in text."""
    spans: list[_LineSpan] = []
    start = 0
    for line in text.splitlines(keepends=True):
        end = start + len(line)
        spans.append((start, end, line))
        start = end
    if start < len(text):
        spans.append((start, len(text), text[start:]))
    return spans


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
    return bool(
        FENCE_OPEN_RE.match(line)
        or HEADING_RE.match(line)
        or ADMONITION_RE.match(line)
        or _is_table_line(line)
    )


def _markdown_blocks(text: str) -> list[_Block]:
    """Split Markdown text into structural blocks with heading paths."""
    lines = _line_spans(text)
    blocks: list[_Block] = []
    heading_stack: list[tuple[int, str]] = []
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
) -> list[Chunk]:
    """Chunk Markdown/text documents using headings and protected blocks."""
    chunks: list[Chunk] = []
    blocks = _markdown_blocks(text)
    group_start: int | None = None
    group_end: int | None = None
    group_path: list[str] = []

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
) -> list[Chunk]:
    """Chunk arbitrary text by line/whitespace splitting."""
    chunks: list[Chunk] = []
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
