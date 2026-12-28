"""Shared types, configuration, and span helpers for corpus chunking."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

Kind = Literal["python", "markdown", "text"]

# Inclusive start and exclusive end character offsets into raw text.
_Span = tuple[int, int]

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


class Chunk(BaseModel):
    """Raw-file span with enriched fields for lexical indexing."""

    chunk_id: int
    file_path: str
    first_character_index: int
    last_character_index: int
    kind: Kind
    heading_path: list[str] = Field(default_factory=list)
    identifiers: list[str] = Field(default_factory=list)
    docstring: str = ""
    body: str
    path_tokens: list[str] = Field(default_factory=list)
    content_hash: str = ""


def path_tokens_for(file_path: str) -> list[str]:
    """Split a file path into lowercase alphanumeric tokens."""
    normalized = file_path.replace("\\", "/")
    return [token.lower() for token in PATH_TOKEN_RE.findall(normalized)]


def _split_span(
    text: str,
    start: int,
    end: int,
    max_size: int,
) -> list[_Span]:
    """Split [start, end) into non-empty, non-whitespace spans <= max_size."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return []

    spans: list[_Span] = []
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
) -> Chunk | None:
    """Build a chunk from a raw span, trimming surrounding whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    body = text[start:end]
    return Chunk(
        chunk_id=0,
        file_path=file_path,
        first_character_index=start,
        last_character_index=end,
        kind=kind,
        heading_path=list(heading_path),
        identifiers=list(identifiers),
        docstring=docstring,
        body=body,
        path_tokens=list(path_tokens),
        content_hash=hashlib.sha256(body.encode("utf-8")).hexdigest(),
    )


def _emit_span(
    chunks: list[Chunk],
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
