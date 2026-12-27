"""File-type dispatch and file-level entry points for chunking."""

from __future__ import annotations

import os
from pathlib import Path

from .base import (
    BINARY_EXTENSIONS,
    MAX_SOURCE_CHARS,
    SKIP_DIRS,
    Chunk,
    Kind,
    path_tokens_for,
)
from .code import _python_chunks
from .documents import _markdown_chunks, _plain_chunks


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
    return (
        any(part in SKIP_DIRS for part in path.parts)
        or path.name in {".DS_Store", "Thumbs.db"}
        or path.suffix.lower() in BINARY_EXTENSIONS
    )


def discover_files(root: Path) -> list[Path]:
    """Walk root deterministically and return non-skipped file paths."""
    root_path = Path(root)
    discovered: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if not _is_skipped_path(path):
                discovered.append(path)
    return sorted(discovered, key=lambda item: item.as_posix())


def read_text_file(path: Path) -> str | None:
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


def chunk_text(
    text: str,
    file_path: str,
    max_chunk_size: int = MAX_SOURCE_CHARS,
    kind: Kind | None = None,
    start_chunk_id: int = 0,
) -> list[Chunk]:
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
) -> list[Chunk]:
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
