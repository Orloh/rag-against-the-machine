"""Corpus chunkers for Python, Markdown, and plain text files."""

from .base import (
    BINARY_EXTENSIONS,
    MAX_SOURCE_CHARS,
    PATH_TOKEN_RE,
    SKIP_DIRS,
    Chunk,
    Kind,
    path_tokens_for,
)
from .documents import ADMONITION_RE, FENCE_OPEN_RE, HEADING_RE
from .router import (
    chunk_file,
    chunk_text,
    discover_files,
    infer_kind,
    read_text_file,
)

__all__ = [
    "ADMONITION_RE",
    "BINARY_EXTENSIONS",
    "Chunk",
    "FENCE_OPEN_RE",
    "HEADING_RE",
    "Kind",
    "MAX_SOURCE_CHARS",
    "PATH_TOKEN_RE",
    "SKIP_DIRS",
    "chunk_file",
    "chunk_text",
    "discover_files",
    "infer_kind",
    "path_tokens_for",
    "read_text_file",
]
