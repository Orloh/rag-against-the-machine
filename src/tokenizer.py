"""Code-aware lexical tokenizer shared by indexing and query time."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from src.chunking import Chunk

TokenField = Literal[
    "identifier",
    "signature",
    "docstring",
    "body",
    "heading_path",
    "path",
]

TOKEN_FIELDS: tuple[TokenField, ...] = (
    "identifier",
    "signature",
    "docstring",
    "body",
    "heading_path",
    "path",
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_PATH_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")
_CAMEL_SPLIT_RE = re.compile(
    r"[A-Z]+(?=[A-Z][a-z]|[0-9]|$)|[A-Z]?[a-z]+|[0-9]+|[A-Z]+"
)
_PY_DEF_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+")


def expand_token(raw: str) -> list[str]:
    """Expand one identifier token into raw, stripped, and split variants."""
    base = raw.strip("_")
    if not base or not any(char.isalnum() for char in base):
        return []

    tokens: list[str] = []
    seen: set[str] = set()

    def add(token: str) -> None:
        if token and token not in seen:
            seen.add(token)
            tokens.append(token)

    add(raw.lower())
    add(base.lower())
    for segment in base.split("_"):
        if not segment:
            continue
        for part in _CAMEL_SPLIT_RE.findall(segment):
            add(part.lower())
    return tokens


def tokenize(text: str) -> list[str]:
    """Tokenize text into raw and split code-aware tokens."""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        tokens.extend(expand_token(match.group(0)))
    return tokens


def tokenize_query(query: str) -> list[str]:
    """Tokenize a query with the same tokenizer used at index time."""
    return tokenize(query)


def tokenize_path(file_path: str) -> list[str]:
    """Tokenize a file path by path separators and identifier parts."""
    tokens: list[str] = []
    for segment in _PATH_SPLIT_RE.split(file_path):
        if segment:
            tokens.extend(expand_token(segment))
    return tokens


def _count_tokens(tokens: list[str]) -> dict[str, int]:
    """Count token occurrences deterministically."""
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


def term_frequencies(text: str) -> dict[str, int]:
    """Return term frequencies from the shared tokenizer."""
    return _count_tokens(tokenize(text))


def tokenize_fields(
    fields: Mapping[TokenField, str],
) -> dict[TokenField, dict[str, int]]:
    """Return per-field term frequencies for the tagged lexical fields."""
    result: dict[TokenField, dict[str, int]] = {}
    for field in TOKEN_FIELDS:
        result[field] = term_frequencies(fields.get(field, ""))
    return result


def _extract_signature(chunk: Chunk) -> str:
    """Extract a Python def/class signature (with decorators) from a chunk."""
    if chunk.kind != "python":
        return ""
    lines = chunk.body.splitlines()
    for index, line in enumerate(lines):
        if _PY_DEF_RE.match(line):
            start_index = index
            while start_index > 0:
                previous = lines[start_index - 1].lstrip()
                if not previous.startswith("@"):
                    break
                start_index -= 1
            collected = lines[start_index:index + 1]
            if ":" not in line:
                for follow in lines[index + 1:index + 6]:
                    collected.append(follow)
                    if ":" in follow:
                        break
            return "\n".join(collected)
    return ""


def tokenize_chunk_fields(chunk: Chunk) -> dict[TokenField, dict[str, int]]:
    """Return field-tagged term frequencies for one chunk."""
    fields: dict[TokenField, str] = {
        "identifier": " ".join(chunk.identifiers),
        "signature": _extract_signature(chunk),
        "docstring": chunk.docstring,
        "body": chunk.body,
        "heading_path": " ".join(chunk.heading_path),
        "path": "",
    }
    result = tokenize_fields(fields)
    result["path"] = _count_tokens(tokenize_path(chunk.file_path))
    return result
