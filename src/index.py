"""Build, persist, and load the lexical index."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

from pydantic import BaseModel, ValidationError
from tqdm import tqdm

from src.chunking import (
    MAX_SOURCE_CHARS,
    Chunk,
    chunk_text,
    discover_files,
    infer_kind,
)
from src.tokenizer import tokenize_chunk_fields

INDEX_FORMAT_VERSION = "1"
INDEX_VERSION = "1"
CHUNKER_VERSION = "1"
TOKENIZER_VERSION = "1"
SCORER_VERSION = "1"

DEFAULT_CORPUS_ROOT = Path("data/raw")
DEFAULT_INDEX_DIR = Path("data/processed/index")


class Posting(TypedDict):
    """One posting entry for a term within a chunk."""

    chunk_id: int
    fields: dict[str, int]


Postings = dict[str, list[Posting]]


class IndexStats(BaseModel):
    """Corpus statistics stored in the index manifest."""

    file_count: int
    chunk_count: int
    term_count: int
    total_chars: int


class IndexManifest(BaseModel):
    """Metadata and hashes describing a persisted index."""

    format_version: str
    index_version: str
    index_hash: str
    chunker_version: str
    tokenizer_version: str
    scorer_version: str
    corpus_root: str
    max_chunk_size: int
    created_at: str
    stats: IndexStats
    files: dict[str, str]


class IndexNotFoundError(FileNotFoundError):
    """Raised when an index directory or required file is missing."""


class IndexReadError(ValueError):
    """Raised when persisted index data is malformed or corrupt."""


class Index:
    """In-memory lexical index loaded from disk."""

    def __init__(
        self,
        manifest: IndexManifest,
        chunks: list[Chunk],
        postings: Postings,
    ) -> None:
        self.manifest = manifest
        self.chunks = chunks
        self.postings = postings
        self.chunks_by_id: dict[int, Chunk] = {
            chunk.chunk_id: chunk for chunk in chunks
        }


def _compute_index_hash(
    *,
    format_version: str,
    index_version: str,
    chunker_version: str,
    tokenizer_version: str,
    scorer_version: str,
    max_chunk_size: int,
    files: dict[str, str],
) -> str:
    """Compute a deterministic hash over index versions and source hashes."""
    payload = {
        "format_version": format_version,
        "index_version": index_version,
        "chunker_version": chunker_version,
        "tokenizer_version": tokenizer_version,
        "scorer_version": scorer_version,
        "max_chunk_size": max_chunk_size,
        "files": files,
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _manifest_hash(manifest: IndexManifest) -> str:
    """Recompute the expected index hash from a manifest."""
    return _compute_index_hash(
        format_version=manifest.format_version,
        index_version=manifest.index_version,
        chunker_version=manifest.chunker_version,
        tokenizer_version=manifest.tokenizer_version,
        scorer_version=manifest.scorer_version,
        max_chunk_size=manifest.max_chunk_size,
        files=manifest.files,
    )


def _read_source(path: Path) -> tuple[bytes, str] | None:
    """Read raw bytes and UTF-8 text, skipping binary/undecodable files."""
    try:
        with path.open("rb") as handle:
            raw = handle.read()
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return raw, text


def _remove_path(path: Path) -> None:
    """Remove a file or directory tree if it exists."""
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _persist_index(
    output_dir: Path,
    manifest: IndexManifest,
    chunks: list[Chunk],
    postings: Postings,
) -> None:
    """Write index files atomically into output_dir."""
    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=parent)
    )
    backup_dir: Path | None = None
    try:
        manifest_path = temp_dir / "manifest.json"
        with manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(
                manifest.model_dump(),
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")
        chunks_path = temp_dir / "chunks.jsonl"
        with chunks_path.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(chunk.model_dump_json())
                handle.write("\n")
        postings_path = temp_dir / "postings.json"
        with postings_path.open("w", encoding="utf-8") as handle:
            json.dump(
                postings,
                handle,
                sort_keys=True,
                separators=(",", ":"),
            )
        if output_dir.exists():
            backup_dir = output_dir.with_name(
                f".{output_dir.name}.backup"
            )
            _remove_path(backup_dir)
            output_dir.rename(backup_dir)
        try:
            temp_dir.rename(output_dir)
        except OSError:
            if backup_dir is not None and backup_dir.exists():
                backup_dir.rename(output_dir)
            raise
        if backup_dir is not None:
            _remove_path(backup_dir)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)


def build_index(
    corpus_root: Path | str = DEFAULT_CORPUS_ROOT,
    output_dir: Path | str = DEFAULT_INDEX_DIR,
    max_chunk_size: int = MAX_SOURCE_CHARS,
    show_progress: bool = True,
) -> IndexManifest:
    """Chunk, tokenize, and persist a lexical index for the corpus."""
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be positive")
    effective_max = min(max_chunk_size, MAX_SOURCE_CHARS)
    root = Path(corpus_root)
    out_dir = Path(output_dir)

    paths = discover_files(root)
    chunks: list[Chunk] = []
    postings: Postings = {}
    files: dict[str, str] = {}
    total_chars = 0
    next_chunk_id = 0

    iterator = tqdm(
        paths,
        desc="Indexing",
        unit="file",
        disable=not show_progress,
    )
    for path in iterator:
        source = _read_source(path)
        if source is None:
            continue
        raw, text = source
        path_str = path.as_posix()
        files[path_str] = hashlib.sha256(raw).hexdigest()
        total_chars += len(text)
        file_chunks = chunk_text(
            text,
            path_str,
            max_chunk_size=effective_max,
            kind=infer_kind(path_str),
            start_chunk_id=next_chunk_id,
        )
        for chunk in file_chunks:
            if not chunk.content_hash:
                chunk.content_hash = hashlib.sha256(
                    chunk.body.encode("utf-8")
                ).hexdigest()
            field_counts = tokenize_chunk_fields(chunk)
            term_fields: dict[str, dict[str, int]] = {}
            for field, counts in field_counts.items():
                for term, count in counts.items():
                    term_fields.setdefault(term, {})[field] = count
            for term, fields_map in term_fields.items():
                postings.setdefault(term, []).append(
                    {"chunk_id": chunk.chunk_id, "fields": fields_map}
                )
            chunks.append(chunk)
        next_chunk_id += len(file_chunks)

    sorted_files = dict(sorted(files.items()))
    index_hash = _compute_index_hash(
        format_version=INDEX_FORMAT_VERSION,
        index_version=INDEX_VERSION,
        chunker_version=CHUNKER_VERSION,
        tokenizer_version=TOKENIZER_VERSION,
        scorer_version=SCORER_VERSION,
        max_chunk_size=effective_max,
        files=sorted_files,
    )
    manifest = IndexManifest(
        format_version=INDEX_FORMAT_VERSION,
        index_version=INDEX_VERSION,
        index_hash=index_hash,
        chunker_version=CHUNKER_VERSION,
        tokenizer_version=TOKENIZER_VERSION,
        scorer_version=SCORER_VERSION,
        corpus_root=root.as_posix(),
        max_chunk_size=effective_max,
        created_at=datetime.now(timezone.utc).isoformat(),
        stats=IndexStats(
            file_count=len(sorted_files),
            chunk_count=len(chunks),
            term_count=len(postings),
            total_chars=total_chars,
        ),
        files=sorted_files,
    )
    _persist_index(out_dir, manifest, chunks, postings)
    return manifest


def _validate_postings(raw: object) -> Postings:
    """Validate the loaded postings JSON structure."""
    if not isinstance(raw, dict):
        raise IndexReadError("postings.json must contain an object")
    postings: Postings = {}
    for term, value in raw.items():
        if not isinstance(term, str) or not isinstance(value, list):
            raise IndexReadError("postings.json has an invalid term entry")
        entries: list[Posting] = []
        for entry in value:
            if not isinstance(entry, dict):
                raise IndexReadError("Invalid posting entry")
            chunk_id = entry.get("chunk_id")
            fields = entry.get("fields")
            if not isinstance(chunk_id, int) or isinstance(chunk_id, bool):
                raise IndexReadError("Posting chunk_id must be an integer")
            if not isinstance(fields, dict):
                raise IndexReadError("Posting fields must be an object")
            field_counts: dict[str, int] = {}
            for field, count in fields.items():
                if (
                    not isinstance(field, str)
                    or not isinstance(count, int)
                    or isinstance(count, bool)
                ):
                    raise IndexReadError(
                        "Posting field counts must be integers"
                    )
                field_counts[field] = count
            entries.append({"chunk_id": chunk_id, "fields": field_counts})
        postings[term] = entries
    return postings


def load_index(index_dir: Path | str = DEFAULT_INDEX_DIR) -> Index:
    """Load a persisted index once from disk."""
    directory = Path(index_dir)
    manifest_path = directory / "manifest.json"
    chunks_path = directory / "chunks.jsonl"
    postings_path = directory / "postings.json"
    for required in (manifest_path, chunks_path, postings_path):
        if not required.is_file():
            raise IndexNotFoundError(f"Index file not found: {required}")

    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = IndexManifest.model_validate(json.load(handle))
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise IndexReadError(f"Failed to read manifest: {exc}") from exc

    if manifest.index_hash != _manifest_hash(manifest):
        raise IndexReadError("Index hash mismatch: manifest is corrupt")

    chunks: list[Chunk] = []
    try:
        with chunks_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    chunks.append(Chunk.model_validate_json(stripped))
                except (ValidationError, ValueError) as exc:
                    raise IndexReadError(
                        f"Invalid chunk record on line {line_number}: {exc}"
                    ) from exc
    except OSError as exc:
        raise IndexReadError(f"Failed to read chunks: {exc}") from exc

    try:
        with postings_path.open("r", encoding="utf-8") as handle:
            raw_postings = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise IndexReadError(f"Failed to read postings: {exc}") from exc

    postings = _validate_postings(raw_postings)
    return Index(manifest=manifest, chunks=chunks, postings=postings)
