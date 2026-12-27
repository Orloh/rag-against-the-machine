"""Python Fire command-line interface for the RAG system."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import NoReturn

from pydantic import ValidationError

from src.index import (
    DEFAULT_CORPUS_ROOT,
    DEFAULT_INDEX_DIR,
    IndexNotFoundError,
    IndexReadError,
    build_index,
    load_index,
)
from src.models import (
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
)
from src.retrieval import Retriever


def _fail(message: str) -> NoReturn:
    """Print a clean error message and exit non-zero."""
    print(f"Error: {message}", file=sys.stderr)
    raise SystemExit(1)


def _open_retriever(index_dir: str) -> Retriever:
    """Load the index once and build a retriever."""
    try:
        index = load_index(Path(index_dir))
    except (IndexNotFoundError, IndexReadError) as exc:
        _fail(str(exc))
    return Retriever(index)


def _write_json_atomic(path: Path, payload: StudentSearchResults) -> None:
    """Write a search-results envelope atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload.model_dump_json(indent=2))
            handle.write("\n")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def index(
    max_chunk_size: int = 2000,
    corpus_root: str = str(DEFAULT_CORPUS_ROOT),
    index_dir: str = str(DEFAULT_INDEX_DIR),
) -> None:
    """Build and persist the lexical index."""
    try:
        build_index(
            corpus_root=Path(corpus_root),
            output_dir=Path(index_dir),
            max_chunk_size=max_chunk_size,
            show_progress=True,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        _fail(str(exc))


def search(
    query: str,
    k: int = 5,
    index_dir: str = str(DEFAULT_INDEX_DIR),
) -> None:
    """Print top-k sources for a single query as JSON."""
    if k < 0:
        _fail("k must be >= 0")
    retriever = _open_retriever(index_dir)
    sources = retriever.search(query, k)
    result = MinimalSearchResults(
        question_id=str(uuid.uuid4()),
        question=query,
        retrieved_sources=sources,
    )
    envelope = StudentSearchResults(search_results=[result], k=k)
    print(envelope.model_dump_json(indent=2))


def search_dataset(
    dataset_path: str,
    k: int = 5,
    save_directory: str = ".",
    index_dir: str = str(DEFAULT_INDEX_DIR),
) -> None:
    """Search a RagDataset and write StudentSearchResults JSON."""
    if k < 0:
        _fail("k must be >= 0")
    dataset_file = Path(dataset_path)
    try:
        with dataset_file.open("r", encoding="utf-8") as handle:
            raw_data = json.load(handle)
    except OSError as exc:
        _fail(f"Failed to read dataset {dataset_file}: {exc}")
    except json.JSONDecodeError as exc:
        _fail(f"Malformed dataset JSON {dataset_file}: {exc}")
    try:
        dataset = RagDataset.model_validate(raw_data)
    except ValidationError as exc:
        _fail(f"Invalid dataset {dataset_file}: {exc}")

    retriever = _open_retriever(index_dir)
    results: list[MinimalSearchResults] = []
    for question in dataset.rag_questions:
        sources = retriever.search(question.question, k)
        results.append(
            MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources,
            )
        )
    envelope = StudentSearchResults(search_results=results, k=k)
    output_path = Path(save_directory) / f"{dataset_file.stem}.json"
    try:
        _write_json_atomic(output_path, envelope)
    except OSError as exc:
        _fail(f"Failed to write results to {output_path}: {exc}")


def answer(query: str, k: int = 5) -> None:
    """Placeholder for grounded answer generation."""
    _fail("answer is not implemented yet")


def answer_dataset(
    student_search_results_path: str,
    save_directory: str = ".",
) -> None:
    """Placeholder for dataset answer generation."""
    _fail("answer_dataset is not implemented yet")


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
) -> None:
    """Placeholder for local recall@k evaluation."""
    _fail("evaluate is not implemented yet")
