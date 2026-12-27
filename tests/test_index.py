"""Tests for lexical index build, persistence, and loading."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

import src.index as index_module
from src.chunking import Chunk
from src.index import (
    CHUNKER_VERSION,
    INDEX_FORMAT_VERSION,
    SCORER_VERSION,
    TOKENIZER_VERSION,
    IndexNotFoundError,
    IndexReadError,
    build_index,
    load_index,
)


def make_corpus(root: Path) -> None:
    """Create a small polyglot corpus with skipped/binary files."""
    docs = root / "docs"
    docs.mkdir(parents=True)
    (docs / "lora.md").write_text(
        "# LoRA Adapters\n\nUse `max_model_len` when serving.\n",
        encoding="utf-8",
    )
    pkg = root / "pkg"
    pkg.mkdir()
    (pkg / "sampler.py").write_text(
        "class Sampler:\n"
        '    """Sample tokens."""\n'
        "    def sample(self, logits: list[float]) -> int:\n"
        "        return len(logits)\n",
        encoding="utf-8",
    )
    csrc = root / "csrc"
    csrc.mkdir()
    (csrc / "kernel.cu").write_text(
        "__global__ void kernel() {}\n",
        encoding="utf-8",
    )
    git_dir = root / ".git"
    git_dir.mkdir()
    (git_dir / "ignored.py").write_text(
        "def hidden() -> None:\n    pass\n",
        encoding="utf-8",
    )
    (root / "logo.png").write_bytes(b"\x89PNG\r\n")
    (root / "binary.txt").write_bytes(b"hello\x00world")


def test_build_and_load_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Build persists valid files and load restores the same index."""
    monkeypatch.chdir(tmp_path)
    make_corpus(Path("corpus"))
    manifest = build_index(
        corpus_root=Path("corpus"),
        output_dir=Path("out/index"),
        show_progress=False,
    )

    assert manifest.format_version == INDEX_FORMAT_VERSION
    assert manifest.chunker_version == CHUNKER_VERSION
    assert manifest.tokenizer_version == TOKENIZER_VERSION
    assert manifest.scorer_version == SCORER_VERSION
    assert manifest.max_chunk_size == 2000
    assert manifest.stats.file_count == 3
    assert manifest.stats.chunk_count > 0
    assert manifest.stats.term_count > 0
    assert manifest.stats.total_chars > 0
    assert len(manifest.index_hash) == 64

    expected_files = {
        "corpus/csrc/kernel.cu": Path("corpus/csrc/kernel.cu"),
        "corpus/docs/lora.md": Path("corpus/docs/lora.md"),
        "corpus/pkg/sampler.py": Path("corpus/pkg/sampler.py"),
    }
    assert set(manifest.files) == set(expected_files)
    for relative, source in expected_files.items():
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        assert manifest.files[relative] == digest

    index_dir = Path("out/index")
    chunk_lines = (index_dir / "chunks.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    chunks = [Chunk.model_validate_json(line) for line in chunk_lines]
    assert len(chunks) == manifest.stats.chunk_count
    for chunk in chunks:
        assert chunk.file_path in expected_files
        expected_hash = hashlib.sha256(
            chunk.body.encode("utf-8")
        ).hexdigest()
        assert chunk.content_hash == expected_hash
        source_text = Path(chunk.file_path).read_text(encoding="utf-8")
        assert chunk.body == source_text[
            chunk.first_character_index:chunk.last_character_index
        ]

    postings = json.loads(
        (index_dir / "postings.json").read_text(encoding="utf-8")
    )
    assert "max_model_len" in postings
    assert "lora" in postings
    lora_entry = postings["lora"][0]
    assert lora_entry["chunk_id"] >= 0
    assert lora_entry["fields"].get("heading_path", 0) >= 1

    loaded = load_index(index_dir)
    assert loaded.manifest == manifest
    assert loaded.chunks == chunks
    assert loaded.postings == postings
    assert loaded.chunks_by_id[chunks[0].chunk_id] == chunks[0]


def test_build_is_deterministic_and_replaces_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated builds produce the same hash and leave no temp files."""
    monkeypatch.chdir(tmp_path)
    make_corpus(Path("corpus"))
    first = build_index(
        Path("corpus"),
        Path("out/index"),
        show_progress=False,
    )
    first_index = load_index(Path("out/index"))
    second = build_index(
        Path("corpus"),
        Path("out/index"),
        show_progress=False,
    )
    second_index = load_index(Path("out/index"))

    assert first.index_hash == second.index_hash
    assert first.files == second.files
    assert first.stats == second.stats
    assert [chunk.content_hash for chunk in first_index.chunks] == [
        chunk.content_hash for chunk in second_index.chunks
    ]
    assert first_index.postings == second_index.postings
    assert [path.name for path in Path("out").iterdir()] == ["index"]


def test_max_chunk_size_cap_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The manifest records the capped max size and rejects non-positive."""
    monkeypatch.chdir(tmp_path)
    make_corpus(Path("corpus"))
    manifest = build_index(
        Path("corpus"),
        Path("out/index"),
        max_chunk_size=5000,
        show_progress=False,
    )
    assert manifest.max_chunk_size == 2000
    with pytest.raises(ValueError):
        build_index(
            Path("corpus"),
            Path("out/index"),
            max_chunk_size=0,
            show_progress=False,
        )


def test_failed_build_preserves_existing_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A build failure leaves the previous index untouched."""

    def fail_chunk(chunk: Chunk) -> dict[str, dict[str, int]]:
        raise RuntimeError("boom")

    monkeypatch.chdir(tmp_path)
    make_corpus(Path("corpus"))
    build_index(Path("corpus"), Path("out/index"), show_progress=False)
    before = load_index(Path("out/index")).manifest
    monkeypatch.setattr(index_module, "tokenize_chunk_fields", fail_chunk)
    with pytest.raises(RuntimeError):
        build_index(Path("corpus"), Path("out/index"), show_progress=False)
    after = load_index(Path("out/index"))
    assert after.manifest == before
    assert [path.name for path in Path("out").iterdir()] == ["index"]


def test_load_missing_index_raises(tmp_path: Path) -> None:
    """Missing index directory raises IndexNotFoundError."""
    with pytest.raises(IndexNotFoundError):
        load_index(tmp_path / "missing")


def test_load_malformed_index_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Corrupt manifest, chunks, postings, or hash are rejected cleanly."""
    monkeypatch.chdir(tmp_path)
    make_corpus(Path("corpus"))
    build_index(Path("corpus"), Path("out/index"), show_progress=False)
    index_dir = Path("out/index")
    cases = {
        "manifest.json": "not json",
        "chunks.jsonl": "{broken\n",
        "postings.json": "[]",
    }
    for name, content in cases.items():
        copy_dir = tmp_path / f"copy-{name.replace('.', '-')}"
        shutil.copytree(index_dir, copy_dir)
        (copy_dir / name).write_text(content, encoding="utf-8")
        with pytest.raises(IndexReadError):
            load_index(copy_dir)

    hash_copy = tmp_path / "copy-hash"
    shutil.copytree(index_dir, hash_copy)
    manifest_data = json.loads(
        (hash_copy / "manifest.json").read_text(encoding="utf-8")
    )
    manifest_data["files"]["corpus/docs/lora.md"] = "0" * 64
    (hash_copy / "manifest.json").write_text(
        json.dumps(manifest_data),
        encoding="utf-8",
    )
    with pytest.raises(IndexReadError):
        load_index(hash_copy)
