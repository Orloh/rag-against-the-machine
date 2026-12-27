"""Tests for BM25F lexical retrieval."""

from pathlib import Path

import pytest

from src.index import build_index, load_index
from src.retrieval import Retriever, search


def make_retrieval_corpus(root: Path) -> None:
    """Create a small corpus with distinct docs, code, and tie files."""
    docs = root / "docs"
    docs.mkdir(parents=True)
    (docs / "lora.md").write_text(
        "# LoRA Adapters\n\n"
        "Serve LoRA adapters with the `/v1/load_lora_adapter` endpoint.\n",
        encoding="utf-8",
    )
    pkg = root / "pkg"
    pkg.mkdir()
    (pkg / "sampler.py").write_text(
        "class Sampler:\n"
        '    """Sample tokens."""\n'
        "    def sample(self, max_model_len: int) -> int:\n"
        "        return max_model_len\n",
        encoding="utf-8",
    )
    tie = root / "tie"
    tie.mkdir()
    tie_text = 'def needle() -> str:\n    return "needle"\n'
    (tie / "a.py").write_text(tie_text, encoding="utf-8")
    (tie / "b.py").write_text(tie_text, encoding="utf-8")


def build_test_retriever(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Retriever:
    """Build, load, and wrap a test index."""
    monkeypatch.chdir(tmp_path)
    make_retrieval_corpus(Path("corpus"))
    build_index(
        corpus_root=Path("corpus"),
        output_dir=Path("index"),
        show_progress=False,
    )
    return Retriever(load_index(Path("index")))


def test_search_returns_relevant_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queries retrieve valid MinimalSource spans from relevant files."""
    retriever = build_test_retriever(tmp_path, monkeypatch)
    lora_sources = retriever.search(
        "How do I load a LoRA adapter?",
        k=3,
    )
    assert lora_sources
    assert lora_sources[0].file_path == "corpus/docs/lora.md"
    for source in lora_sources:
        assert source.last_character_index > source.first_character_index
        width = source.last_character_index - source.first_character_index
        assert width <= 2000

    code_sources = retriever.search("max_model_len", k=3)
    assert code_sources
    assert code_sources[0].file_path == "corpus/pkg/sampler.py"


def test_empty_unknown_and_zero_k(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty, unknown, and k=0 queries return no sources."""
    retriever = build_test_retriever(tmp_path, monkeypatch)
    assert retriever.search("", 5) == []
    assert retriever.search("   ", 5) == []
    assert retriever.search("lora", 0) == []
    assert retriever.search("zzzunknowntermxyz", 5) == []


def test_top_k_limit_and_convenience_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Top-k limits results and the convenience function matches Retriever."""
    retriever = build_test_retriever(tmp_path, monkeypatch)
    assert len(retriever.search("needle", k=1)) == 1
    assert retriever.search("needle", k=1) == search(
        retriever.index,
        "needle",
        k=1,
    )


def test_deterministic_tie_ordering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equal scores are ordered by path then offset."""
    retriever = build_test_retriever(tmp_path, monkeypatch)
    first = retriever.search("needle", k=5)
    second = retriever.search("needle", k=5)
    assert first == second
    paths = [source.file_path for source in first]
    assert paths[:2] == ["corpus/tie/a.py", "corpus/tie/b.py"]
