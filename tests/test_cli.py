"""Tests for the Python Fire CLI commands."""

import json
from pathlib import Path

import pytest

from src import cli
from src.index import build_index
from src.models import StudentSearchResults


def make_cli_corpus(root: Path) -> None:
    """Create a small corpus for CLI tests."""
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
        "def sample(max_model_len: int) -> int:\n"
        "    return max_model_len\n",
        encoding="utf-8",
    )


def make_cli_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Build an index for CLI tests."""
    monkeypatch.chdir(tmp_path)
    make_cli_corpus(Path("corpus"))
    build_index(
        corpus_root=Path("corpus"),
        output_dir=Path("index"),
        show_progress=False,
    )
    return Path("index")


def test_cli_index_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The index CLI command builds the persisted index."""
    monkeypatch.chdir(tmp_path)
    make_cli_corpus(Path("corpus"))
    cli.index(
        max_chunk_size=2000,
        corpus_root="corpus",
        index_dir="cli-index",
    )
    assert (Path("cli-index") / "manifest.json").is_file()
    assert (Path("cli-index") / "chunks.jsonl").is_file()
    assert (Path("cli-index") / "postings.json").is_file()


def test_cli_search_outputs_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The search CLI command prints a StudentSearchResults envelope."""
    index_dir = make_cli_index(tmp_path, monkeypatch)
    cli.search("LoRA adapter", k=2, index_dir=str(index_dir))
    output = capsys.readouterr().out
    parsed = StudentSearchResults.model_validate_json(output)
    assert parsed.k == 2
    assert len(parsed.search_results) == 1
    result = parsed.search_results[0]
    assert result.question == "LoRA adapter"
    assert result.retrieved_sources
    assert result.retrieved_sources[0].file_path == "corpus/docs/lora.md"


def test_cli_search_edge_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Empty query and k=0 produce valid empty results."""
    index_dir = make_cli_index(tmp_path, monkeypatch)
    cli.search("", k=5, index_dir=str(index_dir))
    empty_query = StudentSearchResults.model_validate_json(
        capsys.readouterr().out
    )
    assert empty_query.search_results[0].retrieved_sources == []

    cli.search("lora", k=0, index_dir=str(index_dir))
    zero_k = StudentSearchResults.model_validate_json(
        capsys.readouterr().out
    )
    assert zero_k.k == 0
    assert zero_k.search_results[0].retrieved_sources == []


def test_cli_search_missing_index_is_clean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing index exits non-zero with a user-facing error."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc_info:
        cli.search("lora", k=1, index_dir="missing-index")
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "Error:" in captured.err
    assert "Traceback" not in captured.err


def test_cli_search_dataset_writes_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """search_dataset writes the scoped output file with valid schema."""
    index_dir = make_cli_index(tmp_path, monkeypatch)
    dataset_path = tmp_path / "dataset_docs_public.json"
    dataset_path.write_text(
        json.dumps(
            {
                "rag_questions": [
                    {
                        "question_id": "q1",
                        "question": "How do I load a LoRA adapter?",
                    },
                    {
                        "question_id": "q2",
                        "question": "What is max_model_len?",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "output" / "UnansweredQuestions"
    cli.search_dataset(
        dataset_path=str(dataset_path),
        k=2,
        save_directory=str(output_dir),
        index_dir=str(index_dir),
    )
    output_file = output_dir / "dataset_docs_public.json"
    assert output_file.is_file()
    parsed = StudentSearchResults.model_validate_json(
        output_file.read_text(encoding="utf-8")
    )
    assert parsed.k == 2
    assert [result.question_id for result in parsed.search_results] == [
        "q1",
        "q2",
    ]
    assert parsed.search_results[0].retrieved_sources[0].file_path == (
        "corpus/docs/lora.md"
    )
    assert [path.name for path in output_dir.iterdir()] == [
        "dataset_docs_public.json"
    ]


def test_cli_search_dataset_bad_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing or malformed datasets fail cleanly without output files."""
    index_dir = make_cli_index(tmp_path, monkeypatch)
    output_dir = tmp_path / "out"
    with pytest.raises(SystemExit):
        cli.search_dataset(
            dataset_path=str(tmp_path / "missing.json"),
            k=2,
            save_directory=str(output_dir),
            index_dir=str(index_dir),
        )
    assert "Error:" in capsys.readouterr().err

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{bad json", encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.search_dataset(
            dataset_path=str(bad_file),
            k=2,
            save_directory=str(output_dir),
            index_dir=str(index_dir),
        )
    assert "Error:" in capsys.readouterr().err
    assert not output_dir.exists()
