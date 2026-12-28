"""Tests for the Python, Markdown, and plain-text chunkers."""

from pathlib import Path

from src.chunking import (
    Chunk,
    chunk_file,
    chunk_text,
    discover_files,
    infer_kind,
    path_tokens_for,
)


def assert_invariants(
    text: str,
    chunks: list[Chunk],
    max_size: int = 2000,
) -> None:
    """Assert every chunk obeys offset, size, and body invariants."""
    for chunk in chunks:
        start = chunk.first_character_index
        end = chunk.last_character_index
        assert 0 <= start < end <= len(text)
        assert end - start <= min(max_size, 2000)
        assert chunk.body == text[start:end]
        assert chunk.body.strip() == chunk.body


def test_infer_kind_uses_suffix_registry() -> None:
    """Known suffixes map to their kind; others default to text."""
    assert infer_kind("pkg/mod.py") == "python"
    assert infer_kind("docs/guide.MD") == "markdown"
    assert infer_kind("docs/guide.markdown") == "markdown"
    assert infer_kind("csrc/kernel.c") == "text"
    assert infer_kind("pkg/notes.txt") == "text"


def test_path_tokens_for() -> None:
    """Paths split into lowercase alphanumeric tokens."""
    tokens = path_tokens_for(
        "data/raw/vllm-0.10.1/docs/features/lora.md"
    )
    assert tokens == [
        "data",
        "raw",
        "vllm",
        "0",
        "10",
        "1",
        "docs",
        "features",
        "lora",
        "md",
    ]


def test_python_function_keeps_decorator_docstring_and_body() -> None:
    """Small functions stay together as one logical unit."""
    text = (
        "import functools\n\n"
        "@functools.cache\n"
        "def answer(value: int) -> int:\n"
        '    """Return doubled value."""\n'
        "    return value * 2\n"
    )
    path = "data/raw/vllm-0.10.1/pkg/tools.py"
    chunks = chunk_text(text, path, max_chunk_size=2000)
    assert_invariants(text, chunks)
    function_chunks = [
        chunk for chunk in chunks if "def answer" in chunk.body
    ]
    assert len(function_chunks) == 1
    chunk = function_chunks[0]
    assert "@functools.cache" in chunk.body
    assert '"""Return doubled value."""' in chunk.body
    assert "return value * 2" in chunk.body
    assert chunk.heading_path == ["tools", "answer"]
    assert "answer" in chunk.identifiers
    assert "value" in chunk.identifiers
    assert chunk.docstring == "Return doubled value."
    assert chunk.kind == "python"


def test_python_class_header_and_method_chunks() -> None:
    """Classes split into header and method chunks with qualified paths."""
    text = (
        "class Sampler:\n"
        '    """Sample tokens."""\n'
        "    temperature = 1.0\n\n"
        "    def sample(self, logits: list[float]) -> int:\n"
        "        return len(logits)\n"
    )
    path = "data/raw/vllm-0.10.1/pkg/sampler.py"
    chunks = chunk_text(text, path, max_chunk_size=2000)
    assert_invariants(text, chunks)
    headers = [
        chunk for chunk in chunks if "class Sampler" in chunk.body
    ]
    methods = [chunk for chunk in chunks if "def sample" in chunk.body]
    assert len(headers) == 1
    assert len(methods) == 1
    assert headers[0].heading_path == ["sampler", "Sampler"]
    assert "Sampler" in headers[0].identifiers
    assert headers[0].docstring == "Sample tokens."
    method = methods[0]
    assert method.heading_path == ["sampler", "Sampler", "sample"]
    assert "sample" in method.identifiers
    assert "logits" in method.identifiers


def test_python_oversized_function_is_split() -> None:
    """Oversized functions split into valid chunks under the max size."""
    body_lines = [
        f"    value_{index} = {index}" for index in range(40)
    ]
    text = "def big() -> int:\n" + "\n".join(body_lines) + "\n"
    path = "data/raw/vllm-0.10.1/pkg/big.py"
    chunks = chunk_text(text, path, max_chunk_size=120)
    assert len(chunks) > 1
    assert_invariants(text, chunks, max_size=120)
    for chunk in chunks:
        assert chunk.heading_path == ["big", "big"]


def test_python_syntax_error_falls_back() -> None:
    """Invalid Python still yields valid plain-text chunks."""
    text = "def broken(:\n    pass\n"
    path = "data/raw/vllm-0.10.1/pkg/broken.py"
    chunks = chunk_text(text, path, max_chunk_size=50)
    assert chunks
    assert_invariants(text, chunks, max_size=50)
    assert all(chunk.kind == "python" for chunk in chunks)


def test_markdown_headings_and_protected_blocks() -> None:
    """Markdown keeps fences/tables intact and carries heading paths."""
    fence = "```python\ndef load_lora():\n    return True\n```"
    table = (
        "| Name | Value |\n"
        "| --- | --- |\n"
        "| alpha | one |\n"
        "| beta | two |"
    )
    admonition = (
        '??? note "Example"\n'
        "    indented code line one\n"
        "    indented code line two"
    )
    text = (
        "---\n"
        "title: Test\n"
        "---\n"
        "# LoRA Adapters\n\n"
        "Intro paragraph about adapters and serving.\n\n"
        f"{fence}\n\n"
        "## Serving\n\n"
        f"{table}\n\n"
        f"{admonition}\n\n"
        "Final paragraph about serving adapters.\n"
    )
    path = "data/raw/vllm-0.10.1/docs/features/lora.md"
    chunks = chunk_text(text, path, max_chunk_size=220)
    assert_invariants(text, chunks, max_size=220)
    paths = [chunk.heading_path for chunk in chunks]
    assert [] in paths
    assert ["LoRA Adapters"] in paths
    assert ["LoRA Adapters", "Serving"] in paths
    for protected in (fence, table, admonition):
        start = text.index(protected)
        end = start + len(protected)
        overlapping = [
            chunk
            for chunk in chunks
            if chunk.first_character_index < end
            and chunk.last_character_index > start
        ]
        assert overlapping
        for chunk in overlapping:
            assert chunk.first_character_index <= start
            assert chunk.last_character_index >= end


def test_markdown_headings_inside_fence_are_ignored() -> None:
    """A hash line inside a fenced block is not a heading."""
    text = (
        "# Real Heading\n\n"
        "```bash\n"
        "# not a heading\n"
        "echo hi\n"
        "```\n"
    )
    state = "data/raw/vllm-0.10.1/docs/features/x.md"
    chunks = chunk_text(text, state, max_chunk_size=2000)
    assert_invariants(text, chunks)
    assert all(
        chunk.heading_path == ["Real Heading"] for chunk in chunks
    )


def test_plain_text_fallback_long_file() -> None:
    """Unknown extensions use text fallback and respect the size limit."""
    lines = [f"line number {index} " + "x" * 30 for index in range(30)]
    text = "\n".join(lines)
    path = "data/raw/vllm-0.10.1/csrc/kernel.cu"
    chunks = chunk_text(text, path, max_chunk_size=160)
    assert len(chunks) > 1
    assert_invariants(text, chunks, max_size=160)
    assert all(chunk.kind == "text" for chunk in chunks)
    assert all(chunk.heading_path == [] for chunk in chunks)
    assert chunks[0].path_tokens[:3] == ["data", "raw", "vllm"]


def test_max_chunk_size_is_capped_at_2000() -> None:
    """Chunk spans never exceed the grader limit even if asked for more."""
    text = "word " * 1000
    path = "data/raw/vllm-0.10.1/pkg/long.txt"
    chunks = chunk_text(text, path, max_chunk_size=5000)
    assert_invariants(text, chunks, max_size=2000)


def test_empty_text_produces_no_chunks() -> None:
    """Whitespace-only input produces no chunks."""
    assert chunk_text("   \n\n", "a.py") == []


def test_chunk_ids_start_at_requested_offset() -> None:
    """Chunk ids are sequential starting from start_chunk_id."""
    text = "def a():\n    return 1\n\ndef b():\n    return 2\n"
    chunks = chunk_text(
        text,
        "data/raw/vllm-0.10.1/pkg/mod.py",
        start_chunk_id=10,
    )
    assert [chunk.chunk_id for chunk in chunks] == list(
        range(10, 10 + len(chunks))
    )


def test_discover_and_chunk_file_skip_rules(tmp_path: Path) -> None:
    """Binary, image, and .git files are skipped; text files are chunked."""
    good = tmp_path / "good.py"
    good.write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    ignored = git_dir / "ignored.py"
    ignored.write_text("def hidden() -> int:\n    return 0\n")
    image = tmp_path / "logo.png"
    image.write_bytes(b"\x89PNG\r\n")
    binary = tmp_path / "binary.txt"
    binary.write_bytes(b"hello\x00world")
    nested = tmp_path / "csrc"
    nested.mkdir()
    kernel = nested / "kernel.cu"
    kernel.write_text("__global__ void k() {}\n", encoding="utf-8")

    found = [
        path.relative_to(tmp_path).as_posix()
        for path in discover_files(tmp_path)
    ]
    assert found == ["binary.txt", "csrc/kernel.cu", "good.py"]
    assert ignored not in discover_files(tmp_path)
    assert chunk_file(ignored) == []
    assert chunk_file(image) == []
    assert chunk_file(binary) == []
    assert chunk_file(good)
    assert chunk_file(kernel)
