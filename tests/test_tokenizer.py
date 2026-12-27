"""Tests for the shared code-aware tokenizer."""

from src.chunking import chunk_text
from src.tokenizer import (
    TOKEN_FIELDS,
    expand_token,
    term_frequencies,
    tokenize,
    tokenize_chunk_fields,
    tokenize_fields,
    tokenize_path,
    tokenize_query,
)


def test_expand_snake_case() -> None:
    """Snake-case identifiers emit raw and split variants."""
    assert expand_token("max_model_len") == [
        "max_model_len",
        "max",
        "model",
        "len",
    ]


def test_expand_camel_case() -> None:
    """CamelCase identifiers emit raw and split variants."""
    assert expand_token("enablePrefixCaching") == [
        "enableprefixcaching",
        "enable",
        "prefix",
        "caching",
    ]


def test_expand_dunder_upper_and_digits() -> None:
    """Dunders, upper snake, and digit suffixes are handled."""
    assert expand_token("__init__") == ["__init__", "init"]
    assert expand_token("TYPE_CHECKING") == [
        "type_checking",
        "type",
        "checking",
    ]
    assert expand_token("FP8_MIN") == ["fp8_min", "fp", "8", "min"]
    assert expand_token("sm100_mla") == ["sm100_mla", "sm", "100", "mla"]


def test_expand_rejects_punctuation_only() -> None:
    """Punctuation and pure-underscore tokens are dropped."""
    assert expand_token("___") == []
    assert expand_token("") == []
    assert tokenize("--- ... ///") == []


def test_code_stopwords_are_preserved() -> None:
    """Code keywords are not removed by prose stopword lists."""
    tokens = tokenize("self.return_value = def return True")
    for expected in ("self", "return_value", "return", "value", "def"):
        assert expected in tokens


def test_tokenize_path() -> None:
    """Paths split on separators and preserve camel-case parts."""
    tokens = tokenize_path(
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
    camel_tokens = tokenize_path("vllm/maxModelLen.py")
    assert "maxmodellen" in camel_tokens
    assert "max" in camel_tokens
    assert "model" in camel_tokens
    assert "len" in camel_tokens


def test_term_frequencies_counts_occurrences() -> None:
    """Repeated occurrences increment counts, including split variants."""
    counts = term_frequencies("max_model_len max_model_len")
    assert counts["max_model_len"] == 2
    assert counts["max"] == 2
    assert counts["model"] == 2
    assert counts["len"] == 2


def test_empty_inputs() -> None:
    """Empty inputs produce empty token lists and count maps."""
    assert tokenize("") == []
    assert tokenize_query("") == []
    assert tokenize_path("") == []
    assert term_frequencies("") == {}


def test_query_and_index_tokenization_parity() -> None:
    """Queries and indexed text use identical tokenization rules."""
    query = "How do I set max_model_len?"
    assert tokenize_query(query) == tokenize(query)
    text = "def loader(max_model_len: int) -> None:\n    pass\n"
    path = "data/raw/vllm-0.10.1/vllm/config.py"
    chunks = chunk_text(text, path)
    fields = tokenize_chunk_fields(chunks[0])
    indexed_tokens = {
        token
        for counts in fields.values()
        for token in counts
    }
    for token in tokenize_query("max_model_len"):
        assert token in indexed_tokens


def test_tokenize_fields_returns_all_tagged_fields() -> None:
    """All six fields are present with term frequencies."""
    fields = tokenize_fields(
        {
            "identifier": "max_model_len",
            "signature": "def loader(max_model_len)",
            "docstring": "Load model settings.",
            "body": "value = max_model_len",
            "heading_path": "LoRA Adapters",
            "path": "docs/features/lora.md",
        }
    )
    assert tuple(fields) == TOKEN_FIELDS
    assert fields["identifier"]["max_model_len"] == 1
    assert fields["signature"]["max_model_len"] == 1
    assert fields["docstring"]["load"] == 1
    assert fields["body"]["value"] == 1
    assert fields["heading_path"]["lora"] == 1
    assert fields["path"]["lora"] == 1


def test_tokenize_chunk_fields_enrichment() -> None:
    """Chunk fields populate identifiers, signature, docstring, and path."""
    text = (
        "@decorator\n"
        "def answer(value: int) -> int:\n"
        '    """Return doubled value."""\n'
        "    return value * 2\n"
    )
    path = "data/raw/vllm-0.10.1/pkg/tools.py"
    chunks = chunk_text(text, path)
    fields = tokenize_chunk_fields(chunks[0])
    assert set(fields) == set(TOKEN_FIELDS)
    assert "answer" in fields["identifier"]
    assert "value" in fields["identifier"]
    assert "answer" in fields["signature"]
    assert "decorator" in fields["signature"]
    assert "doubled" in fields["docstring"]
    assert "return" in fields["body"]
    assert "tools" in fields["heading_path"]
    assert "pkg" in fields["path"]
    assert "py" in fields["path"]
