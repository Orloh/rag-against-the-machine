"""Tests for the required Pydantic models."""

import json
import uuid

from src.models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)


def make_source() -> MinimalSource:
    """Create a sample source span."""
    return MinimalSource(
        file_path="data/raw/vllm-0.10.1/docs/features/lora.md",
        first_character_index=10,
        last_character_index=20,
    )


def test_inheritance_links() -> None:
    """Required inheritance links are present."""
    assert issubclass(AnsweredQuestion, UnansweredQuestion)
    assert issubclass(MinimalAnswer, MinimalSearchResults)
    assert issubclass(MinimalSource, object)


def test_minimal_source_serialization() -> None:
    """MinimalSource round-trips through JSON."""
    source = make_source()
    payload = json.loads(source.model_dump_json())
    assert payload == {
        "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
        "first_character_index": 10,
        "last_character_index": 20,
    }
    assert MinimalSource.model_validate(payload) == source


def test_unanswered_question_generates_uuid() -> None:
    """question_id defaults to a valid UUID string and is unique."""
    first = UnansweredQuestion(question="What does vLLM do?")
    second = UnansweredQuestion(question="What does vLLM do?")
    assert uuid.UUID(first.question_id)
    assert first.question_id != second.question_id


def test_field_name_differences() -> None:
    """AnsweredQuestion and MinimalSearchResults use different field names."""
    assert "sources" in AnsweredQuestion.model_fields
    assert "retrieved_sources" not in AnsweredQuestion.model_fields
    assert "retrieved_sources" in MinimalSearchResults.model_fields
    assert "sources" not in MinimalSearchResults.model_fields


def test_rag_dataset_mixed_round_trip() -> None:
    """RagDataset accepts both answered and unanswered questions."""
    dataset = RagDataset.model_validate(
        {
            "rag_questions": [
                {
                    "question_id": "q1",
                    "question": "Where is LoRA loaded?",
                    "sources": [make_source().model_dump()],
                    "answer": "Via /v1/load_lora_adapter.",
                },
                {
                    "question_id": "q2",
                    "question": "Unanswered question?",
                },
            ]
        }
    )
    assert isinstance(dataset.rag_questions[0], AnsweredQuestion)
    assert isinstance(dataset.rag_questions[1], UnansweredQuestion)
    dumped = json.loads(dataset.model_dump_json())
    restored = RagDataset.model_validate(dumped)
    assert restored == dataset


def test_search_result_envelopes() -> None:
    """Search and answer envelopes serialize with required schemas."""
    source = make_source()
    search = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="What is LoRA?",
                retrieved_sources=[source],
            )
        ],
        k=5,
    )
    restored_search = StudentSearchResults.model_validate_json(
        search.model_dump_json()
    )
    assert restored_search == search

    answer = StudentSearchResultsAndAnswer(
        search_results=[
            MinimalAnswer(
                question_id="q1",
                question="What is LoRA?",
                retrieved_sources=[source],
                answer="Low-Rank Adaptation.",
            )
        ],
        k=5,
    )
    restored_answer = StudentSearchResultsAndAnswer.model_validate_json(
        answer.model_dump_json()
    )
    assert restored_answer == answer
