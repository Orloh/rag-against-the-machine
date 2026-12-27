"""BM25F lexical retrieval over the persisted index."""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping

from src.index import Index
from src.models import MinimalSource
from src.tokenizer import TOKEN_FIELDS, tokenize_query

DEFAULT_K1 = 1.5
DEFAULT_B = 0.75

CODE_FIELD_WEIGHTS: dict[str, float] = {
    "identifier": 4.0,
    "signature": 3.0,
    "docstring": 2.0,
    "body": 1.0,
    "path": 1.5,
}

MARKDOWN_FIELD_WEIGHTS: dict[str, float] = {
    "heading_path": 3.0,
    "body": 1.0,
    "path": 1.5,
}

TEXT_FIELD_WEIGHTS: dict[str, float] = {
    "identifier": 4.0,
    "signature": 3.0,
    "docstring": 2.0,
    "heading_path": 3.0,
    "body": 1.0,
    "path": 1.5,
}

DEFAULT_FIELD_WEIGHTS: dict[str, Mapping[str, float]] = {
    "python": CODE_FIELD_WEIGHTS,
    "markdown": MARKDOWN_FIELD_WEIGHTS,
    "text": TEXT_FIELD_WEIGHTS,
}


class Retriever:
    """BM25F retriever that loads an Index once and answers queries."""

    def __init__(
        self,
        index: Index,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        field_weights: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        self.index = index
        self.k1 = k1
        self.b = b
        self.field_weights = field_weights or DEFAULT_FIELD_WEIGHTS
        self._chunks = list(index.chunks)
        self._dense_by_chunk_id: dict[int, int] = {
            chunk.chunk_id: dense
            for dense, chunk in enumerate(self._chunks)
        }
        self.field_lengths: dict[int, dict[str, int]] = {
            chunk.chunk_id: dict.fromkeys(TOKEN_FIELDS, 0)
            for chunk in index.chunks
        }
        for postings_list in index.postings.values():
            for posting in postings_list:
                lengths = self.field_lengths.get(posting["chunk_id"])
                if lengths is None:
                    continue
                for field, count in posting["fields"].items():
                    if field in lengths:
                        lengths[field] += count
        self.average_field_lengths = self._average_field_lengths()
        self._field_factors = self._build_field_factors()
        self._prepared_postings = self._prepare_postings()

    def _average_field_lengths(self) -> dict[str, float]:
        """Compute average field length over chunks where the field occurs."""
        sums: dict[str, int] = dict.fromkeys(TOKEN_FIELDS, 0)
        counts: dict[str, int] = dict.fromkeys(TOKEN_FIELDS, 0)
        for lengths in self.field_lengths.values():
            for field, length in lengths.items():
                if length > 0:
                    sums[field] += length
                    counts[field] += 1
        return {
            field: (sums[field] / counts[field]) if counts[field] else 0.0
            for field in TOKEN_FIELDS
        }

    def _build_field_factors(self) -> list[dict[str, float]]:
        """Precompute BM25F field weight/length factors per dense chunk."""
        factors_by_chunk: list[dict[str, float]] = []
        for chunk in self._chunks:
            weights = self.field_weights.get(chunk.kind, {})
            lengths = self.field_lengths.get(chunk.chunk_id, {})
            factors: dict[str, float] = {}
            for field in TOKEN_FIELDS:
                weight = weights.get(field, 0.0)
                if weight <= 0.0:
                    continue
                avgdl = self.average_field_lengths.get(field, 0.0)
                if avgdl <= 0.0:
                    continue
                doc_len = lengths.get(field, 0)
                norm = 1.0 - self.b + self.b * (doc_len / avgdl)
                if norm <= 0.0:
                    norm = 1.0
                factors[field] = weight / norm
            factors_by_chunk.append(factors)
        return factors_by_chunk

    def _prepare_postings(self) -> dict[str, list[tuple[int, float]]]:
        """Precompute saturated BM25F tf values per term/posting."""
        prepared: dict[str, list[tuple[int, float]]] = {}
        k1 = self.k1
        for term, postings_list in self.index.postings.items():
            entries: list[tuple[int, float]] = []
            for posting in postings_list:
                chunk_id = posting["chunk_id"]
                dense = self._dense_by_chunk_id.get(chunk_id)
                if dense is None:
                    continue
                factors = self._field_factors[dense]
                weighted_tf = 0.0
                for field, count in posting["fields"].items():
                    factor = factors.get(field)
                    if factor and count > 0:
                        weighted_tf += count * factor
                if weighted_tf <= 0.0:
                    continue
                saturated = (
                    weighted_tf * (k1 + 1.0) / (weighted_tf + k1)
                )
                entries.append((dense, saturated))
            if entries:
                prepared[term] = entries
        return prepared

    @staticmethod
    def _idf(df: int, doc_count: int) -> float:
        """Positive BM25 inverse document frequency."""
        if df <= 0 or doc_count <= 0:
            return 0.0
        return math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))

    def _ranking_key(
        self,
        dense: int,
        score: float,
    ) -> tuple[float, str, int, int]:
        """Deterministic ordering: score desc, then path, offset, chunk id."""
        chunk = self._chunks[dense]
        return (
            -score,
            chunk.file_path,
            chunk.first_character_index,
            chunk.chunk_id,
        )

    def search(self, query: str, k: int = 5) -> list[MinimalSource]:
        """Return top-k sources for a query."""
        if k <= 0 or not query.strip():
            return []
        query_counts: dict[str, int] = {}
        for token in tokenize_query(query):
            query_counts[token] = query_counts.get(token, 0) + 1
        if not query_counts:
            return []

        doc_count = len(self._chunks)
        scores = [0.0] * doc_count
        touched: list[int] = []
        for term, query_tf in query_counts.items():
            entries = self._prepared_postings.get(term)
            if not entries:
                continue
            idf = self._idf(len(entries), doc_count)
            scale = query_tf * idf
            if scale <= 0.0:
                continue
            for dense, saturated in entries:
                if scores[dense] == 0.0:
                    touched.append(dense)
                scores[dense] += scale * saturated
        ranked = heapq.nsmallest(
            k,
            touched,
            key=lambda dense: self._ranking_key(dense, scores[dense]),
        )
        sources: list[MinimalSource] = []
        for dense in ranked:
            chunk = self._chunks[dense]
            sources.append(
                MinimalSource(
                    file_path=chunk.file_path,
                    first_character_index=chunk.first_character_index,
                    last_character_index=chunk.last_character_index,
                )
            )
        return sources


def search(
    index: Index,
    query: str,
    k: int = 5,
) -> list[MinimalSource]:
    """Convenience wrapper that runs a single query against an index."""
    return Retriever(index).search(query, k)
