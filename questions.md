# RAG Against the Machine — Understanding Questions

Study/quiz questions derived from `en.subject.rag.pdf`. Answer in your own words;
the model answers are tracked in `summary.md`.

## Foundations

1. What problem does RAG solve, and why is fine-tuning/retraining not the answer?
   Name the four stages and what each does.
2. Why two distinct chunking strategies (Python vs Markdown/text)? What boundaries
   would you respect in each?

## Indexing & retrieval

3. The subject warns that "questions and source code rarely use the same words."
   What does that mean for what you store at indexing time?
4. Contrast TF-IDF and BM25 — what does BM25 add, and which would you lean toward
   for code vs docs?
5. What exactly is a returned "source"? Which two constraints on it can invalidate
   your entire output?

## Data models & CLI

6. Explain the inheritance chain among the pydantic models and which model each
   command must emit.
7. Why must `file_path` match verbatim, and how does `--max_chunk_size` relate to
   the grader's `max_context_length`?
8. List the required CLI commands and the `-m src` invocation form. Why must all
   paths be CLI args rather than hard-coded?
9. How must the system behave on empty query, `k=0`, missing files, and malformed
   JSON?

## Evaluation & performance

10. Define recall@k precisely, including the IoU 0.05 rule and the "different file
    never counts" rule. Why is this recall rather than precision?
11. State the four hard thresholds (recall@5 docs/code, indexing time, retrieval
    throughput). Which is most at risk, and how would you guarantee it?

## Deeper / bonus

12. With a 0.6B model, how do retrieval quality, context/token budget, and prompt
    strategy affect "grounded, no hallucination" answers?
13. Pick two bonuses (e.g. hybrid retrieval, incremental indexing) and explain how
    you'd implement each, including the main difficulty.

---

# Round 2 — Defense & Implementation Follow-ups

Work through these after the RAG system is implemented. They test design,
failure modes, diagnostics, and recode readiness.

## Architecture & indexing

14. Walk through the full end-to-end pipeline: exact commands, arguments, input
    paths, output directories, and which model/JSON flows between each step. What
    happens if `--save_directory` is not scoped by dataset?
15. How do you structure the code so TF-IDF and BM25 share the tokenizer and index
    layer but have pluggable scorers? Describe the inverted-index data structure,
    persistence format under `data/processed/`, and how it is loaded at query time.
16. Design the tokenizer for code and docs: identifier splitting (snake_case /
    camelCase), raw+split tokens, heading paths, docstrings, file-path tokens,
    stopwords, punctuation. Why must index and query tokenization be identical?
17. How do you chunk a Python function larger than `--max_chunk_size`? Handle
    decorators, docstrings, nested functions/classes, and Markdown fenced code
    blocks/tables larger than the limit. What invariants must every emitted chunk
    satisfy?
18. Explain your chunk overlap policy: trade-offs vs recall, IoU, `--max_chunk_size`,
    and duplicate chunks occupying top-k slots. How would you deduplicate results?
19. What exactly does pydantic validate at each stage? How do you extend the
    provided models (extra fields, new models) without breaking the grader's minimal
    schema? What are the field differences between `AnsweredQuestion` and
    `MinimalSearchResults`?

## CLI, errors & performance

20. For empty query, unknown/OOV query, `k=0`, missing dataset file, missing index,
    malformed JSON, and invalid dataset schema: describe exact behavior, user-facing
    message, exit code, and output file (if any). How does Python Fire + try/except +
    pydantic handle these without an unhandled traceback?
21. Trace `answer_dataset` vs `search_dataset`: what each reads (which model), what
    it writes, and whether retrieval is re-run during answer generation. What should
    `answer_dataset` do if `retrieved_sources` is empty or exceeds token budget?
22. How do you guarantee retrieval of 200 questions in ≤90 s? List likely
    bottlenecks (index loading, dense matrix, per-query tokenization, loading Qwen)
    and how to profile/fix them. Why must Qwen not be loaded during search?
23. How do you guarantee indexing the corpus in ≤5 min? What makes it slow (AST
    parsing, repeated file reads, dense matrices, embedding model)? How do tqdm,
    sparse structures, and persistence fit in?
24. Build a local validation checklist against the moulinette: pydantic schema,
    verbatim `file_path`, valid offsets, span width ≤2000, `k` correctness,
    question_id/question echo. List likely causes of `Student data is valid: False`.
25. Write the `evaluate` command: recall@k formula, IoU edge cases (touching/partial/
    zero-width ranges), averaging per question, multiple ground-truth sources,
    unknown question ids, duplicate retrieved matches. How does recall differ from
    precision and mAP? What if your top-k contains duplicate chunks?

## Answer generation & grounding

26. Describe prompt construction for `Qwen/Qwen3-0.6B`: system instructions, question,
    delimited context with source markers, token counting with Qwen's tokenizer,
    truncation/selection strategy, reserved output budget, temperature. How do you
    handle a 0.6B model's limited reasoning and lost-in-the-middle?
27. How would you test that an answer is grounded and not hallucinated? What checks
    can be automated (citation presence, overlap with context, refusal when context
    irrelevant), and what meets the subject's criteria (coherent, grounded no major
    hallucination, on point)? What fallback do you return when no context is found?
28. What CLI command handles single-query `search`/`answer` vs dataset; how do you
    wrap a single result in `StudentSearchResults`/`StudentSearchResultsAndAnswer`?

## Diagnostics & iteration

29. Suppose `evaluate` reports docs recall@5 = 72% and code recall@5 = 55%. How do you
    diagnose failures (missing vocabulary, bad chunk boundaries, wrong ranking,
    missing enrichment, field weights, tokenization) and iteratively improve without
    overfitting the public dataset? Report the effect of smaller `--max_chunk_size`.
30. What does each of your index enrichment and field boosting decisions look like in
    code, and how do you measure whether each one actually helps recall@5?

## Bonus implementation

31. Semantic embeddings: where fused, where stored, how vectors map back to
    `MinimalSource`, model token truncation, CPU cost, and failure cases on exact
    code identifiers.
32. Hybrid retrieval: compare RRF vs weighted normalized score fusion, candidate
    depth, deduplication, how you prove it beats both lexical and semantic alone on
    docs and code.
33. Caching: cache key design, persistence, invalidation when index/config/model
    changes, avoiding stale query results.
34. Local HTTP API: endpoints, request/response pydantic models, error responses,
    concurrency/startup, how to test it, and why it must not weaken CLI behavior.
35. Incremental indexing: changed-file detection (mtime/hash), removing stale chunks
    from inverted + vector indexes, invalidating caches, handling renamed/deleted
    files, atomic persistence, and how you prove only that file was re-indexed.

## Verification & recode readiness

36. List pytest/unittest edge cases you would write: chunk size boundary, offsets
    within file, overlap IoU, recall calculation, empty query/k=0, malformed JSON,
    missing paths, output model validation, and deterministic ordering.
37. Verify the project packaging/tooling requirements: `uv sync` from root with
    `pyproject.toml` + `uv.lock`, `src` runnable as `-m src`, Makefile rules
    (install, run, debug, clean, lint), flake8 + mypy flags, type hints, PEP 257
    docstrings, contexts managers, .gitignore, README required sections (including
    AI-usage description and no large files committed).
38. Recode scenarios to practice:
    - Add a new CLI option/model field and wire it through pydantic validation.
    - Change `--max_chunk_size` and explain/report recall@k impact.
    - Add a unit test proving every retrieved source is ≤2000 chars and exists.
    - Modify the Markdown chunking rule or add a Python chunking rule; show how
      index rebuild + `evaluate` confirm it.
    - Simulate a malformed dataset / missing index and make CLI fail gracefully.
