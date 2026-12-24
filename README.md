_oherc_

# RAG Against the Machine

## Description

Desktop/CLI Retrieval-Augmented Generation (RAG) system answering questions about
the vLLM codebase (`data/raw/vllm-0.10.1/`) using mandatory lexical retrieval and a
local `Qwen/Qwen3-0.6B` generator.

## Instructions

```bash
uv sync
uv run python -m src <command> [options]
```

Commands and arguments will be documented here as they are implemented.

## Resources

- Subject: `en.subject.rag.pdf`
- Study notes: `questions.md`, `summary.md`
- Architecture: `docs/02-architecture.md`
- Plans: `docs/plans/`

### AI Usage

Document how AI tools/agents were used during development here.

## Architecture

Describe the indexing, retrieval, augmentation, and generation pipeline, module
boundaries, and data models here.

## Chunking

Describe the Python AST/structure chunker, Markdown/text chunker, fallback
splitting, offset invariants, and overlap policy here.

## Retrieval

Describe the TF-IDF/BM25F scoring, tokenizer, field weighting, enrichment, and
deterministic ordering here.

## Performance Analysis

Report indexing time, 200-question retrieval time, and recall@k on docs/code
public datasets here.

## Design Decisions

Record key design decisions and trade-offs here.

## Challenges

Record challenges encountered and how they were resolved here.

## Examples

Add example CLI invocations and outputs here.
