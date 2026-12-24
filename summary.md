# RAG Against the Machine — Answer Summary

Model answers grounded in `en.subject.rag.pdf` for the questions in `questions.md`.
Progress: Q1–Q4 answered; Q5–Q13 pending.

Implementation source of truth: see `docs/02-architecture.md`; this file tracks study
answers and defense notes.

## 1. Why RAG, and the four stages

A language model is frozen in time: everything it "knows" was fixed when training
ended. Ask about a library released last month, a private codebase, or yesterday's
incident report and it either shrugs or invents a confident answer. Retraining every
time the world changes is slow and absurdly expensive, so RAG takes another route:
leave the model untouched and give it access to an external source, letting it pull
the right information at answer time — like opening the right page of a manual
rather than memorising the whole thing.

RAG has four stages, each feeding the next:

- **Indexing** — organise the data so it can be searched.
- **Retrieving** — match a question against the index and pull the most relevant
  snippets.
- **Augmenting** — filter those snippets and place them in the model's context
  window (respecting its token budget).
- **Generating** — read that context and produce the answer.

In this project the "manual" is the whole vLLM codebase (thousands of files, hundreds
of thousands of lines): a needle-in-a-haystack problem. Search too little and you
miss the answer; search too much and you drown the model in noise. That is why the
subject judges retrieval quality, grounding, and prompt strategy ahead of perfect
final phrasing.

Note: the system does **not** index knowledge *into the model*; the model stays
frozen, the external corpus is indexed and searched, and snippets are injected into
the prompt.

## 2. Two chunking strategies

A Python file and a Markdown page do not break apart the same way, so the program must
implement two distinct strategies.

**Python code chunking** — split on code structure: module → class → function/method.
Keep decorators + signature + docstring + body as one logical unit; never split
mid-function unless `--max_chunk_size` forces further splitting. Preserve identifiers
verbatim (they are what verbatim-symbol questions match on).

**Markdown / text chunking** — split on document structure: headings
(`#`/`##`/`###`), then paragraphs. Never split inside fenced code blocks or tables;
carry the nearest heading (and ideally the full heading path) into each chunk so a
prose fragment stays self-contained and searchable.

**Both** must respect `--max_chunk_size` (default 2000 characters): if a single
semantic unit exceeds it, split it further — **never emit an over-long chunk**, since
the moulinette rejects any retrieved source longer than 2000 characters
(`max_context_length`) and one over-long source invalidates the whole output.
Smaller chunks are allowed; their effect on recall@k should be reported.

Overlap between chunks can help when an answer straddles a boundary, but costs: each
overlapped region is indexed twice, near-duplicate chunks can occupy several top-k
slots, and overlap counts toward `--max_chunk_size`. Prefer structure-aware boundaries
first; use small overlap (10–20%) only where structure gives no clean cut. The
grader's IoU bar is only 0.05, so covering the right region is enough.

**Chunk boundaries** = the cut points the splitter chooses, concretely the reported
character offsets `first_character_index` / `last_character_index`. They should fall
between semantic units, never mid-function or mid-sentence unless max-size forces it.

## 3. What indexing time choices imply

Without an index, answering a question means scanning every chunk (200 questions
would blow the 90-second retrieval budget). Indexing is the one-time preprocessing
that turns queries into fast lookups:

1. Split each file into chunks (respecting `--max_chunk_size`).
2. Extract searchable terms per chunk (tokenise: words, identifiers, split
   identifiers, headings, path tokens) and count them.
3. Store (a) an inverted index `term → chunks` for fast search, and (b) a chunk
   record `file_path`, `first_character_index`, `last_character_index` to report.

At query time, lexical search can only match **terms present in the index**. The
subject warns that "questions and source code rarely use the same words": a question
may paraphrase an idea ("how do I limit context size?") or quote an identifier
verbatim (`max_model_len`). So `index more than you return`:

- **Searchable text**: raw chunk text + docstrings/comments + full enclosing heading
  path (Markdown) / class & module names (Python) + path tokens (e.g. `lora.md`) +
  code-aware tokens (keep `max_model_len` verbatim *and* emit `max`, `model`, `len`).
- **Reported source**: valid `file_path` + char range in the raw file, ≤2000 chars.
  Enriched context is indexed but need not be inside the reported span.

Storing only raw text loses paraphrased questions whose words never appear in the
chunk, and a naive prose tokenizer that normalises identifiers away loses verbatim
identifier queries. Enriching raises recall on paraphrases but adds noise terms and
index size — a deliberate trade-off. Q3 check: a Markdown section whose body never
says "LoRA" but whose heading is `# LoRA Adapters` must have the heading indexed so
LoRA queries can surface it; index the full heading path.

## 4. TF-IDF vs BM25

**Question:** Contrast TF-IDF and BM25 — what does BM25 add, and which would you lean
toward for code vs docs?

### TF-IDF

`weight(t,d) = tf(t,d) × idf(t)`, where `tf` = occurrences in chunk `d` and
`idf(t) = log((N+1)/(df(t)+1)) + 1` (N chunks, df chunks containing t). Rare terms
carry signal; ubiquitous terms carry little. Optional sublinear TF:
`1 + log(count)`. Build the `N × |V|` sparse matrix (vocabulary = unique terms across
all chunks), L2-normalise each row.

**Searching it:** vectorise the query with the *same* tokenizer: `q[t] =
tf(t,q) × idf(t)`, ignore unknown terms, L2-normalise, then score chunks by cosine
similarity (= dot product with normalised vectors):

`score(q,d) = q · M[d] = Σ_{t ∈ q∩d} q[t] · M[d][t]`

Efficiency: never multiply the dense matrix — use the inverted index `term → postings
[(chunk_id, tf)]`, accumulate scores only for chunks containing query terms, take
top-k. Cosine compares directions (relative term weights), ignoring chunk length.

### BM25

No precomputed matrix; computed per `(query, chunk)` from inverted-index postings
plus chunk length:

`score(q,d) = Σ_t idf(t) · [tf(t,d)(k1+1)] / [tf(t,d) + k1(1 − b + b·|d|/avgdl)]`

with `idf(t) = log((N − df + 0.5)/(df + 0.5) + 1)` (positive), `k1 ≈ 1.5`
(TF saturation), `b ≈ 0.75` (length normalisation), `avgdl` = mean chunk length.

What BM25 adds over TF-IDF:
- **TF saturation:** repeated occurrences have diminishing returns, so a chunk
  spamming a term can't linearly beat a focused relevant chunk.
- **Length normalisation:** matches in shorter/focused chunks outrank the same match
  buried in a long chunk; tunable via `b`.
- Usually stronger and robust; few knobs. TF-IDF with sublinear TF + cosine is a
  decent approximation.

**Code-specific:** what matters as much as the scorer is tokenization (raw + split
identifiers, same at index and query time), field weighting (BM25F: identifier/signature
> docstring > body > path), exact-match boost for quoted identifiers, careful
stopwords (code is full of `self`/`def`/`return`; avoid prose stopword lists), and
deterministic tie-breaking (`score`, then path, then offset — sort order matters for
reproducibility).

**Which for code vs docs:** BM25 for both. It subsumes TF-IDF's benefits, is the
standard strong default, and on code the uneven chunk sizes make its length
normalisation (`b`) and field weighting (BM25F) especially useful: an identifier in a
signature should outrank the same word in prose. TF-IDF is simpler/faster and an
acceptable mandatory choice (use sublinear TF + cosine + L2 norm), but the tokenizer
and what you index (Q3) move recall far more than `k1`/`b`.

**Other methods:** BM25+/BM25F, sublinear TF-IDF cosine, char n-grams, SPLADE
(learned sparse); dense bi-encoder embeddings (bonus 1: `all-MiniLM-L6-v2`,
semantic/paraphrase matches), hybrid fusion with RRF (bonus 2: `Σ 1/(60+rank)`),
cross-encoder reranking. Mandatory retrieval is one of TF-IDF/BM25; Qwen3-0.6B is
the generation model, not a retrieval model.

### Implementation direction (agreed plan)

- Build **TF-IDF first**, then **BM25**, keeping the transition clean.
- Share the index/tokenization layer: a tokenizer that emits both raw identifiers
  and split parts, a shared inverted index (`term → postings` with chunk_id + tf)
  plus chunk metadata (file_path, char offsets, doc length, heading/context fields),
  and a pluggable **scorer** interface. Swap TF-IDF dot-product/cosine scoring for
  BM25's formula without rewriting indexing or retrieval plumbing.
- Do the tokenization split (raw identifiers + split parts) at index *and* query time
  identically.
- Evaluate both with `evaluate` (compare recall@k on docs and code) and keep the
  better one; report the trade-off in the README.

### Code vs docs: decisions (updated)

- **Mandatory baseline: BM25 for both corpora**, with format-specific field weights
  (BM25F): docs weight heading path > body > path; code weight
  identifier/signature > docstring > body > path.
- **Code-specific lexical layers** (cheap, CPU-friendly, highest value):
  identifier-aware tokenization (emit raw + snake_case/camelCase-split tokens),
  code-aware stopwords (do not use prose stopword lists), AST/symbol index or
  exact-symbol boost for quoted identifiers.
- **Bonus semantic strategy:** add MiniLM (`all-MiniLM-L6-v2`) across both corpora
  and fuse with BM25 via RRF first (simple, fast, CPU-safe). Code-specific embedding
  models (`Salesforce/codet5p-110m-embedding`, `jinaai/jina-embeddings-v2-base-code`)
  are a later optional experiment only after mandatory passes, because of CPU/time
  budgets (index ≤5 min, 200 queries ≤90 s). Never run two heavy neural models on
  campus CPU.
- **Priority order:** BM25F + code-aware tokenization → field/exact-symbol boosts →
  MiniLM hybrid bonus → code-specific embedding experiment (keep only if recall@5
  improves and timings still pass). Qwen3-0.6B remains the generator, not a
  retrieval model.

### Terminology note

- **Embedding** = learned dense vector (e.g. MiniLM's 384 floats). TF-IDF and BM25
  are *not* embedding models: TF-IDF is a counted **sparse lexical vector**; BM25 is
  a **scoring function** over term frequencies/document lengths. Do not conflate
  Qwen's internal token embeddings (for next-token prediction) with retrieval
  representations.
- Sparse lexical (mandatory, no neural net, exact terms) vs dense semantic (bonus,
  neural encoder, paraphrase) vs learned sparse (SPLADE).

## 5. What a returned source is

A returned source is a **`MinimalSource`**: the exact location of a chunk in the
original corpus — its `file_path`, `first_character_index`, and `last_character_index`
(character offsets, not line/token numbers). Think of it as the chunk's coordinates.
It is not the chunk text itself.

Two constraints can invalidate the whole output:

1. **`file_path` must match the corpus path verbatim** — relative to project root,
   exactly as ingested (e.g. `data/raw/vllm-0.10.1/docs/features/lora.md`); the
   grader compares string-for-string and a different prefix never matches.
2. **Span width must be ≤ 2000 characters** (`last_character_index -
   first_character_index <= 2000`, the moulinette's `max_context_length`). A single
   over-long source invalidates the **entire** output, not just that result. Enforce
   `--max_chunk_size <= 2000` at indexing time.

Implicit: offsets must be valid for that exact raw file, even if the searchable text
was enriched beyond the span. Overlap affects IoU matching (≥0.05), not output
validity.

## 6. Pydantic model inheritance

All 8 provided models inherit from pydantic `BaseModel`; only two inheritance links
exist among them:

- `MinimalSource(BaseModel)`: `file_path`, `first_character_index`,
  `last_character_index`.
- `UnansweredQuestion(BaseModel)`: `question_id` (default UUID4), `question`.
- `AnsweredQuestion(UnansweredQuestion)`: adds `sources: List[MinimalSource]` and
  `answer: str`.
- `MinimalSearchResults(BaseModel)`: `question_id`, `question`,
  `retrieved_sources: List[MinimalSource]`.
- `MinimalAnswer(MinimalSearchResults)`: adds `answer: str`.
- `RagDataset(BaseModel)`: `rag_questions: List[AnsweredQuestion | UnansweredQuestion]`.
- `StudentSearchResults(BaseModel)`: `search_results: List[MinimalSearchResults]`,
  `k: int`.
- `StudentSearchResultsAndAnswer(BaseModel)`:
  `search_results: List[MinimalAnswer]`, `k: int`.

Key nuance: `UnansweredQuestion` and `MinimalSearchResults` are **parallel** structures
(dataset input vs student search output), not parent/child; same for `AnsweredQuestion`
vs `MinimalAnswer`. Field names differ: `sources` (AnsweredQuestion) vs
`retrieved_sources` (MinimalSearchResults). Models may be extended with extra fields
if needed.

Command output models:

| Command | Output model |
|---|---|
| `index --max_chunk_size` | none (persists index under `data/processed/`) |
| `search <query> --k` | `MinimalSearchResults` inner; JSON envelope `StudentSearchResults` |
| `search_dataset` | `StudentSearchResults` |
| `answer <query> --k` | `MinimalAnswer` inner; JSON envelope `StudentSearchResultsAndAnswer` |
| `answer_dataset` | `StudentSearchResultsAndAnswer` (reads pre-computed search results) |
| `evaluate` | none (prints recall@k for own testing) |

`RagDataset` / `UnansweredQuestion` / `AnsweredQuestion` are **input** dataset
structures, not command outputs.

## 7. Verbatim `file_path` and chunk size

`file_path` is compared verbatim against the grader's reference path, so it must be
relative to project root and exactly match the ingested corpus (e.g.
`data/raw/vllm-0.10.1/...`); a different prefix never matches and sources in another
file never count.

`--max_chunk_size` is the indexing-time ceiling (CLI arg, default 2000 characters);
`max_context_length` is the grader's validation limit (2000 characters). Every
emitted span must satisfy `last_character_index - first_character_index <= 2000`;
one over-long source invalidates the whole output. Smaller chunks are allowed —
report their effect on recall@k. These limits are characters, not model tokens, and
are distinct from Qwen's prompt token budget. If a semantic unit exceeds the limit,
split it further.

## 8. CLI commands and configurable paths

CLI built with Python Fire; every command is invoked as:

`uv run python -m src <command> [options]`

Required commands:

- `index --max_chunk_size <int>` — ingest `data/raw/` and build the index under
  `data/processed/`.
- `search <query> --k <int>` — return top-k sources for a single query.
- `search_dataset --dataset_path <path> --k <int> --save_directory <dir>` — search a
  whole dataset, write `StudentSearchResults` JSON.
- `answer <query> --k <int>` — answer a single query using retrieved context.
- `answer_dataset --student_search_results_path <path> --save_directory <dir>` —
  generate answers for a dataset, producing `StudentSearchResultsAndAnswer` JSON.
- `evaluate --student_search_results_path <path> --dataset_path <path>` — report own
  recall@k against ground truth, for own testing.

All input/output paths (`--dataset_path`, `--save_directory`,
`--student_search_results_path`) must be configurable CLI args and never hard-coded,
because the evaluator points them at the datasets and dedicated output directories;
otherwise reference scripts cannot run and checks fail by design.

Expected layout: `src/` (runnable as `-m src`), `pyproject.toml` + `uv.lock` at root
so `uv sync` works, `README.md`, `data/raw/`, `data/processed/`,
`data/datasets/UnansweredQuestions/` and `AnsweredQuestions/`,
`data/output/search_results/<DatasetScope>/`,
`data/output/search_results_and_answer/<DatasetScope>/`. Always scope
`--save_directory` by dataset so same-named files don't overwrite each other.
`evaluate` is for own iteration only; official recall@k comes from the moulinette
executable and your solution must never import or call it. Include tqdm progress
bars for long operations.

## 9. Degenerate-input handling

The CLI is tested with edge cases and must **never crash with an unhandled traceback**
(an unhandled exception during review makes the program non-functional). Handle
errors gracefully with clear user-facing messages and appropriate exit codes:

- **Empty query** — detect cleanly; safe empty results/message rather than crashing.
- **Nonsensical / all-unknown query** — no crash; empty or zero-match results.
- **`k=0`** — return empty result list with `k: 0`; for `answer` handle absence of
  context cleanly.
- **Missing files / paths** — catch `FileNotFoundError`/`OSError`, clear message to
  stderr, non-zero exit; context managers for files/connections.
- **Malformed JSON / invalid dataset** — catch `json.JSONDecodeError` and pydantic
  `ValidationError`, explain the problem, exit cleanly.
- **General** — validate inputs at boundaries, `try/except` around risky operations,
  never leave partial/corrupt output files.

## 10. recall@k definition

Evaluates retrieval quality by comparing `search_dataset` output against the
ground-truth `AnsweredQuestions` dataset. For each question, recall@k is the **share
of its correct (ground-truth) sources found among your top-k retrieved sources**:

`recall@k(question) = (# ground-truth sources matched in top-k) / (# ground-truth sources)`

Dataset score = average across questions (computed separately for docs and code
questions; thresholds 80% docs / 50% code at k=5).

A retrieved source matches a ground-truth source only when:
1. **`file_path` matches verbatim** (same file; a different file never counts, even
   with identical offsets), and
2. **IoU of the character ranges ≥ 0.05**. For intervals A=`[a1,a2)`, B=`[b1,b2)`:
   `IoU = intersection_length / union_length`. Low bar: any small overlap suffices.

Example: ground truth for a question has 2 sources — A=`docs.md [1000,1200)` (200
chars), B=`config.py [500,560)` (60 chars). Student top-5 includes
`docs.md [1050,1250)`: intersection 150, union 250, IoU=0.6 ≥ 0.05 → A found;
otherwise results in wrong files or non-overlapping ranges don't count. If 1 of 2
correct sources is found → recall@5 = 0.5 for that question. Averaging over e.g.
0.5 and 1.0 gives dataset recall@5 = 0.75.

Why **recall** not precision: it measures coverage of all correct sources, not
purity of the retrieved list. Extra irrelevant results within top-k don't reduce the
score (they just take up slots and can crowd out correct sources). Precision@k would
divide by k instead. The moulinette computes official recall@k for several k values
and enforces `max_context_length=2000`.

## 11. Hard thresholds

- **Recall@5 ≥ 80%** on docs questions.
- **Recall@5 ≥ 50%** on code questions.
- **Indexing ≤ 5 minutes** for the whole corpus.
- **Retrieval ≤ 90 seconds for 200 questions** (~450 ms/question).

Which is most at risk: quality (recall@5) is the real challenge — chunking,
tokenization, field boosts, and enrichment decide pass/fail. Retrieval time is easy to
meet with a lexical inverted index (ms/query) provided the index is loaded once per
`search_dataset`, never rebuilt/scanned per query, and Qwen is never loaded during
retrieval. Indexing time can bite with naive dense matrices or repeated parsing;
guarantee with one pass, sparse postings/CSR, persistence under `data/processed/`.
Guarantee all four by timing full runs (`time uv run python -m src index ...`,
`time ... search_dataset ... --k 10`) before defense and iterating on recall with
`evaluate`.

## 12. Grounding with a 0.6B model

Retrieval quality is paramount for a small local model: wrong/noisy chunks produce
wrong answers; a 0.6B model cannot reason around bad context. Few highly relevant
chunks beat many loose ones (limited reasoning, conflicting/noisy context hurts).

Context/token budget: system prompt + question + retrieved context + reserved output
space must fit the model's context window. Count tokens with Qwen's tokenizer (2000
chars ≠ 2000 tokens); if over budget, select fewer/trim chunks rather than blindly
truncating instructions/context. Watch the lost-in-the-middle effect on long
contexts; keep few chunks and put the strongest first.

Prompt strategy: simple, explicit instructions — answer only from the provided
context, say when context is insufficient; delimit chunks with source/file markers;
cite relevant sources; low temperature; avoid complex multi-step instructions.
`retrieved_sources` already records sources, but asking the answer to mention the
relevant file improves grounding. Empty/no-context case: deterministic fallback such
as "No relevant information found in the provided sources." (safer than empty
`answer` or hallucination). Grading prioritizes retrieval quality, grounding and
prompt strategy over perfect phrasing; answer should be coherent, grounded with no
major hallucination, and on point.

## 13. Bonus implementation sketches

The five bonuses (each 1 point, graded only after mandatory fully passes, must be
implemented and working — not just described): semantic embeddings, hybrid
retrieval, incremental indexing, caching, local HTTP API.

### Bonus priority (agreed)

1. **Semantic embeddings + hybrid retrieval** — biggest impact on system quality
   (dense catches paraphrases; hybrid keeps lexical exactness and usually lifts
   recall@5). Also the richest retrieval lessons.
2. **Caching + local HTTP API** — performance/usability and production lessons
   (cache invalidation, service contracts); relatively low risk.
3. **Incremental indexing** — realistic and instructive about index consistency, but
   riskiest (stale entries) and least needed for one-shot grading.
Keep mandatory lexical pipeline intact; measure recall@5 docs/code after each bonus;
bonus files must pass flake8. Design an index version/hash early so caching and
incremental updates can invalidate correctly; incremental updates must refresh vector
index too.

### Q13 answer — two bonuses: semantic embeddings + hybrid retrieval

**Semantic embeddings**
- Add a vector index alongside the lexical index using a lightweight CPU model
  (`all-MiniLM-L6-v2`).
- Indexing: embed each chunk's searchable text → normalized vectors; store
  `chunk_id → vector` plus mapping to `MinimalSource` spans; persist under
  `data/processed/`.
- Query: embed question with the same model, rank chunks by cosine similarity, map
  back to source coordinates.
- Main difficulties: CPU cold start/load time and embedding latency within budgets;
  transformer token limit may truncate long chunks; embedding model can be weak on
  code identifiers; must not break output validity (`file_path`, ≤2000-char spans);
  evaluate separately on docs/code.

**Hybrid retrieval**
- Run both lexical (BM25/TF-IDF) and semantic retrieval, fuse their rankings into one
  top-k list.
- Implementation: take top-N candidates from each, fuse with Reciprocal Rank Fusion
  `score = Σ 1/(k + rank)` (e.g. `k=60`) or weighted normalized scores, deduplicate
  chunks, sort, return top-k `MinimalSource`s.
- Main difficulty: score scales differ (BM25 unbounded vs cosine 0–1), so fusion
  weights/k need tuning; must improve docs and code recall without hurting exact
  identifier queries; keep both indexes in sync and within time budgets.

---

# Round 2 — Defense & Implementation Follow-ups

Placeholder answers to be filled in after implementing the RAG system. Questions are
in `questions.md` (Q14–Q38).

## Architecture & indexing

### 14. End-to-end pipeline

_TODO_

### 15. Shared tokenizer/index layer + persistence

_TODO_

### 16. Tokenizer design (code + docs)

_TODO_

### 17. Chunking oversized units

_TODO_

### 18. Overlap policy and deduplication

_TODO_

### 19. Pydantic validation and extending models

_TODO_

## CLI, errors & performance

### 20. Degenerate inputs: exact behavior

_TODO_

### 21. `answer_dataset` vs `search_dataset` flow

_TODO_

### 22. Guaranteeing retrieval ≤90 s / 200 questions

_TODO_

### 23. Guaranteeing indexing ≤5 min

_TODO_

### 24. Moulinette validation checklist

_TODO_

### 25. `evaluate` implementation and IoU edge cases

_TODO_

## Answer generation & grounding

### 26. Prompt construction for Qwen3-0.6B

_TODO_

### 27. Testing groundedness and no hallucination

_TODO_

### 28. Single-query vs dataset output wrapping

_TODO_

## Diagnostics & iteration

### 29. Diagnosing docs 72% / code 55% recall@5

_TODO_

### 30. Measuring enrichment and field boosting

_TODO_

## Bonus implementation

### 31. Semantic embeddings details

_TODO_

### 32. Hybrid retrieval fusion details

_TODO_

### 33. Caching and invalidation

_TODO_

### 34. Local HTTP API

_TODO_

### 35. Incremental indexing

_TODO_

## Verification & recode readiness

### 36. Test plan / edge cases

_TODO_

### 37. Packaging and tooling checklist

_TODO_

### 38. Recode practice scenarios

_TODO_
