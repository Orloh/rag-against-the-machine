# Plans

Working design documents written by the **Plan** agent before implementation.

## Conventions

- One Markdown file per plan, named `NNN-short-slug.md` (for example
  `001-lexical-index-and-retrieval.md`), incrementing `NNN` in creation order.
- Plans are tracked notes for the team; they do not override `AGENTS.md`, the
  subject PDF, or the required schemas/invariants.
- Do not put subject files, datasets, model weights, generated outputs, secrets, or
  logs in this directory.

## Suggested structure

1. **Context and goal** — problem being solved and which mandatory/bonus requirement
   it addresses.
2. **Constraints and invariants** — size limits, offsets, schema, time budgets,
   retrieval thresholds, tooling rules.
3. **Design** — modules/classes, data flow, index format, chunking/tokenization/
   scoring choices, and CLI/API surface.
4. **Edge cases and failure modes** — empty input, malformed data, missing
   index/files, oversized chunks, partial outputs.
5. **Task breakdown** — ordered, independently verifiable implementation steps.
6. **Validation** — tests, `flake8`, `mypy`, and local `evaluate`/moulinette checks.
7. **Open questions** — anything Build must confirm or the user must decide.
