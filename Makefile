.PHONY: install run debug clean lint lint-ruff lint-flake8 lint-strict

install:
	uv sync

run:
	uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	rm -rf data/processed .pytest_cache .mypy_cache .flake8_cache \
		.ruff_cache build dist *.egg-info src/__pycache__ tests/__pycache__

lint: lint-ruff
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs
	$(MAKE) lint-flake8

lint-ruff:
	uv run ruff check .

lint-flake8:
	uv run flake8 .

lint-strict: lint-ruff
	uv run mypy --strict src
	$(MAKE) lint-flake8
