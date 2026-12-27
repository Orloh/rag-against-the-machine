"""Entry point for running the RAG CLI with ``python -m src``."""

import fire

from src.cli import (
    answer,
    answer_dataset,
    evaluate,
    index,
    search,
    search_dataset,
)


def main() -> None:
    """Dispatch CLI commands through Python Fire."""
    fire.Fire(
        {
            "index": index,
            "search": search,
            "search_dataset": search_dataset,
            "answer": answer,
            "answer_dataset": answer_dataset,
            "evaluate": evaluate,
        }
    )


if __name__ == "__main__":
    main()
