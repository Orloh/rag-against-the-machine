"""Smoke tests for the project scaffold."""

import fire
import pydantic
import tqdm

import src


def test_package_importable() -> None:
    """The src package and required dependencies are importable."""
    assert src is not None
    assert fire is not None
    assert pydantic is not None
    assert tqdm is not None
