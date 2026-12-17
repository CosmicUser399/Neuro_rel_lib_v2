"""Tests for local filesystem storage."""

from pathlib import Path
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.storage import LocalStorage


def build_storage(tmp_path: Path) -> LocalStorage:
    """Create storage rooted in a temporary directory."""

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
    )
    return LocalStorage(settings)


def test_write_source_is_grouped_by_standard(tmp_path: Path) -> None:
    storage = build_storage(tmp_path)
    standard_id = str(uuid4())

    target = storage.write_source(
        standard_id,
        "../folder\\standard.md",
        b"# Standard",
    )

    assert target == (
        tmp_path / "documents" / standard_id / "standard.md"
    )
    assert target.read_bytes() == b"# Standard"


def test_write_artifact_uses_utf8(tmp_path: Path) -> None:
    storage = build_storage(tmp_path)
    standard_id = str(uuid4())

    target = storage.write_artifact(
        standard_id,
        "keywords.txt",
        "прочность",
    )

    assert target.read_text(encoding="utf-8") == "прочность"


@pytest.mark.parametrize(
    "filename",
    ["", ".", "..", "///"],
)
def test_safe_filename_rejects_empty_names(filename: str) -> None:
    with pytest.raises(ValueError, match="usable name"):
        LocalStorage.safe_filename(filename)


def test_standard_dir_requires_uuid(tmp_path: Path) -> None:
    storage = build_storage(tmp_path)

    with pytest.raises(ValueError):
        storage.standard_dir("documents", "../../outside")
