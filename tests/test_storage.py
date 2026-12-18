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


_CYRILLIC_NAME = (
    "116-ФЗ - 2026 - О промышленной безопасности ОПО.md"
)


def test_safe_filename_keeps_cyrillic_and_spaces() -> None:
    assert LocalStorage.safe_filename(_CYRILLIC_NAME) == _CYRILLIC_NAME


def test_safe_filename_drops_directory_keeps_title() -> None:
    stored = LocalStorage.safe_filename(
        "../folder\\" + _CYRILLIC_NAME,
    )

    assert stored == _CYRILLIC_NAME


def test_safe_filename_keeps_extension_when_truncated() -> None:
    stored = LocalStorage.safe_filename(("а" * 300) + ".md")

    assert len(stored) == 255
    assert stored.endswith(".md")


def test_safe_filename_replaces_illegal_windows_chars() -> None:
    stored = LocalStorage.safe_filename('a<b>c"d.md')

    assert stored == "a_b_c_d.md"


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


def test_remove_standard_clears_related_trees(tmp_path: Path) -> None:
    storage = build_storage(tmp_path)
    standard_id = str(uuid4())
    other_id = str(uuid4())
    storage.write_source(standard_id, "standard.md", b"# Standard")
    storage.write_artifact(standard_id, "keywords.txt", "слово")
    index_dir = storage.index_dir(standard_id)
    (index_dir / "manifest.json").write_text("{}\n", encoding="utf-8")
    nested = index_dir / "extra"
    nested.mkdir()
    (nested / "chunk.json").write_text("{}\n", encoding="utf-8")
    temporary = tmp_path / "indexes" / f".{standard_id}.build"
    temporary.mkdir()
    (temporary / "vectors.faiss").write_bytes(b"idx")
    storage.write_source(other_id, "other.md", b"# Other")

    storage.remove_standard(standard_id)

    assert not (tmp_path / "documents" / standard_id).exists()
    assert not (tmp_path / "artifacts" / standard_id).exists()
    assert not index_dir.exists()
    assert not temporary.exists()
    assert (tmp_path / "documents" / other_id / "other.md").is_file()


def test_remove_standard_ignores_missing_trees(tmp_path: Path) -> None:
    storage = build_storage(tmp_path)

    storage.remove_standard(str(uuid4()))
