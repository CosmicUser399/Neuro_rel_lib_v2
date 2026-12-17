"""Tests for safe standard upload and preparation."""

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.base import Base
from app.db.models import ProcessingStatus, Standard
from app.services.standards import (
    DuplicateStandardError,
    StandardsService,
    UploadValidationError,
)
from app.storage import LocalStorage


@pytest.fixture
def service_parts(
    tmp_path: Path,
) -> tuple[StandardsService, Session, Settings]:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        max_upload_bytes=1000,
    )
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = Session(engine)
    service = StandardsService(
        session,
        settings,
        LocalStorage(settings),
    )
    return service, session, settings


def test_upload_and_prepare_writes_utf8_artifacts(
    service_parts: tuple[StandardsService, Session, Settings],
) -> None:
    service, session, settings = service_parts
    content = (
        "# ГОСТ\n\n"
        "## Ключевые слова\n"
        "прочность, давление\n"
    ).encode()

    standard = service.upload_and_prepare(
        "../unsafe\\ГОСТ 1.md",
        content,
        "text/markdown; charset=utf-8",
    )

    persisted = session.get(Standard, standard.id)
    assert persisted is not None
    assert persisted.status == ProcessingStatus.READY
    assert persisted.error_message is None
    source = (
        settings.documents_dir
        / standard.id
        / standard.source_filename
    )
    assert source.read_bytes() == content
    artifacts = settings.artifacts_dir / standard.id
    assert (
        artifacts / f"{standard.name}_keywords.txt"
    ).read_text(encoding="utf-8") == "прочность\nдавление\n"
    assert (
        artifacts / f"{standard.name}_contents.txt"
    ).read_text(encoding="utf-8") == (
        "- ГОСТ\n  - Ключевые слова\n"
    )


@pytest.mark.parametrize(
    ("filename", "content", "media_type", "message"),
    [
        ("standard.txt", b"text", "text/plain", "Only .md"),
        ("standard.md", b"", "text/markdown", "empty"),
        ("standard.md", b"\xff", "text/markdown", "UTF-8"),
        ("standard.md", b"text", "application/pdf", "media type"),
    ],
)
def test_upload_rejects_invalid_input(
    service_parts: tuple[StandardsService, Session, Settings],
    filename: str,
    content: bytes,
    media_type: str,
    message: str,
) -> None:
    service, _session, _settings = service_parts

    with pytest.raises(UploadValidationError, match=message):
        service.upload(filename, content, media_type)


def test_upload_rejects_duplicate_content(
    service_parts: tuple[StandardsService, Session, Settings],
) -> None:
    service, _session, _settings = service_parts
    first = service.upload("first.md", b"# Same")

    with pytest.raises(DuplicateStandardError) as error:
        service.upload("second.md", b"# Same")

    assert error.value.standard_id == first.id
