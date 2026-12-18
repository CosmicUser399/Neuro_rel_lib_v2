"""Tests for safe standard upload and preparation."""

from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.base import Base
from app.db.models import (
    Chat,
    Citation,
    IndexBuild,
    Message,
    ProcessingStatus,
    Standard,
)
from app.services.standards import (
    DuplicateStandardError,
    StandardNotFoundError,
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

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(
        dbapi_connection: object,
        _connection_record: object,
    ) -> None:
        cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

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


def test_upload_preserves_cyrillic_filename(
    service_parts: tuple[StandardsService, Session, Settings],
) -> None:
    service, _session, settings = service_parts
    filename = (
        "116-ФЗ - 2026 - О промышленной безопасности ОПО.md"
    )
    content = (
        "# ГОСТ\n\n"
        "## Ключевые слова\n"
        "прочность, давление\n"
    ).encode()

    standard = service.upload_and_prepare(
        "../folder\\" + filename,
        content,
        "text/markdown",
    )

    assert standard.source_filename == filename
    assert standard.name == Path(filename).stem
    source = settings.documents_dir / standard.id / filename
    artifacts = settings.artifacts_dir / standard.id
    stem = Path(filename).stem
    assert source.read_bytes() == content
    assert (artifacts / f"{stem}_keywords.txt").is_file()
    assert (artifacts / f"{stem}_contents.txt").is_file()


def test_upload_rejects_duplicate_content(
    service_parts: tuple[StandardsService, Session, Settings],
) -> None:
    service, _session, _settings = service_parts
    first = service.upload("first.md", b"# Same")

    with pytest.raises(DuplicateStandardError) as error:
        service.upload("second.md", b"# Same")

    assert error.value.standard_id == first.id


def test_delete_removes_rows_and_stored_files(
    service_parts: tuple[StandardsService, Session, Settings],
) -> None:
    service, session, settings = service_parts
    standard = service.upload_and_prepare(
        "ГОСТ.md",
        "# ГОСТ\n".encode(),
        "text/markdown",
    )
    other = service.upload_and_prepare(
        "Оставить.md",
        "# Оставить\n".encode(),
        "text/markdown",
    )
    index_dir = settings.indexes_dir / standard.id
    index_dir.mkdir(parents=True)
    (index_dir / "manifest.json").write_text("{}\n", encoding="utf-8")
    temporary = settings.indexes_dir / f".{standard.id}.build"
    temporary.mkdir()
    (temporary / "vectors.faiss").write_bytes(b"idx")
    chat = Chat(title="Диалог")
    session.add(chat)
    session.flush()
    message = Message(
        chat_id=chat.id,
        role="assistant",
        content="Ответ",
    )
    session.add(message)
    session.flush()
    session.add(
        Citation(
            message_id=message.id,
            standard_id=standard.id,
            chunk_id="chunk-1",
            position=0,
        )
    )
    session.add(
        IndexBuild(
            standard_id=standard.id,
            source_sha256=standard.sha256,
        )
    )
    session.commit()

    assert service.delete(standard.id) == "ГОСТ"

    assert session.get(Standard, standard.id) is None
    assert session.get(Standard, other.id) is not None
    assert session.get(Message, message.id) is not None
    citations = session.scalars(
        select(Citation).where(Citation.standard_id == standard.id)
    ).all()
    builds = session.scalars(
        select(IndexBuild).where(IndexBuild.standard_id == standard.id)
    ).all()
    assert list(citations) == []
    assert list(builds) == []
    assert not (settings.documents_dir / standard.id).exists()
    assert not (settings.artifacts_dir / standard.id).exists()
    assert not index_dir.exists()
    assert not temporary.exists()
    other_source = (
        settings.documents_dir / other.id / other.source_filename
    )
    assert other_source.is_file()


def test_delete_missing_standard_raises(
    service_parts: tuple[StandardsService, Session, Settings],
) -> None:
    service, _session, _settings = service_parts

    with pytest.raises(StandardNotFoundError):
        service.delete(str(uuid4()))
