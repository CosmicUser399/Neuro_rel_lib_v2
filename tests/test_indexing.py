"""Tests for structural indexing and hybrid retrieval."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.base import Base
from app.db.models import ProcessingStatus, Standard
from app.parsers.markdown import parse_markdown
from app.services.indexing import (
    BuildDisposition,
    ChunkingConfig,
    IndexingService,
    IndexNotReadyError,
    build_structural_chunks,
)
from app.storage import LocalStorage


class StubEmbeddings:
    """Create predictable vectors without network access."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lowered = text.casefold()
        return [
            float(lowered.count("клапан") + 1),
            float(lowered.count("давление") + 1),
            float(lowered.count("материал") + 1),
        ]


@pytest.fixture
def indexing_parts(
    tmp_path: Path,
) -> tuple[IndexingService, Session, Standard, Settings]:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        chunk_max_chars=300,
        chunk_overlap_chars=30,
        table_chunk_max_chars=200,
    )
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = Session(engine)
    standard_id = str(uuid4())
    source = (
        "# ГОСТ 1\n\n"
        "## 7.4 Клапаны\n\n"
        "Рабочее давление клапана должно быть не менее 10 МПа.\n\n"
        "## 8 Материалы\n\n"
        "Материал корпуса должен быть устойчив к коррозии.\n"
    )
    content = source.encode()
    standard = Standard(
        id=standard_id,
        name="ГОСТ 1",
        source_filename="standard.md",
        sha256=hashlib.sha256(content).hexdigest(),
        status=ProcessingStatus.READY,
    )
    session.add(standard)
    session.commit()
    storage = LocalStorage(settings)
    storage.write_source(standard_id, "standard.md", content)
    service = IndexingService(
        session,
        settings,
        storage,
        StubEmbeddings(),
    )
    return service, session, standard, settings


def test_structural_chunks_keep_context_and_separate_tables() -> None:
    document = parse_markdown(
        "# Standard\n\n"
        "## 4.2 Loads\n\n"
        "Keep this paragraph intact.\n\n"
        "<table><tr><th>Item</th><th>Load</th></tr>"
        "<tr><td>A</td><td>12</td></tr></table>\n"
    )

    chunks = build_structural_chunks(
        document,
        str(uuid4()),
        "Standard",
        ChunkingConfig(
            max_chars=300,
            overlap_chars=20,
            table_max_chars=200,
        ),
    )

    assert [chunk.kind for chunk in chunks] == ["text", "table"]
    assert all(
        "Standard > 4.2 Loads" in chunk.text
        for chunk in chunks
    )
    assert all(chunk.clause == "4.2" for chunk in chunks)
    assert "<table>" not in chunks[0].text
    assert "Item | Load" in chunks[1].text


def test_build_requires_confirmation_and_overwrites_atomically(
    indexing_parts: tuple[
        IndexingService,
        Session,
        Standard,
        Settings,
    ],
) -> None:
    service, _session, standard, settings = indexing_parts

    first = service.request_build(standard.id)
    confirmation = service.request_build(standard.id)
    cancelled = service.request_build(standard.id, cancel=True)
    replacement = service.request_build(standard.id, overwrite=True)

    assert first.status == BuildDisposition.BUILT
    assert confirmation.status == BuildDisposition.CONFIRMATION_REQUIRED
    assert cancelled.status == BuildDisposition.CANCELLED
    assert replacement.status == BuildDisposition.BUILT
    assert replacement.build_id != first.build_id
    index_directory = settings.indexes_dir / standard.id
    manifest = json.loads(
        (index_directory / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["source_sha256"] == standard.sha256
    assert manifest["embedding_model"] == "text-embedding-3-large"
    assert manifest["chunk_count"] == 2
    assert set(manifest["files"]) == {
        "bm25.json",
        "chunks.json",
        "vectors.faiss",
    }


def test_hybrid_search_finds_exact_clause_number(
    indexing_parts: tuple[
        IndexingService,
        Session,
        Standard,
        Settings,
    ],
) -> None:
    service, _session, standard, _settings = indexing_parts
    service.request_build(standard.id)

    hits = service.search(standard.id, "требования пункта 7.4", top_k=2)

    assert hits[0].chunk.clause == "7.4"
    assert hits[0].lexical_rank == 1
    assert hits[0].chunk.standard_id == standard.id


def test_search_rejects_index_with_changed_source_hash(
    indexing_parts: tuple[
        IndexingService,
        Session,
        Standard,
        Settings,
    ],
) -> None:
    service, session, standard, _settings = indexing_parts
    service.request_build(standard.id)
    standard.sha256 = "0" * 64
    session.commit()

    with pytest.raises(IndexNotReadyError):
        service.search(standard.id, "клапан")

    assert standard.status == ProcessingStatus.STALE
