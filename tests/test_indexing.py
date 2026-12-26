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
from app.services.documents import IndexedDocumentsService
from app.services.indexing import (
    BuildDisposition,
    ChunkingConfig,
    IndexChunk,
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
    assert chunks[1].kind == "table"
    assert "<table>" in chunks[1].text
    assert "<th>Item</th>" in chunks[1].text
    assert "<td>A</td>" in chunks[1].text
    assert chunks[1].table_id is not None
    assert chunks[1].source_start_line == chunks[1].source_end_line


def test_each_subclause_becomes_its_own_chunk() -> None:
    document = parse_markdown(
        "# Часть II\n\n"
        "## 7.1. Техническое обслуживание\n\n"
        "7.1.1. Техническое обслуживание для всех видов "
        "электрических машин.\n\n"
        "7.1.2. При ТО производятся следующие работы:\n"
        "* подтяжка контактов и креплений;\n"
        "* смена щеток.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Ящура",
        ChunkingConfig(
            max_chars=1800,
            overlap_chars=200,
            table_max_chars=1200,
        ),
    )

    assert [chunk.clause for chunk in chunks] == ["7.1.1", "7.1.2"]
    assert [chunk.kind for chunk in chunks] == ["text", "text"]
    assert chunks[0].section == (
        "Часть II > 7.1. Техническое обслуживание"
    )
    assert "7.1.2." not in chunks[0].text
    assert "7.1.1." not in chunks[1].text
    assert "* смена щеток." in chunks[1].text
    assert chunks[0].source_end_line < chunks[1].source_start_line


def test_nested_subclauses_are_not_merged() -> None:
    document = parse_markdown(
        "## 7.1. Обслуживание\n\n"
        "7.1.2. Общие работы раздела.\n\n"
        "7.1.2.1. Первая операция.\n\n"
        "7.1.2.2. Вторая операция.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    assert [chunk.clause for chunk in chunks] == [
        "7.1.2",
        "7.1.2.1",
        "7.1.2.2",
    ]
    assert "7.1.2.1." not in chunks[0].text
    assert "Первая операция." not in chunks[2].text


def test_preamble_stays_apart_from_the_first_subclause() -> None:
    document = parse_markdown(
        "## 7.1. Обслуживание\n\n"
        "Общие положения раздела.\n\n"
        "7.1.1. Первый подпункт.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    assert [chunk.clause for chunk in chunks] == ["7.1", "7.1.1"]
    assert "Первый подпункт." not in chunks[0].text
    assert "Общие положения" not in chunks[1].text


def test_large_subclause_splits_without_the_next_one() -> None:
    document = parse_markdown(
        "## 7.1. Обслуживание\n\n"
        f"7.1.1. {'А' * 500}\n\n"
        "7.1.2. Короткий подпункт.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(
            max_chars=200,
            overlap_chars=20,
            table_max_chars=200,
        ),
    )

    clauses = [chunk.clause for chunk in chunks]
    assert clauses[-1] == "7.1.2"
    assert clauses.count("7.1.2") == 1
    assert clauses.count("7.1.1") >= 2
    assert all(
        "7.1.2." not in chunk.text
        for chunk in chunks
        if chunk.clause == "7.1.1"
    )
    assert "А" not in chunks[-1].text


def test_decimal_value_does_not_start_a_subclause() -> None:
    document = parse_markdown(
        "## 7.1. Обслуживание\n\n"
        "7.1.1. Норма составляет:\n"
        "2.5 МПа для корпуса.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    assert len(chunks) == 1
    assert chunks[0].clause == "7.1.1"
    assert "2.5 МПа" in chunks[0].text


def test_single_level_items_are_separate_chunks() -> None:
    document = parse_markdown(
        "## Правила\n\n"
        "1. Первый пункт.\n\n"
        "2. Второй пункт.\n\n"
        "3. Третий пункт.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    assert [chunk.clause for chunk in chunks] == ["1", "2", "3"]
    assert "Второй пункт." not in chunks[0].text
    assert "Первый пункт." not in chunks[1].text
    assert "Третий пункт." not in chunks[1].text


def test_each_section_uses_its_own_numbering_depth() -> None:
    document = parse_markdown(
        "## 4. Требования\n\n"
        "1. Первый.\n\n"
        "2. Второй.\n\n"
        "## 5. Методы\n\n"
        "5.1. Первый метод.\n\n"
        "5.2. Второй метод.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    assert [chunk.clause for chunk in chunks] == [
        "1",
        "2",
        "5.1",
        "5.2",
    ]
    assert "5.1." not in chunks[1].text
    assert "Первый." not in chunks[2].text


def test_indented_number_stays_in_the_current_item() -> None:
    document = parse_markdown(
        "## Правила\n\n"
        "4. Правило применяется с учетом особенностей:\n"
        "    5. Следующий номер с отступом остается внутри.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    assert len(chunks) == 1
    assert chunks[0].clause == "4"
    assert "Следующий номер" in chunks[0].text


def test_shallower_number_stays_inside_a_deeper_clause() -> None:
    document = parse_markdown(
        "## 7.1. Обслуживание\n\n"
        "7.1.1. Норма включает:\n"
        "1. первое условие без отступа.\n"
        "2.5 МПа для корпуса.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    assert len(chunks) == 1
    assert chunks[0].clause == "7.1.1"
    assert "первое условие" in chunks[0].text
    assert "2.5 МПа" in chunks[0].text


def test_unrelated_shallower_number_is_not_its_own_chunk() -> None:
    document = parse_markdown(
        "## Смешанный раздел\n\n"
        "5.1. Короткий пункт без потомков.\n\n"
        "8.3.1. Глубокий пункт.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    assert [chunk.clause for chunk in chunks] == [None, "8.3.1"]
    assert "5.1." in chunks[0].text
    assert "Глубокий пункт." not in chunks[0].text


def test_deep_number_without_final_dot_opens_a_chunk() -> None:
    document = parse_markdown(
        "## 7.1. Обслуживание\n\n"
        "7.1.1 Текст без завершающей точки.\n\n"
        "7.1.2 Следующий пункт.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    assert [chunk.clause for chunk in chunks] == ["7.1.1", "7.1.2"]
    assert "Следующий пункт." not in chunks[0].text


def test_single_dot_without_final_dot_is_not_a_clause() -> None:
    document = parse_markdown(
        "## Раздел\n\n"
        "7.1 Текст без точки остается абзацем.\n\n"
        "Продолжение того же раздела.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    assert len(chunks) == 1
    assert chunks[0].clause is None
    assert "Продолжение" in chunks[0].text


def test_number_inside_a_table_does_not_open_a_chunk() -> None:
    document = parse_markdown(
        "## 4.2. Loads\n\n"
        "Текст раздела.\n\n"
        "<table>\n"
        "<tr><td>\n"
        "1. не пункт\n"
        "</td></tr>\n"
        "</table>\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    assert [(chunk.kind, chunk.clause) for chunk in chunks] == [
        ("text", "4.2"),
        ("table", "4.2"),
    ]
    assert "не пункт" not in chunks[0].text


def test_page_break_does_not_split_a_subclause() -> None:
    filler = "Примечание остается в том же пункте. " * 12
    document = parse_markdown(
        "## Таблица 2\n\n"
        "4. Правило применяется с учетом следующих особенностей:\n\n"
        f"{filler}\n\n"
        "    2. суммарное количество опасных веществ находится "
        "в линейных частях\n\n"
        "----\n"
        "*Страница 33*\n\n"
        "присоединенных трубопроводов учитывается до узлов "
        "арматуры.\n\n"
        "(Пункт 4 дополнительно включен Федеральным законом "
        "N 534-ФЗ)\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "116-ФЗ",
        ChunkingConfig(
            max_chars=700,
            overlap_chars=40,
            table_max_chars=200,
        ),
    )

    assert len(chunks) == 1
    assert chunks[0].clause == "4"
    assert "Страница 33" not in chunks[0].text
    assert "----" not in chunks[0].text
    assert (
        "в линейных частях присоединенных трубопроводов"
        in chunks[0].text
    )
    assert "N 534-ФЗ" in chunks[0].text
    assert chunks[0].source_start_line < chunks[0].source_end_line


def test_page_break_does_not_merge_the_next_subclause() -> None:
    document = parse_markdown(
        "## 7.1. Обслуживание\n\n"
        "7.1.1. Текст обрывается на линейных частях\n\n"
        "----\n"
        "*Страница 33*\n\n"
        "и продолжается на следующей странице.\n\n"
        "7.1.2. Следующий подпункт.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    assert [chunk.clause for chunk in chunks] == ["7.1.1", "7.1.2"]
    assert (
        "линейных частях и продолжается на следующей странице."
        in chunks[0].text
    )
    assert "7.1.2." not in chunks[0].text
    assert "Страница 33" not in chunks[0].text


def test_long_page_break_stays_inside_one_part() -> None:
    document = parse_markdown(
        "## 7.1. Обслуживание\n\n"
        "7.1.1. Начало подпункта.\n\n"
        f"{'Абзац остается целиком. ' * 40}\n\n"
        "Фрагмент обрывается на линейных частях\n\n"
        "----\n"
        "*Страница 12*\n\n"
        "присоединенных трубопроводов и заканчивается здесь.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(
            max_chars=300,
            overlap_chars=0,
            table_max_chars=200,
        ),
    )

    assert len(chunks) > 1
    assert all(chunk.clause == "7.1.1" for chunk in chunks)
    carriers = [
        chunk
        for chunk in chunks
        if "присоединенных трубопроводов" in chunk.text
    ]
    assert len(carriers) == 1
    assert "линейных частях" in carriers[0].text
    assert "Страница 12" not in carriers[0].text


def test_table_keeps_the_subclause_that_contains_it() -> None:
    document = parse_markdown(
        "## 4.2. Loads\n\n"
        "4.2.1. Before table.\n\n"
        "<table><tr><th>Item</th><th>Load</th></tr>"
        "<tr><td>A</td><td>12</td></tr></table>\n\n"
        "4.2.2. After table.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(
            max_chars=300,
            overlap_chars=20,
            table_max_chars=200,
        ),
    )

    assert [(chunk.kind, chunk.clause) for chunk in chunks] == [
        ("text", "4.2.1"),
        ("table", "4.2.1"),
        ("text", "4.2.2"),
    ]
    assert "<th>Item</th>" in chunks[1].text
    assert "<td>A</td>" in chunks[1].text
    assert "<table>" not in chunks[0].text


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


def test_search_uses_existing_index_after_source_hash_change(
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

    hits = service.search(standard.id, "клапан")

    assert hits
    assert standard.status == ProcessingStatus.STALE
    assert service.has_index(standard.id)
    assert not service.has_current_index(standard.id)


def test_search_rejects_missing_index_files(
    indexing_parts: tuple[
        IndexingService,
        Session,
        Standard,
        Settings,
    ],
) -> None:
    service, session, standard, settings = indexing_parts
    service.request_build(standard.id)
    index_directory = settings.indexes_dir / standard.id
    (index_directory / "chunks.json").unlink()
    session.commit()

    with pytest.raises(IndexNotReadyError):
        service.search(standard.id, "клапан")

    assert not service.has_index(standard.id)


def test_catalog_includes_standard_with_stale_index(
    indexing_parts: tuple[
        IndexingService,
        Session,
        Standard,
        Settings,
    ],
) -> None:
    service, session, standard, settings = indexing_parts
    service.request_build(standard.id)
    standard.sha256 = "0" * 64
    standard.status = ProcessingStatus.STALE
    session.commit()
    catalog = IndexedDocumentsService(
        session,
        settings,
        LocalStorage(settings),
        service,
    )

    assert [item.id for item in catalog.list_indexed()] == [
        standard.id
    ]
    assert not service.has_current_index(standard.id)


def test_table_rows_repeat_header_and_keep_row_coordinates() -> None:
    document = parse_markdown(
        "# Standard\n\n"
        "## 4.2 Loads\n\n"
        "<table>\n"
        "<tr><th>Item</th><th>Load</th></tr>\n"
        "<tr><td>A</td><td>12</td></tr>\n"
        "<tr><td>B</td><td>15</td></tr>\n"
        "</table>\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(
            max_chars=300,
            overlap_chars=20,
            table_max_chars=200,
        ),
    )

    table_chunks = [chunk for chunk in chunks if chunk.kind == "table"]
    assert len(table_chunks) == 2
    assert all("<th>Item</th>" in chunk.text for chunk in table_chunks)
    assert "<td>A</td>" in table_chunks[0].text
    assert "<td>B</td>" not in table_chunks[0].text
    assert "<td>B</td>" in table_chunks[1].text
    assert "<td>A</td>" not in table_chunks[1].text
    assert table_chunks[0].table_id == table_chunks[1].table_id
    assert table_chunks[0].source_start_line == 7
    assert table_chunks[1].source_start_line == 8
    assert all(
        chunk.text.startswith("Стандарт: Standard\nРаздел:")
        for chunk in table_chunks
    )


def test_heading_notes_share_table_id() -> None:
    document = parse_markdown(
        "# Standard\n\n"
        "## Таблица 2\n\n"
        "<table>\n"
        "<tr><th>Item</th><th>Load</th></tr>\n"
        "<tr><td>A</td><td>12</td></tr>\n"
        "</table>\n\n"
        "### Примечания:\n\n"
        "1. Первое примечание.\n\n"
        "2. Второе примечание.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    table_chunks = [chunk for chunk in chunks if chunk.kind == "table"]
    note_chunks = [
        chunk
        for chunk in chunks
        if chunk.kind == "text" and "примечание" in chunk.text
    ]
    assert len(table_chunks) == 1
    assert len(note_chunks) == 2
    assert table_chunks[0].table_id is not None
    assert all(
        chunk.table_id == table_chunks[0].table_id
        for chunk in note_chunks
    )
    assert all(chunk.kind == "text" for chunk in note_chunks)


def test_adjacent_notes_share_table_id() -> None:
    document = parse_markdown(
        "## 4.2 Loads\n\n"
        "4.2.1. Before table.\n\n"
        "<table>\n"
        "<tr><th>Item</th><th>Load</th></tr>\n"
        "<tr><td>A</td><td>12</td></tr>\n"
        "</table>\n\n"
        "Примечания:\n\n"
        "Текст примечания к таблице.\n\n"
        "4.2.2. After table.\n"
    )

    chunks = build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(),
    )

    table_chunk = next(
        chunk for chunk in chunks if chunk.kind == "table"
    )
    note_chunks = [
        chunk
        for chunk in chunks
        if chunk.kind == "text" and "примечан" in chunk.text.casefold()
    ]
    after_chunk = next(
        chunk for chunk in chunks if chunk.clause == "4.2.2"
    )
    assert table_chunk.table_id is not None
    assert note_chunks
    assert all(
        chunk.table_id == table_chunk.table_id
        for chunk in note_chunks
    )
    assert after_chunk.table_id is None


def test_table_search_text_omits_html_tags(
    indexing_parts: tuple[
        IndexingService,
        Session,
        Standard,
        Settings,
    ],
) -> None:
    _service, session, standard, settings = indexing_parts
    source = (
        "# ГОСТ 1\n\n"
        "## 7.4 Клапаны\n\n"
        "<table><tr><th>Item</th><th>Load</th></tr>"
        "<tr><td>Клапан</td><td>12</td></tr></table>\n"
    )
    content = source.encode()
    storage = LocalStorage(settings)
    storage.write_source(standard.id, "standard.md", content)
    standard.sha256 = hashlib.sha256(content).hexdigest()
    session.commit()

    recorded: list[str] = []

    class RecordingEmbeddings(StubEmbeddings):
        def embed_documents(
            self,
            texts: list[str],
        ) -> list[list[float]]:
            recorded.extend(texts)
            return super().embed_documents(texts)

    service = IndexingService(
        session,
        settings,
        storage,
        RecordingEmbeddings(),
    )
    service.request_build(standard.id, overwrite=True)

    assert recorded
    assert all("<table>" not in text for text in recorded)
    assert all("<td>" not in text for text in recorded)
    assert any("Клапан" in text for text in recorded)
    chunks = json.loads(
        (settings.indexes_dir / standard.id / "chunks.json").read_text(
            encoding="utf-8"
        )
    )
    table_chunk = next(
        item for item in chunks if item["kind"] == "table"
    )
    assert "<table>" in table_chunk["text"]
    manifest = json.loads(
        (
            settings.indexes_dir / standard.id / "manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["version"] == 6


def _formula_chunks(
    source: str,
    max_chars: int = 200,
    overlap_chars: int = 20,
) -> list[IndexChunk]:
    document = parse_markdown(source)
    return build_structural_chunks(
        document,
        "standard-id",
        "Standard",
        ChunkingConfig(
            max_chars=max_chars,
            overlap_chars=overlap_chars,
            table_max_chars=200,
        ),
    )


def _assert_formula_intact(
    chunks: list[IndexChunk],
    formula: str,
    marker: str,
) -> None:
    carriers = [
        chunk for chunk in chunks if formula in chunk.text
    ]
    assert carriers
    for chunk in chunks:
        if marker in chunk.text:
            assert formula in chunk.text


def test_inline_formula_stays_whole_at_size_limit() -> None:
    formula = "$E = mc^{2} + pV$"
    prefix = "Начало пункта содержит достаточно текста. " * 4
    suffix = " После формулы текст продолжается ещё долго. " * 8
    chunks = _formula_chunks(
        "## 4. Формулы\n\n"
        f"4.1. {prefix}{formula}{suffix}\n"
    )

    assert len(chunks) > 1
    _assert_formula_intact(chunks, formula, "mc^{2}")
    assert all(
        "$E" not in chunk.text or formula in chunk.text
        for chunk in chunks
    )


def test_display_formula_with_inner_period_stays_whole() -> None:
    formula = "$$ A = 0,4A_s + 0,4A_p + 0,2A_l. $$"
    prefix = "Коэффициент сочетаний определяется так. " * 5
    suffix = " Дальше следует пояснение к формуле. " * 8
    chunks = _formula_chunks(
        "## 4. Формулы\n\n"
        f"4.1. {prefix}{formula}{suffix}\n"
    )

    assert len(chunks) > 1
    _assert_formula_intact(chunks, formula, "0,4A_s")
    assert all(
        "$$" not in chunk.text or formula in chunk.text
        for chunk in chunks
    )


@pytest.mark.parametrize(
    "formula",
    [
        "$$\nA = 1\n\nB = 2\n$$",
        "\\begin{equation}\nA = 1\n\nB = 2\n\\end{equation}",
        "\\begin{equation*}\nA = 1\n\nB = 2\n\\end{equation*}",
        "\\begin{gather}\nA = 1\n\nB = 2\n\\end{gather}",
        "\\begin{gather*}\nA = 1\n\nB = 2\n\\end{gather*}",
        "\\begin{multline}\nA = 1\n\nB = 2\n\\end{multline}",
        "\\begin{multline*}\nA = 1\n\nB = 2\n\\end{multline*}",
    ],
)
def test_multiline_formula_ignores_inner_blank_lines(
    formula: str,
) -> None:
    prefix = "Перед формулой расположен длинный абзац. " * 6
    suffix = "После формулы расположен ещё один абзац. " * 6
    chunks = _formula_chunks(
        "## 4. Формулы\n\n"
        f"4.1. {prefix}\n\n"
        f"{formula}\n\n"
        f"{suffix}\n"
    )

    assert len(chunks) > 1
    _assert_formula_intact(chunks, formula, "A = 1")
    carriers = [chunk for chunk in chunks if "A = 1" in chunk.text]
    assert carriers
    assert all("B = 2" in chunk.text for chunk in carriers)


def test_formula_longer_than_limit_stays_in_one_chunk() -> None:
    formula = "$$" + ("x_i+" * 80) + "y$$"
    chunks = _formula_chunks(
        "## 4. Формулы\n\n"
        "4.1. Короткая подводка.\n\n"
        f"{formula}\n\n"
        "Пояснение после длинной формулы.\n",
        max_chars=200,
    )

    carriers = [chunk for chunk in chunks if "x_i+" in chunk.text]
    assert len(carriers) == 1
    assert formula in carriers[0].text
    assert len(carriers[0].text) > 200


def test_overlap_does_not_start_inside_a_formula() -> None:
    formula = "$$" + ("A_i+" * 40) + "Z$$"
    prefix = "Текст до формулы занимает место. " * 8
    suffix = "Текст после формулы тоже длинный. " * 8
    chunks = _formula_chunks(
        "## 4. Формулы\n\n"
        f"4.1. {prefix}{formula} {suffix}\n",
        max_chars=200,
        overlap_chars=40,
    )

    assert len(chunks) > 1
    _assert_formula_intact(chunks, formula, "A_i+")
    for chunk in chunks:
        if "A_i+" in chunk.text:
            assert formula in chunk.text


def test_number_inside_multiline_formula_does_not_open_clause() -> None:
    chunks = _formula_chunks(
        "## Правила\n\n"
        "1. Первый пункт с формулой:\n"
        "$$\n"
        "1. не пункт\n"
        "A = 1\n"
        "$$\n\n"
        "2. Второй пункт.\n",
        max_chars=1800,
        overlap_chars=200,
    )

    assert [chunk.clause for chunk in chunks] == ["1", "2"]
    assert "не пункт" in chunks[0].text
    assert "A = 1" in chunks[0].text
    assert "не пункт" not in chunks[1].text


def test_table_row_keeps_cell_formulas_whole() -> None:
    inline = "$E = mc^{2}$"
    display = "$$\nA = 0,4A_s + 0,4A_p\n$$"
    chunks = _formula_chunks(
        "## 4.2 Loads\n\n"
        "<table>\n"
        "<tr><th>Item</th><th>Formula</th></tr>\n"
        f"<tr><td>A</td><td>{inline}</td></tr>\n"
        "<tr><td>B</td><td>\n"
        f"{display}\n"
        "</td></tr>\n"
        "</table>\n",
        max_chars=1800,
        overlap_chars=200,
    )

    table_chunks = [chunk for chunk in chunks if chunk.kind == "table"]
    assert len(table_chunks) == 2
    assert inline in table_chunks[0].text
    assert display in table_chunks[1].text
    assert "<td>A</td>" in table_chunks[0].text
    assert "<td>B</td>" in table_chunks[1].text
