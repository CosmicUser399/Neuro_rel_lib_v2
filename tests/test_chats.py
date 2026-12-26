"""Tests for persisted conversation orchestration."""

import json

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.models import (
    Citation,
    DocumentScope,
    Message,
    ProcessingStatus,
    Standard,
)
from app.graphs.rag import RAGCitation, RAGResult
from app.services.chats import (
    ChatNotFoundError,
    ChatsService,
    QuestionValidationError,
    SettingsValidationError,
    TitleValidationError,
)
from app.services.collections import (
    CollectionsService,
    LastCollectionNotFoundError,
)


class StubRAG:
    """Return one deterministic grounded answer."""

    def __init__(self, standard: Standard) -> None:
        self._standard = standard
        self.calls: list[
            tuple[
                str,
                tuple[str, ...],
                str | None,
                tuple[str, ...] | None,
            ]
        ] = []

    def invoke(
        self,
        question: str,
        history: tuple[str, ...] = (),
        summary: str | None = None,
        allowed_standard_ids: tuple[str, ...] | None = None,
    ) -> RAGResult:
        self.calls.append(
            (question, history, summary, allowed_standard_ids)
        )
        citation = RAGCitation(
            chunk_id="chunk-1",
            standard_id=self._standard.id,
            standard_name=self._standard.name,
            section="4 Требования",
            clause="4.1",
            excerpt="Давление не менее 10 МПа.",
        )
        return RAGResult(
            answer="Требуется давление не менее 10 МПа.",
            citations=(citation,),
            selected_standard_ids=(self._standard.id,),
            trace=({"stage": "answer"},),
            found=True,
        )


@pytest.fixture
def session() -> Session:
    """Create an isolated in-memory database session."""

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as database_session:
        yield database_session


class StubCatalog:
    """Treat the supplied standards as currently indexed."""

    def __init__(self, standards: list[Standard]) -> None:
        self._standards = standards

    def list_indexed(self) -> list[Standard]:
        return list(self._standards)

    def indexed_ids(self) -> frozenset[str]:
        return frozenset(standard.id for standard in self._standards)


def _standard(
    session: Session,
    name: str = "ГОСТ 1",
    digest: str = "a",
) -> Standard:
    standard = Standard(
        name=name,
        source_filename=f"{name}.md",
        sha256=digest * 64,
        status=ProcessingStatus.READY,
    )
    session.add(standard)
    session.commit()
    return standard


def _service(
    session: Session,
    standards: list[Standard],
    rag: StubRAG | None = None,
) -> ChatsService:
    catalog = StubCatalog(standards)
    factory = None if rag is None else (lambda _session: rag)
    return ChatsService(session, factory, catalog)


def test_ask_persists_answer_trace_and_source(
    session: Session,
) -> None:
    standard = _standard(session)
    rag = StubRAG(standard)
    service = _service(session, [standard], rag)
    chat = service.create()

    answer = service.ask(chat.id, "  Какое давление?  ")
    persisted = service.get(chat.id)

    assert answer.role == "assistant"
    assert persisted.title == "Какое давление?"
    assert [message.role for message in persisted.messages] == [
        "user",
        "assistant",
    ]
    assert persisted.messages[0].content == "Какое давление?"
    assert json.loads(answer.search_trace or "[]") == [
        {"stage": "answer"}
    ]
    assert len(answer.citations) == 1
    assert answer.citations[0].standard_id == standard.id
    assert rag.calls == [
        ("Какое давление?", (), None, (standard.id,))
    ]


def test_empty_question_does_not_create_messages(
    session: Session,
) -> None:
    standard = _standard(session)
    service = _service(session, [standard], StubRAG(standard))
    chat = service.create()

    with pytest.raises(QuestionValidationError):
        service.ask(chat.id, " \n ")

    messages = session.scalars(select(Message)).all()
    assert messages == []


def test_rename_moves_chat_and_delete_removes_messages(
    session: Session,
) -> None:
    standard = _standard(session)
    service = _service(session, [standard], StubRAG(standard))
    older = service.create("Старый")
    service.create("Новый")
    service.ask(older.id, "Какое давление?")

    renamed = service.rename(older.id, "  Давление  ")

    assert renamed.title == "Давление"
    assert [chat.title for chat in service.list()] == [
        "Давление",
        "Новый",
    ]
    with pytest.raises(TitleValidationError):
        service.rename(older.id, " ")
    with pytest.raises(TitleValidationError):
        service.rename(older.id, "Я" * 256)
    assert service.get(older.id).title == "Давление"
    assert len(service.get(older.id).messages) == 2

    service.delete(older.id)

    assert [chat.title for chat in service.list()] == ["Новый"]
    assert session.scalars(select(Message)).all() == []
    assert session.scalars(select(Citation)).all() == []
    with pytest.raises(ChatNotFoundError):
        service.get(older.id)


def test_missing_chat_cannot_be_renamed_or_deleted(
    session: Session,
) -> None:
    service = ChatsService(session)

    with pytest.raises(ChatNotFoundError):
        service.rename("missing", "Название")
    with pytest.raises(ChatNotFoundError):
        service.delete("missing")


def test_settings_are_isolated_and_limit_search(
    session: Session,
) -> None:
    first = _standard(session, "ГОСТ A", "a")
    second = _standard(session, "ГОСТ B", "b")
    rag = StubRAG(first)
    service = _service(session, [first, second], rag)
    chat = service.create("Первый")
    other = service.create("Второй")

    saved = service.update_settings(
        chat.id,
        "Клапаны",
        "  Только первый стандарт  ",
        DocumentScope.SELECTED,
        [first.id],
    )

    assert saved.title == "Клапаны"
    assert saved.description == "Только первый стандарт"
    assert saved.document_scope == DocumentScope.SELECTED
    assert service.selected_standard_ids(saved) == (first.id,)
    assert service.get(other.id).document_scope == DocumentScope.ALL

    service.ask(chat.id, "Какое давление?")
    service.ask(other.id, "Какое давление?")

    assert rag.calls[0][3] == (first.id,)
    assert set(rag.calls[1][3]) == {first.id, second.id}


def test_settings_require_at_least_one_document(
    session: Session,
) -> None:
    standard = _standard(session)
    service = _service(session, [standard])
    chat = service.create()

    with pytest.raises(SettingsValidationError):
        service.update_settings(
            chat.id,
            "Диалог",
            None,
            DocumentScope.SELECTED,
            [],
        )


def test_all_scope_includes_newly_indexed_documents(
    session: Session,
) -> None:
    first = _standard(session, "ГОСТ A", "a")
    catalog = StubCatalog([first])
    service = ChatsService(session, catalog=catalog)
    chat = service.create()
    second = _standard(session, "ГОСТ B", "b")
    catalog._standards.append(second)

    assert set(service.selected_standard_ids(service.get(chat.id))) == {
        first.id,
        second.id,
    }


def test_last_collection_uses_named_collection_or_errors(
    session: Session,
) -> None:
    first = _standard(session, "ГОСТ A", "a")
    second = _standard(session, "ГОСТ B", "b")
    rag = StubRAG(first)
    catalog = StubCatalog([first, second])
    service = ChatsService(session, lambda _session: rag, catalog)
    collections = CollectionsService(session, catalog)
    previous = service.create("Предыдущий")
    current = service.create("Текущий")
    saved = collections.create("Клапаны", [first.id])
    service.update_settings(
        previous.id,
        "Предыдущий",
        None,
        DocumentScope.SELECTED,
        [first.id],
        saved.id,
    )
    service.ask(previous.id, "Какое давление?")

    last = collections.last_applied(current.id)
    assert last.id == saved.id
    assert [document.id for document in last.documents] == [first.id]

    manual = service.create("Ручной")
    service.update_settings(
        manual.id,
        "Ручной",
        None,
        DocumentScope.SELECTED,
        [second.id],
    )
    service.ask(manual.id, "Другой вопрос?")
    with pytest.raises(LastCollectionNotFoundError):
        collections.last_applied(current.id)
