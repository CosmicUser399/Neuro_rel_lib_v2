"""Tests for persisted conversation orchestration."""

import json

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.models import Citation, Message, ProcessingStatus, Standard
from app.graphs.rag import RAGCitation, RAGResult
from app.services.chats import (
    ChatNotFoundError,
    ChatsService,
    QuestionValidationError,
    TitleValidationError,
)


class StubRAG:
    """Return one deterministic grounded answer."""

    def __init__(self, standard: Standard) -> None:
        self._standard = standard
        self.calls: list[tuple[str, tuple[str, ...], str | None]] = []

    def invoke(
        self,
        question: str,
        history: tuple[str, ...] = (),
        summary: str | None = None,
    ) -> RAGResult:
        self.calls.append((question, history, summary))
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


def _standard(session: Session) -> Standard:
    standard = Standard(
        name="ГОСТ 1",
        source_filename="gost-1.md",
        sha256="a" * 64,
        status=ProcessingStatus.READY,
    )
    session.add(standard)
    session.commit()
    return standard


def test_ask_persists_answer_trace_and_source(
    session: Session,
) -> None:
    standard = _standard(session)
    rag = StubRAG(standard)
    service = ChatsService(session, lambda _session: rag)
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
    assert rag.calls == [("Какое давление?", (), None)]


def test_empty_question_does_not_create_messages(
    session: Session,
) -> None:
    standard = _standard(session)
    service = ChatsService(
        session,
        lambda _session: StubRAG(standard),
    )
    chat = service.create()

    with pytest.raises(QuestionValidationError):
        service.ask(chat.id, " \n ")

    messages = session.scalars(select(Message)).all()
    assert messages == []


def test_rename_moves_chat_and_delete_removes_messages(
    session: Session,
) -> None:
    standard = _standard(session)
    service = ChatsService(session, lambda _session: StubRAG(standard))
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
