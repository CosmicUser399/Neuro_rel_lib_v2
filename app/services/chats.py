"""Persisted chat orchestration for the RAG workflow."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Chat, Citation, Message
from app.graphs.rag import RAGGraph, RAGResult

_HISTORY_LIMIT = 8
_TITLE_LIMIT = 80
_STORED_TITLE_LIMIT = 255


class ChatNotFoundError(LookupError):
    """A requested chat does not exist."""


class QuestionValidationError(ValueError):
    """A chat question does not satisfy the input contract."""


class TitleValidationError(ValueError):
    """A chat title does not satisfy the input contract."""


class RAGRunner(Protocol):
    """Minimal RAG boundary used by the chat service."""

    def invoke(
        self,
        question: str,
        history: tuple[str, ...] = (),
        summary: str | None = None,
    ) -> RAGResult:
        """Answer one question using the standards corpus."""


RAGFactory = Callable[[Session], RAGRunner]


class ChatsService:
    """Create, retrieve, rename, delete, and continue chats."""

    def __init__(
        self,
        session: Session,
        rag_factory: RAGFactory | None = None,
    ) -> None:
        self._session = session
        self._rag_factory = rag_factory or RAGGraph

    def create(self, title: str | None = None) -> Chat:
        """Create an empty chat."""

        cleaned_title = " ".join((title or "").split())
        chat = Chat(title=cleaned_title[:255] or "Новый диалог")
        self._session.add(chat)
        self._session.commit()
        self._session.refresh(chat)
        return chat

    def list(self) -> list[Chat]:
        """List chats from most recently updated to oldest."""

        return list(
            self._session.scalars(
                select(Chat).order_by(
                    Chat.updated_at.desc(),
                    Chat.created_at.desc(),
                )
            )
        )

    def get(self, chat_id: str) -> Chat:
        """Return one chat with messages and citations loaded."""

        chat = self._session.scalar(
            select(Chat)
            .where(Chat.id == chat_id)
            .options(
                selectinload(Chat.messages).selectinload(
                    Message.citations
                )
            )
        )
        if chat is None:
            raise ChatNotFoundError(chat_id)
        return chat

    def ask(self, chat_id: str, question: str) -> Message:
        """Run RAG and atomically save the question and answer."""

        cleaned = " ".join(question.split())
        if not cleaned:
            raise QuestionValidationError("Question cannot be empty.")
        chat = self.get(chat_id)
        history = tuple(
            f"{message.role}: {message.content}"
            for message in chat.messages[-_HISTORY_LIMIT:]
        )
        result = self._rag_factory(self._session).invoke(
            cleaned,
            history,
            chat.summary,
        )
        now = datetime.now(UTC)
        user_message = Message(
            chat_id=chat.id,
            role="user",
            content=cleaned,
            created_at=now,
        )
        assistant_message = Message(
            chat_id=chat.id,
            role="assistant",
            content=result.answer,
            search_trace=json.dumps(
                result.trace,
                ensure_ascii=False,
            ),
            created_at=now,
        )
        assistant_message.citations = [
            Citation(
                standard_id=citation.standard_id,
                chunk_id=citation.chunk_id,
                section=citation.section,
                clause=citation.clause,
                excerpt=citation.excerpt,
                position=position,
            )
            for position, citation in enumerate(result.citations, start=1)
        ]
        if not chat.messages:
            chat.title = cleaned[:_TITLE_LIMIT]
        chat.updated_at = now
        self._session.add_all([user_message, assistant_message])
        try:
            self._session.commit()
        except Exception:
            self._session.rollback()
            raise
        self._session.refresh(assistant_message)
        return assistant_message

    def rename(self, chat_id: str, title: str) -> Chat:
        """Replace the title of an existing chat."""

        chat = self.get(chat_id)
        cleaned = " ".join(title.split())
        if not cleaned:
            raise TitleValidationError("Title cannot be empty.")
        if len(cleaned) > _STORED_TITLE_LIMIT:
            raise TitleValidationError(
                "Title cannot be longer than 255 characters."
            )
        chat.title = cleaned
        chat.updated_at = datetime.now(UTC)
        try:
            self._session.commit()
        except Exception:
            self._session.rollback()
            raise
        self._session.refresh(chat)
        return chat

    def delete(self, chat_id: str) -> None:
        """Delete a chat together with its messages."""

        chat = self.get(chat_id)
        self._session.delete(chat)
        try:
            self._session.commit()
        except Exception:
            self._session.rollback()
            raise
