"""Persisted chat orchestration for the RAG workflow."""

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.models import (
    Chat,
    ChatDocument,
    Citation,
    DocumentCollection,
    DocumentScope,
    Message,
)
from app.graphs.rag import RAGGraph, RAGResult
from app.services.documents import DocumentCatalog, IndexedDocumentsService

_HISTORY_LIMIT = 8
_TITLE_LIMIT = 80
_STORED_TITLE_LIMIT = 255


class ChatNotFoundError(LookupError):
    """A requested chat does not exist."""


class QuestionValidationError(ValueError):
    """A chat question does not satisfy the input contract."""


class TitleValidationError(ValueError):
    """A chat title does not satisfy the input contract."""


class SettingsValidationError(ValueError):
    """Chat settings do not satisfy the input contract."""


class RAGRunner(Protocol):
    """Minimal RAG boundary used by the chat service."""

    def invoke(
        self,
        question: str,
        history: tuple[str, ...] = (),
        summary: str | None = None,
        allowed_standard_ids: tuple[str, ...] | None = None,
    ) -> RAGResult:
        """Answer one question using the standards corpus."""


RAGFactory = Callable[[Session], RAGRunner]


class ChatsService:
    """Create, retrieve, rename, delete, and continue chats."""

    def __init__(
        self,
        session: Session,
        rag_factory: RAGFactory | None = None,
        catalog: DocumentCatalog | None = None,
    ) -> None:
        self._session = session
        self._rag_factory = rag_factory or RAGGraph
        self._catalog = catalog or IndexedDocumentsService(session)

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
                ),
                selectinload(Chat.document_links),
            )
        )
        if chat is None:
            raise ChatNotFoundError(chat_id)
        return chat

    def selected_standard_ids(self, chat: Chat) -> tuple[str, ...]:
        """Return indexed document ids that this chat may search."""

        indexed_ids = self._catalog.indexed_ids()
        if chat.document_scope == DocumentScope.ALL:
            return tuple(
                standard.id
                for standard in self._catalog.list_indexed()
                if standard.id in indexed_ids
            )
        return tuple(
            link.standard_id
            for link in chat.document_links
            if link.standard_id in indexed_ids
        )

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
            self.selected_standard_ids(chat),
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
        chat.title = self._clean_title(title)
        chat.updated_at = datetime.now(UTC)
        try:
            self._session.commit()
        except Exception:
            self._session.rollback()
            raise
        self._session.refresh(chat)
        return chat

    def update_settings(
        self,
        chat_id: str,
        title: str,
        description: str | None,
        document_scope: str,
        standard_ids: Sequence[str] | None = None,
        applied_collection_id: str | None = None,
    ) -> Chat:
        """Replace title, description, and document selection."""

        chat = self.get(chat_id)
        cleaned_title = self._clean_title(title)
        cleaned_description = (description or "").strip() or None
        indexed = {
            standard.id: standard
            for standard in self._catalog.list_indexed()
        }
        scope = document_scope.strip()
        if scope not in {DocumentScope.ALL, DocumentScope.SELECTED}:
            raise SettingsValidationError(
                "Document scope must be all or selected."
            )
        selected_ids = tuple(dict.fromkeys(standard_ids or ()))
        if scope == DocumentScope.SELECTED:
            if not selected_ids:
                raise SettingsValidationError(
                    "At least one document must be selected."
                )
            unknown = [
                identifier
                for identifier in selected_ids
                if identifier not in indexed
            ]
            if unknown:
                raise SettingsValidationError(
                    "Selected documents must have a vector index."
                )
            if indexed and set(selected_ids) == set(indexed):
                scope = DocumentScope.ALL
                selected_ids = ()
        elif (
            indexed
            and selected_ids
            and set(selected_ids) != set(indexed)
        ):
            scope = DocumentScope.SELECTED
            unknown = [
                identifier
                for identifier in selected_ids
                if identifier not in indexed
            ]
            if unknown:
                raise SettingsValidationError(
                    "Selected documents must have a vector index."
                )
        collection_id = self._resolved_collection_id(
            applied_collection_id,
            scope,
            selected_ids,
            frozenset(indexed),
        )
        chat.title = cleaned_title
        chat.description = cleaned_description
        chat.document_scope = scope
        chat.applied_collection_id = collection_id
        chat.document_links = [
            ChatDocument(standard_id=identifier)
            for identifier in selected_ids
        ]
        chat.updated_at = datetime.now(UTC)
        try:
            self._session.commit()
        except Exception:
            self._session.rollback()
            raise
        return self.get(chat_id)

    def detach_standard(self, standard_id: str) -> None:
        """Remove a deleted standard from chats and repair empty scopes."""

        links = list(
            self._session.scalars(
                select(ChatDocument).where(
                    ChatDocument.standard_id == standard_id
                )
            )
        )
        affected_ids = {link.chat_id for link in links}
        for link in links:
            self._session.delete(link)
        self._session.flush()
        remaining_indexed = self._catalog.indexed_ids() - {standard_id}
        for chat_id in affected_ids:
            chat = self.get(chat_id)
            leftover = [
                link.standard_id
                for link in chat.document_links
                if link.standard_id != standard_id
            ]
            if (
                chat.document_scope == DocumentScope.SELECTED
                and not leftover
                and remaining_indexed
            ):
                chat.document_scope = DocumentScope.ALL
                chat.document_links = []
                chat.applied_collection_id = None

    def delete(self, chat_id: str) -> None:
        """Delete a chat together with its messages."""

        chat = self.get(chat_id)
        self._session.delete(chat)
        try:
            self._session.commit()
        except Exception:
            self._session.rollback()
            raise

    def _clean_title(self, title: str) -> str:
        cleaned = " ".join(title.split())
        if not cleaned:
            raise TitleValidationError("Title cannot be empty.")
        if len(cleaned) > _STORED_TITLE_LIMIT:
            raise TitleValidationError(
                "Title cannot be longer than 255 characters."
            )
        return cleaned

    def _resolved_collection_id(
        self,
        applied_collection_id: str | None,
        scope: str,
        selected_ids: tuple[str, ...],
        indexed_ids: frozenset[str],
    ) -> str | None:
        if not applied_collection_id:
            return None
        collection = self._session.scalar(
            select(DocumentCollection)
            .where(DocumentCollection.id == applied_collection_id)
            .options(selectinload(DocumentCollection.items))
        )
        if collection is None:
            raise SettingsValidationError(
                "Applied collection was not found."
            )
        collection_ids = {
            item.standard_id
            for item in collection.items
            if item.standard_id in indexed_ids
        }
        if not collection_ids:
            return None
        current_ids = (
            set(indexed_ids)
            if scope == DocumentScope.ALL
            else set(selected_ids)
        )
        if current_ids != collection_ids:
            return None
        return collection.id
