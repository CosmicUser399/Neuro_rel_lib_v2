"""Named document collections reused across conversations."""

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.models import (
    Chat,
    DocumentCollection,
    DocumentCollectionItem,
    Message,
    Standard,
)
from app.services.documents import DocumentCatalog, IndexedDocumentsService

_NAME_LIMIT = 255


class CollectionNotFoundError(LookupError):
    """A requested document collection does not exist."""


class CollectionValidationError(ValueError):
    """A collection name or document set is invalid."""


class LastCollectionNotFoundError(LookupError):
    """No named collection is available from the latest other chat."""


@dataclass(frozen=True, slots=True)
class CollectionSummary:
    """A saved collection with the count of still indexed documents."""

    id: str
    name: str
    document_count: int


@dataclass(frozen=True, slots=True)
class CollectionDetail:
    """A saved collection and its currently indexed documents."""

    id: str
    name: str
    documents: tuple[Standard, ...]

    @property
    def document_count(self) -> int:
        """Return how many indexed documents remain in the collection."""

        return len(self.documents)


class CollectionsService:
    """Create, list, and resolve reusable document collections."""

    def __init__(
        self,
        session: Session,
        catalog: DocumentCatalog | None = None,
    ) -> None:
        self._session = session
        self._catalog = catalog or IndexedDocumentsService(session)

    def create(
        self,
        name: str,
        standard_ids: Sequence[str],
    ) -> CollectionDetail:
        """Save a named snapshot of currently indexed documents."""

        cleaned = " ".join(name.split())
        if not cleaned:
            raise CollectionValidationError(
                "Collection name cannot be empty."
            )
        if len(cleaned) > _NAME_LIMIT:
            raise CollectionValidationError(
                "Collection name cannot be longer than 255 characters."
            )
        indexed = {
            standard.id: standard
            for standard in self._catalog.list_indexed()
        }
        unique_ids = tuple(dict.fromkeys(standard_ids))
        if not unique_ids:
            raise CollectionValidationError(
                "At least one document must be selected."
            )
        unknown = [
            identifier
            for identifier in unique_ids
            if identifier not in indexed
        ]
        if unknown:
            raise CollectionValidationError(
                "Collection contains documents without a vector index."
            )
        collection = DocumentCollection(name=cleaned)
        collection.items = [
            DocumentCollectionItem(standard_id=identifier)
            for identifier in unique_ids
        ]
        self._session.add(collection)
        self._session.commit()
        self._session.refresh(collection)
        return self.get(collection.id)

    def list(self) -> list[CollectionSummary]:
        """List collections from newest to oldest."""

        indexed_ids = self._catalog.indexed_ids()
        collections = self._session.scalars(
            select(DocumentCollection)
            .options(selectinload(DocumentCollection.items))
            .order_by(
                DocumentCollection.created_at.desc(),
                DocumentCollection.id,
            )
        )
        return [
            CollectionSummary(
                id=collection.id,
                name=collection.name,
                document_count=sum(
                    1
                    for item in collection.items
                    if item.standard_id in indexed_ids
                ),
            )
            for collection in collections
        ]

    def get(self, collection_id: str) -> CollectionDetail:
        """Return one collection and its still indexed documents."""

        collection = self._session.scalar(
            select(DocumentCollection)
            .where(DocumentCollection.id == collection_id)
            .options(selectinload(DocumentCollection.items))
        )
        if collection is None:
            raise CollectionNotFoundError(collection_id)
        indexed = {
            standard.id: standard
            for standard in self._catalog.list_indexed()
        }
        documents = tuple(
            indexed[item.standard_id]
            for item in collection.items
            if item.standard_id in indexed
        )
        return CollectionDetail(
            id=collection.id,
            name=collection.name,
            documents=documents,
        )

    def last_applied(self, chat_id: str) -> CollectionDetail:
        """Return the named collection from the latest other answered chat."""

        latest_chat_id = self._session.scalar(
            select(Message.chat_id)
            .where(
                Message.role == "assistant",
                Message.chat_id != chat_id,
            )
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(1)
        )
        if latest_chat_id is None:
            raise LastCollectionNotFoundError(chat_id)
        chat = self._session.get(Chat, latest_chat_id)
        if chat is None or chat.applied_collection_id is None:
            raise LastCollectionNotFoundError(chat_id)
        try:
            detail = self.get(chat.applied_collection_id)
        except CollectionNotFoundError as error:
            raise LastCollectionNotFoundError(chat_id) from error
        if not detail.documents:
            raise LastCollectionNotFoundError(chat_id)
        return detail
