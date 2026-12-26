"""Lookup of standards that currently have a vector index."""

from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings, get_settings
from app.db.models import Standard
from app.services.indexing import IndexingService
from app.storage import LocalStorage


class DocumentCatalog(Protocol):
    """Indexed-document lookup used by chats and collections."""

    def list_indexed(self) -> list[Standard]:
        """Return standards that currently have a vector index."""

    def indexed_ids(self) -> frozenset[str]:
        """Return identifiers of standards that have a vector index."""


class IndexedDocumentsService:
    """List standards that currently have a vector index."""

    def __init__(
        self,
        session: Session,
        settings: Settings | None = None,
        storage: LocalStorage | None = None,
        indexing: IndexingService | None = None,
    ) -> None:
        self._session = session
        resolved = settings or get_settings()
        self._indexing = indexing or IndexingService(
            session,
            resolved,
            storage,
        )

    def list_indexed(self) -> list[Standard]:
        """Return indexed standards from newest upload to oldest."""

        standards = self._session.scalars(
            select(Standard)
            .options(selectinload(Standard.index_builds))
            .order_by(Standard.created_at.desc(), Standard.id)
        )
        return [
            standard
            for standard in standards
            if self._indexing.has_index(standard.id)
        ]

    def indexed_ids(self) -> frozenset[str]:
        """Return identifiers of currently indexed standards."""

        return frozenset(
            standard.id for standard in self.list_indexed()
        )
