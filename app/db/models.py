"""Persistence models for standards, indexes, and conversations."""

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_id() -> str:
    return str(uuid4())


class ProcessingStatus(StrEnum):
    """Lifecycle states shared by documents and index builds."""

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"
    STALE = "stale"


class DocumentScope(StrEnum):
    """Whether a chat searches the whole indexed corpus or a subset."""

    ALL = "all"
    SELECTED = "selected"


class Standard(Base):
    """An uploaded engineering standard."""

    __tablename__ = "standards"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=_new_id,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        unique=True,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        default=ProcessingStatus.UPLOADED,
        nullable=False,
        index=True,
    )
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        onupdate=_utc_now,
        nullable=False,
    )

    index_builds: Mapped[list["IndexBuild"]] = relationship(
        back_populates="standard",
        cascade="all, delete-orphan",
    )
    citations: Mapped[list["Citation"]] = relationship(
        back_populates="standard",
    )
    chat_links: Mapped[list["ChatDocument"]] = relationship(
        back_populates="standard",
        cascade="all, delete-orphan",
    )
    collection_links: Mapped[list["DocumentCollectionItem"]] = relationship(
        back_populates="standard",
        cascade="all, delete-orphan",
    )


class IndexBuild(Base):
    """A versioned index build for one standard."""

    __tablename__ = "index_builds"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=_new_id,
    )
    standard_id: Mapped[str] = mapped_column(
        ForeignKey("standards.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        default=ProcessingStatus.PROCESSING,
        nullable=False,
        index=True,
    )
    source_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    manifest_path: Mapped[str | None] = mapped_column(String(500))
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
    )

    standard: Mapped[Standard] = relationship(
        back_populates="index_builds",
    )


class DocumentCollection(Base):
    """A named reusable set of indexed documents."""

    __tablename__ = "document_collections"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=_new_id,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        nullable=False,
    )

    items: Mapped[list["DocumentCollectionItem"]] = relationship(
        back_populates="collection",
        cascade="all, delete-orphan",
    )


class DocumentCollectionItem(Base):
    """One document stored in a named collection."""

    __tablename__ = "document_collection_items"

    collection_id: Mapped[str] = mapped_column(
        ForeignKey("document_collections.id", ondelete="CASCADE"),
        primary_key=True,
    )
    standard_id: Mapped[str] = mapped_column(
        ForeignKey("standards.id", ondelete="CASCADE"),
        primary_key=True,
    )

    collection: Mapped[DocumentCollection] = relationship(
        back_populates="items",
    )
    standard: Mapped[Standard] = relationship(
        back_populates="collection_links",
    )


class Chat(Base):
    """A persisted conversation."""

    __tablename__ = "chats"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=_new_id,
    )
    title: Mapped[str] = mapped_column(
        String(255),
        default="New chat",
        nullable=False,
    )
    description: Mapped[str | None] = mapped_column(Text)
    summary: Mapped[str | None] = mapped_column(Text)
    document_scope: Mapped[str] = mapped_column(
        String(20),
        default=DocumentScope.ALL,
        nullable=False,
    )
    applied_collection_id: Mapped[str | None] = mapped_column(
        ForeignKey(
            "document_collections.id",
            ondelete="SET NULL",
        ),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        onupdate=_utc_now,
        nullable=False,
    )

    messages: Mapped[list["Message"]] = relationship(
        back_populates="chat",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )
    document_links: Mapped[list["ChatDocument"]] = relationship(
        back_populates="chat",
        cascade="all, delete-orphan",
    )
    applied_collection: Mapped[DocumentCollection | None] = relationship()


class ChatDocument(Base):
    """One document explicitly selected for a chat."""

    __tablename__ = "chat_documents"

    chat_id: Mapped[str] = mapped_column(
        ForeignKey("chats.id", ondelete="CASCADE"),
        primary_key=True,
    )
    standard_id: Mapped[str] = mapped_column(
        ForeignKey("standards.id", ondelete="CASCADE"),
        primary_key=True,
    )

    chat: Mapped[Chat] = relationship(back_populates="document_links")
    standard: Mapped[Standard] = relationship(back_populates="chat_links")


class Message(Base):
    """A user or assistant message in a chat."""

    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=_new_id,
    )
    chat_id: Mapped[str] = mapped_column(
        ForeignKey("chats.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    search_trace: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        nullable=False,
    )

    chat: Mapped[Chat] = relationship(back_populates="messages")
    citations: Mapped[list["Citation"]] = relationship(
        back_populates="message",
        cascade="all, delete-orphan",
        order_by="Citation.position",
    )


class Citation(Base):
    """A source reference attached to an assistant message."""

    __tablename__ = "citations"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=_new_id,
    )
    message_id: Mapped[str] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    standard_id: Mapped[str] = mapped_column(
        ForeignKey("standards.id"),
        nullable=False,
        index=True,
    )
    chunk_id: Mapped[str] = mapped_column(String(128), nullable=False)
    section: Mapped[str | None] = mapped_column(String(500))
    clause: Mapped[str | None] = mapped_column(String(255))
    excerpt: Mapped[str | None] = mapped_column(Text)
    position: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    message: Mapped[Message] = relationship(back_populates="citations")
    standard: Mapped[Standard] = relationship(
        back_populates="citations",
    )
