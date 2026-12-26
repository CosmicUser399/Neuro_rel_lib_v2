"""Health and engineering-standard ingestion routes."""

from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Chat, Message, Standard
from app.db.session import get_session
from app.services.chats import (
    ChatNotFoundError,
    ChatsService,
    QuestionValidationError,
    SettingsValidationError,
    TitleValidationError,
)
from app.services.collections import (
    CollectionNotFoundError,
    CollectionsService,
    CollectionValidationError,
    LastCollectionNotFoundError,
)
from app.services.documents import IndexedDocumentsService
from app.services.indexing import (
    BuildDisposition,
    IndexBuildFailedError,
    IndexingService,
)
from app.services.standards import (
    DuplicateStandardError,
    IngestionFailedError,
    StandardNotFoundError,
    StandardsService,
    UploadValidationError,
)

router = APIRouter()
DatabaseSession = Annotated[Session, Depends(get_session)]


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["ok"]


class StandardResponse(BaseModel):
    """Public state of an uploaded standard."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    source_filename: str
    sha256: str
    status: str
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class IndexBuildRequest(BaseModel):
    """Explicit action for creating or replacing an index."""

    action: Literal["build", "overwrite", "cancel"] = "build"


class IndexBuildResponse(BaseModel):
    """Result of an index build decision."""

    status: BuildDisposition
    standard_id: str
    build_id: str | None = None
    manifest_path: str | None = None


class CitationResponse(BaseModel):
    """Public source reference for an assistant message."""

    model_config = ConfigDict(from_attributes=True)

    standard_id: str
    chunk_id: str
    section: str | None
    clause: str | None
    excerpt: str | None
    position: int


class MessageResponse(BaseModel):
    """One persisted chat message."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    role: str
    content: str
    citations: list[CitationResponse]
    created_at: datetime


class ChatSummaryResponse(BaseModel):
    """Summary of a persisted conversation."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    description: str | None = None
    document_scope: str = "all"
    applied_collection_id: str | None = None
    created_at: datetime
    updated_at: datetime


class ChatResponse(ChatSummaryResponse):
    """Conversation with its ordered messages."""

    standard_ids: list[str]
    messages: list[MessageResponse]


class CreateChatRequest(BaseModel):
    """Optional title for a new conversation."""

    title: str | None = None


class AskRequest(BaseModel):
    """Question submitted to a conversation."""

    question: str


class UpdateChatRequest(BaseModel):
    """Replacement title and optional conversation settings."""

    title: str | None = None
    description: str | None = None
    document_scope: Literal["all", "selected"] | None = None
    standard_ids: list[str] | None = None
    applied_collection_id: str | None = None


class IndexedDocumentResponse(BaseModel):
    """A standard that currently has a vector index."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    created_at: datetime


class CollectionSummaryResponse(BaseModel):
    """A saved collection and its available document count."""

    id: str
    name: str
    document_count: int


class CollectionDetailResponse(BaseModel):
    """A saved collection and its currently indexed documents."""

    id: str
    name: str
    document_count: int
    documents: list[IndexedDocumentResponse]


class CreateCollectionRequest(BaseModel):
    """Name and document snapshot for a new collection."""

    name: str
    standard_ids: list[str]


@router.get("/health", response_model=HealthResponse)
def health(session: DatabaseSession) -> HealthResponse:
    """Check that the application and database are available."""

    session.execute(text("SELECT 1"))
    return HealthResponse(status="ok")


@router.get("/standards", response_model=list[StandardResponse])
def list_standards(session: DatabaseSession) -> list[Standard]:
    """List standards from newest to oldest."""

    return list(
        session.scalars(
            select(Standard).order_by(Standard.created_at.desc())
        )
    )


@router.post(
    "/standards",
    response_model=StandardResponse,
    status_code=201,
)
async def upload_standard(
    session: DatabaseSession,
    document: Annotated[UploadFile, File()],
) -> Standard:
    """Validate, persist, parse, and prepare one Markdown standard."""

    settings = get_settings()
    content = await document.read(settings.max_upload_bytes + 1)
    service = StandardsService(session, settings)
    try:
        return service.upload_and_prepare(
            document.filename or "",
            content,
            document.content_type,
        )
    except UploadValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except DuplicateStandardError as error:
        raise HTTPException(
            status_code=409,
            detail={
                "message": str(error),
                "standard_id": error.standard_id,
            },
        ) from error
    except IngestionFailedError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post(
    "/standards/{standard_id}/index",
    response_model=IndexBuildResponse,
)
def build_standard_index(
    standard_id: str,
    request: IndexBuildRequest,
    session: DatabaseSession,
) -> IndexBuildResponse:
    """Build, explicitly replace, or cancel replacing an index."""

    service = IndexingService(session)
    try:
        result = service.request_build(
            standard_id,
            overwrite=request.action == "overwrite",
            cancel=request.action == "cancel",
        )
    except StandardNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Standard not found.",
        ) from error
    except IndexBuildFailedError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return IndexBuildResponse(
        status=result.status,
        standard_id=result.standard_id,
        build_id=result.build_id,
        manifest_path=result.manifest_path,
    )


@router.delete("/standards/{standard_id}", status_code=204)
def delete_standard(
    standard_id: str,
    session: DatabaseSession,
) -> None:
    """Delete a standard and its stored files."""

    try:
        StandardsService(session, get_settings()).delete(standard_id)
    except StandardNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Standard not found.",
        ) from error


def _catalog(session: Session) -> IndexedDocumentsService:
    """Return the indexed-document lookup for the current settings."""

    return IndexedDocumentsService(session, get_settings())


def _chats(session: Session) -> ChatsService:
    """Return a chat service bound to the indexed-document catalog."""

    return ChatsService(session, catalog=_catalog(session))


def _collections(session: Session) -> CollectionsService:
    """Return a collection service bound to the indexed catalog."""

    return CollectionsService(session, catalog=_catalog(session))


def _chat_detail(session: Session, chat: Chat) -> ChatResponse:
    """Build a conversation payload with the current document selection."""

    service = _chats(session)
    return ChatResponse(
        id=chat.id,
        title=chat.title,
        description=chat.description,
        document_scope=chat.document_scope,
        applied_collection_id=chat.applied_collection_id,
        created_at=chat.created_at,
        updated_at=chat.updated_at,
        standard_ids=list(service.selected_standard_ids(chat)),
        messages=[
            MessageResponse.model_validate(message)
            for message in chat.messages
        ],
    )


@router.get(
    "/documents/indexed",
    response_model=list[IndexedDocumentResponse],
)
def list_indexed_documents(
    session: DatabaseSession,
) -> list[Standard]:
    """List standards that currently have a vector index."""

    return _catalog(session).list_indexed()


@router.post(
    "/chats",
    response_model=ChatSummaryResponse,
    status_code=201,
)
def create_chat(
    request: CreateChatRequest,
    session: DatabaseSession,
) -> Chat:
    """Create an empty persisted conversation."""

    return _chats(session).create(request.title)


@router.get("/chats", response_model=list[ChatSummaryResponse])
def list_chats(session: DatabaseSession) -> list[Chat]:
    """List persisted conversations."""

    return _chats(session).list()


@router.get("/chats/{chat_id}", response_model=ChatResponse)
def get_chat(chat_id: str, session: DatabaseSession) -> ChatResponse:
    """Return one conversation and its messages."""

    try:
        chat = _chats(session).get(chat_id)
    except ChatNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Chat not found.",
        ) from error
    return _chat_detail(session, chat)


@router.post(
    "/chats/{chat_id}/messages",
    response_model=MessageResponse,
    status_code=201,
)
def ask_chat(
    chat_id: str,
    request: AskRequest,
    session: DatabaseSession,
) -> Message:
    """Answer and atomically persist one chat question."""

    try:
        return _chats(session).ask(chat_id, request.question)
    except ChatNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Chat not found.",
        ) from error
    except QuestionValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.patch("/chats/{chat_id}", response_model=ChatSummaryResponse)
def update_chat(
    chat_id: str,
    request: UpdateChatRequest,
    session: DatabaseSession,
) -> Chat:
    """Rename a conversation or replace its settings."""

    service = _chats(session)
    try:
        chat = service.get(chat_id)
        fields = request.model_fields_set
        settings_fields = {
            "description",
            "document_scope",
            "standard_ids",
            "applied_collection_id",
        }
        if fields & settings_fields:
            title = request.title if request.title is not None else chat.title
            description = (
                request.description
                if "description" in fields
                else chat.description
            )
            scope = request.document_scope or chat.document_scope
            if request.standard_ids is not None:
                standard_ids = request.standard_ids
            elif chat.document_scope == "selected":
                standard_ids = [
                    link.standard_id for link in chat.document_links
                ]
            else:
                standard_ids = list(service.selected_standard_ids(chat))
            collection_id = (
                request.applied_collection_id
                if "applied_collection_id" in fields
                else chat.applied_collection_id
            )
            return service.update_settings(
                chat_id,
                title,
                description,
                scope,
                standard_ids,
                collection_id,
            )
        if request.title is None:
            raise HTTPException(
                status_code=400,
                detail="Title cannot be empty.",
            )
        return service.rename(chat_id, request.title)
    except ChatNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Chat not found.",
        ) from error
    except TitleValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except SettingsValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get(
    "/chats/{chat_id}/last-collection",
    response_model=CollectionDetailResponse,
)
def last_chat_collection(
    chat_id: str,
    session: DatabaseSession,
) -> CollectionDetailResponse:
    """Return the named collection from the latest other answered chat."""

    try:
        _chats(session).get(chat_id)
        collection = _collections(session).last_applied(chat_id)
    except ChatNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Chat not found.",
        ) from error
    except LastCollectionNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Last collection is not available.",
        ) from error
    return CollectionDetailResponse(
        id=collection.id,
        name=collection.name,
        document_count=collection.document_count,
        documents=[
            IndexedDocumentResponse.model_validate(document)
            for document in collection.documents
        ],
    )


@router.get(
    "/document-collections",
    response_model=list[CollectionSummaryResponse],
)
def list_document_collections(
    session: DatabaseSession,
) -> list[CollectionSummaryResponse]:
    """List saved document collections."""

    return [
        CollectionSummaryResponse(
            id=item.id,
            name=item.name,
            document_count=item.document_count,
        )
        for item in _collections(session).list()
    ]


@router.post(
    "/document-collections",
    response_model=CollectionDetailResponse,
    status_code=201,
)
def create_document_collection(
    request: CreateCollectionRequest,
    session: DatabaseSession,
) -> CollectionDetailResponse:
    """Save a named document collection."""

    try:
        collection = _collections(session).create(
            request.name,
            request.standard_ids,
        )
    except CollectionValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return CollectionDetailResponse(
        id=collection.id,
        name=collection.name,
        document_count=collection.document_count,
        documents=[
            IndexedDocumentResponse.model_validate(document)
            for document in collection.documents
        ],
    )


@router.get(
    "/document-collections/{collection_id}",
    response_model=CollectionDetailResponse,
)
def get_document_collection(
    collection_id: str,
    session: DatabaseSession,
) -> CollectionDetailResponse:
    """Return one saved document collection."""

    try:
        collection = _collections(session).get(collection_id)
    except CollectionNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Collection not found.",
        ) from error
    return CollectionDetailResponse(
        id=collection.id,
        name=collection.name,
        document_count=collection.document_count,
        documents=[
            IndexedDocumentResponse.model_validate(document)
            for document in collection.documents
        ],
    )


@router.delete("/chats/{chat_id}", status_code=204)
def delete_chat(chat_id: str, session: DatabaseSession) -> None:
    """Delete a conversation and its messages."""

    try:
        _chats(session).delete(chat_id)
    except ChatNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Chat not found.",
        ) from error
