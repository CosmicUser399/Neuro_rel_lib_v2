"""Jinja2 and HTMX routes for the browser interface."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
)
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import get_settings
from app.db.models import (
    Chat,
    DocumentScope,
    IndexBuild,
    ProcessingStatus,
    Standard,
)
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
templates = Jinja2Templates(
    directory=Path(__file__).parent.parent / "templates"
)
DatabaseSession = Annotated[Session, Depends(get_session)]


def _require_chat(session: Session, chat_id: str) -> Chat:
    """Return one chat or respond with HTTP 404."""

    try:
        return ChatsService(session).get(chat_id)
    except ChatNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Chat not found.",
        ) from error


def _title_message(error: TitleValidationError) -> str:
    """Translate a title validation error for the page."""

    if str(error) == "Title cannot be empty.":
        return "Название не может быть пустым."
    return "Название не длиннее 255 символов."


def _catalog(session: Session) -> IndexedDocumentsService:
    """Return the indexed-document lookup for the current settings."""

    return IndexedDocumentsService(session, get_settings())


def _chats(session: Session) -> ChatsService:
    """Return a chat service bound to the indexed-document catalog."""

    return ChatsService(session, catalog=_catalog(session))


def _collections(session: Session) -> CollectionsService:
    """Return a collection service bound to the indexed catalog."""

    return CollectionsService(session, catalog=_catalog(session))


def _form_ids(value: list[str] | str | None) -> list[str]:
    """Normalize a repeated form field to a list of identifiers."""

    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    return [item for item in value if item]


def _settings_message(error: Exception) -> str:
    """Translate a settings or title error for the dialog."""

    text = str(error)
    mapping = {
        "Title cannot be empty.": "Название не может быть пустым.",
        "Title cannot be longer than 255 characters.": (
            "Название не длиннее 255 символов."
        ),
        "At least one document must be selected.": (
            "Нужно выбрать хотя бы один документ."
        ),
        "Selected documents must have a vector index.": (
            "Можно выбрать только документы с векторным индексом."
        ),
        "Document scope must be all or selected.": (
            "Некорректный режим выбора документов."
        ),
        "Applied collection was not found.": (
            "Выбранная подборка не найдена."
        ),
        "Collection name cannot be empty.": (
            "Название подборки не может быть пустым."
        ),
        "Collection name cannot be longer than 255 characters.": (
            "Название подборки не длиннее 255 символов."
        ),
        "Collection contains documents without a vector index.": (
            "Подборка может содержать только документы "
            "с векторным индексом."
        ),
    }
    return mapping.get(text, text)


def _settings_context(
    session: Session,
    chat: Chat,
    *,
    title_value: str | None = None,
    description_value: str | None = None,
    document_scope: str | None = None,
    selected_ids: list[str] | None = None,
    applied_collection_id: str | None = None,
    error_message: str | None = None,
) -> dict[str, object]:
    """Build the settings dialog context for one chat."""

    documents = _catalog(session).list_indexed()
    indexed_ids = {document.id for document in documents}
    if selected_ids is None:
        if chat.document_scope == DocumentScope.ALL:
            chosen = [document.id for document in documents]
        else:
            chosen = [
                link.standard_id
                for link in chat.document_links
                if link.standard_id in indexed_ids
            ]
    else:
        chosen = [
            identifier
            for identifier in selected_ids
            if identifier in indexed_ids
        ]
    scope = document_scope or chat.document_scope
    all_selected = bool(documents) and len(chosen) == len(documents)
    if all_selected:
        scope = DocumentScope.ALL
    return {
        "chat": chat,
        "documents": documents,
        "selected_ids": chosen,
        "selected_count": len(chosen),
        "all_selected": all_selected,
        "document_scope": scope,
        "applied_collection_id": (
            applied_collection_id
            if applied_collection_id is not None
            else chat.applied_collection_id
        ),
        "title_value": chat.title if title_value is None else title_value,
        "description_value": (
            chat.description or ""
            if description_value is None
            else description_value
        ),
        "error_message": error_message,
    }


@dataclass(frozen=True, slots=True)
class _StandardRow:
    """Load and index badges shown for one standard."""

    id: str
    name: str
    source_filename: str
    error_message: str | None
    load_status: str
    load_state: str
    index_status: str
    index_state: str
    is_processing: bool


_LOAD_LABELS: dict[str, tuple[str, str]] = {
    ProcessingStatus.UPLOADED: ("ok", "Загружен"),
    ProcessingStatus.PROCESSING: ("progress", "Обрабатывается"),
    ProcessingStatus.READY: ("ok", "Загружен"),
    ProcessingStatus.FAILED: ("error", "Ошибка"),
    ProcessingStatus.STALE: ("ok", "Загружен"),
}

_INDEX_LABELS: dict[str, tuple[str, str]] = {
    ProcessingStatus.PROCESSING: ("progress", "Индексируется"),
    ProcessingStatus.READY: ("ok", "Проиндексирован"),
    ProcessingStatus.FAILED: ("error", "Ошибка"),
    ProcessingStatus.STALE: ("stale", "Устарел"),
}


def _standards(session: Session) -> list[Standard]:
    return list(
        session.scalars(
            select(Standard)
            .options(selectinload(Standard.index_builds))
            .order_by(Standard.created_at.desc())
        )
    )


def _latest_build(standard: Standard) -> IndexBuild | None:
    """Return the newest index build for a standard."""

    builds = list(standard.index_builds)
    if not builds:
        return None
    return max(builds, key=lambda item: (item.created_at, item.id))


def _load_view(
    standard: Standard,
    build: IndexBuild | None,
) -> tuple[str, str]:
    """Return the document load badge, apart from indexing."""

    status = standard.status
    covered_by_index = build is not None and (
        (
            status == ProcessingStatus.PROCESSING
            and build.status == ProcessingStatus.PROCESSING
        )
        or (
            status == ProcessingStatus.FAILED
            and build.status == ProcessingStatus.FAILED
        )
        or status == ProcessingStatus.STALE
    )
    if covered_by_index:
        return "ok", "Загружен"
    return _LOAD_LABELS.get(status, ("idle", status))


def _index_view(build: IndexBuild | None) -> tuple[str, str]:
    """Return the static index badge for the latest build."""

    if build is None:
        return "idle", "Не индексирован"
    return _INDEX_LABELS.get(build.status, ("idle", build.status))


def _standard_row(standard: Standard) -> _StandardRow:
    """Map one standard to the two statuses shown in the table."""

    build = _latest_build(standard)
    load_state, load_status = _load_view(standard, build)
    index_state, index_status = _index_view(build)
    return _StandardRow(
        id=standard.id,
        name=standard.name,
        source_filename=standard.source_filename,
        error_message=standard.error_message,
        load_status=load_status,
        load_state=load_state,
        index_status=index_status,
        index_state=index_state,
        is_processing=load_state == "progress" or index_state == "progress",
    )


def _standards_state(rows: list[_StandardRow]) -> str:
    """Return a fingerprint of the visible standard rows."""

    payload = "\n".join(
        "\t".join(
            (
                row.id,
                row.name,
                row.source_filename,
                row.load_status,
                row.index_status,
                row.error_message or "",
            )
        )
        for row in rows
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _workspace(session: Session) -> dict[str, object]:
    """Return the standards shown by the polling table."""

    rows = [_standard_row(item) for item in _standards(session)]
    return {
        "standards": rows,
        "standards_state": _standards_state(rows),
    }


@router.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    """Redirect the browser root to the standards workspace."""

    return RedirectResponse("/standards", status_code=303)


@router.get("/standards", response_class=HTMLResponse)
def standards_page(
    request: Request,
    session: DatabaseSession,
) -> Response:
    """Render uploaded standards and their processing state."""

    return templates.TemplateResponse(
        request,
        "standards.html",
        _workspace(session),
    )


@router.get("/standards/table", response_class=HTMLResponse)
def standards_table(
    request: Request,
    session: DatabaseSession,
) -> Response:
    """Render the polling fragment for standards."""

    return templates.TemplateResponse(
        request,
        "partials/standards_table.html",
        _workspace(session),
    )


@router.post("/standards/upload", response_class=HTMLResponse)
async def upload_standard(
    request: Request,
    session: DatabaseSession,
    document: Annotated[UploadFile, File()],
) -> Response:
    """Upload and prepare one standard from the browser."""

    settings = get_settings()
    content = await document.read(settings.max_upload_bytes + 1)
    try:
        standard = StandardsService(session, settings).upload_and_prepare(
            document.filename or "",
            content,
            document.content_type,
        )
        message = f"Стандарт «{standard.name}» загружен."
        level = "success"
    except DuplicateStandardError as error:
        message = (
            "Этот документ уже загружен "
            f"(идентификатор {error.standard_id})."
        )
        level = "warning"
    except (UploadValidationError, IngestionFailedError) as error:
        message = str(error)
        level = "error"
    return templates.TemplateResponse(
        request,
        "partials/standards_workspace.html",
        {
            **_workspace(session),
            "notice": message,
            "notice_level": level,
        },
    )


@router.post(
    "/standards/{standard_id}/index",
    response_class=HTMLResponse,
)
def index_standard(
    request: Request,
    standard_id: str,
    session: DatabaseSession,
    action: Annotated[str, Form()] = "build",
) -> Response:
    """Build, confirm replacement, or cancel an index request."""

    if action not in {"build", "overwrite", "cancel"}:
        raise HTTPException(status_code=400, detail="Invalid index action.")
    try:
        result = IndexingService(session).request_build(
            standard_id,
            overwrite=action == "overwrite",
            cancel=action == "cancel",
        )
        if result.status == BuildDisposition.CONFIRMATION_REQUIRED:
            return templates.TemplateResponse(
                request,
                "partials/index_confirmation.html",
                {"standard_id": standard_id},
            )
        messages = {
            BuildDisposition.BUILT: "Индекс успешно построен.",
            BuildDisposition.CANCELLED: "Переиндексация отменена.",
        }
        message = messages[result.status]
        level = "success"
    except StandardNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Standard not found.",
        ) from error
    except IndexBuildFailedError as error:
        message = str(error)
        level = "error"
    return templates.TemplateResponse(
        request,
        "partials/standards_workspace.html",
        {
            **_workspace(session),
            "notice": message,
            "notice_level": level,
        },
    )


@router.post(
    "/standards/{standard_id}/delete",
    response_class=HTMLResponse,
)
def delete_standard(
    request: Request,
    standard_id: str,
    session: DatabaseSession,
) -> Response:
    """Delete one standard and refresh the workspace."""

    try:
        name = StandardsService(session, get_settings()).delete(
            standard_id,
        )
    except StandardNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Standard not found.",
        ) from error
    return templates.TemplateResponse(
        request,
        "partials/standards_workspace.html",
        {
            **_workspace(session),
            "notice": f"Стандарт «{name}» удалён.",
            "notice_level": "success",
        },
    )


@router.get("/chats", response_class=HTMLResponse)
def chats_page(
    request: Request,
    session: DatabaseSession,
) -> Response:
    """Render conversation history."""

    return templates.TemplateResponse(
        request,
        "chats.html",
        {"chats": ChatsService(session).list()},
    )


@router.post("/chats")
def create_chat(session: DatabaseSession) -> Response:
    """Create a chat and direct HTMX to its page."""

    chat = ChatsService(session).create()
    response = Response(status_code=204)
    response.headers["HX-Redirect"] = f"/chats/{chat.id}"
    return response


@router.get("/chats/{chat_id}", response_class=HTMLResponse)
def chat_page(
    request: Request,
    chat_id: str,
    session: DatabaseSession,
) -> Response:
    """Render one conversation."""

    return templates.TemplateResponse(
        request,
        "chat.html",
        {"chat": _require_chat(session, chat_id)},
    )


@router.get("/chats/{chat_id}/settings", response_class=HTMLResponse)
def chat_settings_form(
    request: Request,
    chat_id: str,
    session: DatabaseSession,
) -> Response:
    """Render the settings dialog for one conversation."""

    chat = _require_chat(session, chat_id)
    return templates.TemplateResponse(
        request,
        "partials/chat_settings.html",
        _settings_context(session, chat),
    )


@router.post("/chats/{chat_id}/settings", response_class=HTMLResponse)
def save_chat_settings(
    request: Request,
    chat_id: str,
    session: DatabaseSession,
    title: Annotated[str, Form()],
    description: Annotated[str, Form()] = "",
    document_scope: Annotated[str, Form()] = DocumentScope.ALL,
    applied_collection_id: Annotated[str, Form()] = "",
    standard_ids: Annotated[list[str] | None, Form()] = None,
) -> Response:
    """Save conversation settings and refresh the page header."""

    service = _chats(session)
    chosen = _form_ids(standard_ids)
    collection_id = applied_collection_id.strip() or None
    try:
        chat = service.update_settings(
            chat_id,
            title,
            description,
            document_scope,
            chosen,
            collection_id,
        )
    except ChatNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Chat not found.",
        ) from error
    except (TitleValidationError, SettingsValidationError) as error:
        chat = _require_chat(session, chat_id)
        return templates.TemplateResponse(
            request,
            "partials/chat_settings.html",
            _settings_context(
                session,
                chat,
                title_value=title,
                description_value=description,
                document_scope=document_scope,
                selected_ids=chosen,
                applied_collection_id=collection_id or "",
                error_message=_settings_message(error),
            ),
        )
    response = templates.TemplateResponse(
        request,
        "partials/chat_header.html",
        {"chat": chat},
    )
    response.headers["HX-Retarget"] = "#chat-header"
    response.headers["HX-Reswap"] = "outerHTML"
    return response


@router.get(
    "/chats/{chat_id}/collections/new",
    response_class=HTMLResponse,
)
def new_collection_form(
    request: Request,
    chat_id: str,
    session: DatabaseSession,
    standard_ids: Annotated[list[str] | None, Query()] = None,
) -> Response:
    """Render the form that names a new document collection."""

    chat = _require_chat(session, chat_id)
    chosen = _form_ids(standard_ids)
    return templates.TemplateResponse(
        request,
        "partials/collection_save.html",
        {
            "chat": chat,
            "selected_ids": chosen,
            "selected_count": len(chosen),
            "name_value": "",
        },
    )


@router.post(
    "/chats/{chat_id}/collections",
    response_class=HTMLResponse,
)
def save_collection(
    request: Request,
    chat_id: str,
    session: DatabaseSession,
    name: Annotated[str, Form()],
    standard_ids: Annotated[list[str] | None, Form()] = None,
) -> Response:
    """Persist a named collection from the current draft selection."""

    chat = _require_chat(session, chat_id)
    chosen = _form_ids(standard_ids)
    try:
        collection = _collections(session).create(name, chosen)
    except CollectionValidationError as error:
        return templates.TemplateResponse(
            request,
            "partials/collection_save.html",
            {
                "chat": chat,
                "selected_ids": chosen,
                "selected_count": len(chosen),
                "name_value": name,
                "error_message": _settings_message(error),
            },
        )
    return templates.TemplateResponse(
        request,
        "partials/collection_saved.html",
        {"collection": collection},
    )


@router.get("/chats/{chat_id}/collections", response_class=HTMLResponse)
def list_collections(
    request: Request,
    chat_id: str,
    session: DatabaseSession,
) -> Response:
    """Render saved collections for the settings dialog."""

    _require_chat(session, chat_id)
    return templates.TemplateResponse(
        request,
        "partials/collection_list.html",
        {"collections": _collections(session).list()},
    )


@router.get(
    "/chats/{chat_id}/collections/{collection_id}",
    response_class=HTMLResponse,
)
def collection_detail(
    request: Request,
    chat_id: str,
    collection_id: str,
    session: DatabaseSession,
) -> Response:
    """Render documents that belong to one saved collection."""

    _require_chat(session, chat_id)
    try:
        collection = _collections(session).get(collection_id)
    except CollectionNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Collection not found.",
        ) from error
    return templates.TemplateResponse(
        request,
        "partials/collection_detail.html",
        {"collection": collection},
    )


@router.get("/chats/{chat_id}/last-collection")
def last_collection(
    chat_id: str,
    session: DatabaseSession,
) -> JSONResponse:
    """Return the named collection from the latest other answered chat."""

    _require_chat(session, chat_id)
    try:
        collection = _collections(session).last_applied(chat_id)
    except LastCollectionNotFoundError:
        return JSONResponse(
            {
                "detail": (
                    "Последняя подборка недоступна: в предыдущем "
                    "диалоге нет применённой именованной подборки."
                )
            },
            status_code=404,
        )
    return JSONResponse(
        {
            "id": collection.id,
            "name": collection.name,
            "standard_ids": [
                document.id for document in collection.documents
            ],
            "document_count": collection.document_count,
        }
    )


@router.post(
    "/chats/{chat_id}/messages",
    response_class=HTMLResponse,
)
def ask_chat(
    request: Request,
    chat_id: str,
    session: DatabaseSession,
    question: Annotated[str, Form()],
) -> Response:
    """Answer a question and render the updated message stream."""

    service = ChatsService(session)
    try:
        service.ask(chat_id, question)
        chat = service.get(chat_id)
        error_message = None
    except (QuestionValidationError, ValueError) as error:
        chat = service.get(chat_id)
        error_message = str(error)
    except ChatNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Chat not found.",
        ) from error
    return templates.TemplateResponse(
        request,
        "partials/messages.html",
        {"chat": chat, "error_message": error_message},
    )


@router.get("/chats/{chat_id}/card", response_class=HTMLResponse)
def chat_card(
    request: Request,
    chat_id: str,
    session: DatabaseSession,
) -> Response:
    """Render one history card."""

    return templates.TemplateResponse(
        request,
        "partials/chat_card.html",
        {"chat": _require_chat(session, chat_id)},
    )


@router.get("/chats/{chat_id}/rename", response_class=HTMLResponse)
def chat_rename_form(
    request: Request,
    chat_id: str,
    session: DatabaseSession,
) -> Response:
    """Render the inline title editor for one chat."""

    chat = _require_chat(session, chat_id)
    return templates.TemplateResponse(
        request,
        "partials/chat_rename.html",
        {"chat": chat, "title_value": chat.title},
    )


@router.post(
    "/chats/{chat_id}/title",
    response_class=HTMLResponse,
)
def rename_chat(
    request: Request,
    chat_id: str,
    session: DatabaseSession,
    title: Annotated[str, Form()],
) -> Response:
    """Replace a chat title and render its history card."""

    service = ChatsService(session)
    try:
        chat = service.rename(chat_id, title)
    except TitleValidationError as error:
        chat = _require_chat(session, chat_id)
        return templates.TemplateResponse(
            request,
            "partials/chat_rename.html",
            {
                "chat": chat,
                "title_value": title,
                "error_message": _title_message(error),
            },
        )
    except ChatNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Chat not found.",
        ) from error
    return templates.TemplateResponse(
        request,
        "partials/chat_card.html",
        {"chat": chat},
    )


@router.get("/chats/{chat_id}/delete", response_class=HTMLResponse)
def chat_delete_form(
    request: Request,
    chat_id: str,
    session: DatabaseSession,
) -> Response:
    """Render confirmation before deleting one chat."""

    return templates.TemplateResponse(
        request,
        "partials/chat_delete.html",
        {"chat": _require_chat(session, chat_id)},
    )


@router.post(
    "/chats/{chat_id}/delete",
    response_class=HTMLResponse,
)
def delete_chat(
    request: Request,
    chat_id: str,
    session: DatabaseSession,
) -> Response:
    """Delete a chat and render the updated history."""

    try:
        ChatsService(session).delete(chat_id)
    except ChatNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Chat not found.",
        ) from error
    return templates.TemplateResponse(
        request,
        "partials/chat_list.html",
        {"chats": ChatsService(session).list()},
    )
