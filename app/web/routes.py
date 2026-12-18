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
    Request,
    UploadFile,
)
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import get_settings
from app.db.models import Chat, IndexBuild, ProcessingStatus, Standard
from app.db.session import get_session
from app.services.chats import (
    ChatNotFoundError,
    ChatsService,
    QuestionValidationError,
    TitleValidationError,
)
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
