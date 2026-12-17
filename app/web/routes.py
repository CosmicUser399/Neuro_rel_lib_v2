"""Jinja2 and HTMX routes for the browser interface."""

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
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Chat, Standard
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


def _standards(session: Session) -> list[Standard]:
    return list(
        session.scalars(
            select(Standard).order_by(Standard.created_at.desc())
        )
    )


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
        {"standards": _standards(session)},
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
        {"standards": _standards(session)},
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
            "standards": _standards(session),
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
            "standards": _standards(session),
            "notice": message,
            "notice_level": level,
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
