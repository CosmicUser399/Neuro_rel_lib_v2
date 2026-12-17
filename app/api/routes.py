"""Health and engineering-standard ingestion routes."""

from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Standard
from app.db.session import get_session
from app.services.standards import (
    DuplicateStandardError,
    IngestionFailedError,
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
