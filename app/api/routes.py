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
