"""Foundational service routes."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.session import get_session

router = APIRouter()
DatabaseSession = Annotated[Session, Depends(get_session)]


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["ok"]


@router.get("/health", response_model=HealthResponse)
def health(session: DatabaseSession) -> HealthResponse:
    """Check that the application and database are available."""

    session.execute(text("SELECT 1"))
    return HealthResponse(status="ok")
