"""Safe upload and preparation of engineering standards."""

import hashlib
import shutil
from pathlib import Path
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import ProcessingStatus, Standard
from app.graphs.ingestion import (
    DocumentLoader,
    IngestionArtifacts,
    MarkdownDocumentLoader,
    MetadataEnricher,
    build_artifacts,
)
from app.services.metadata_enrichment import OpenAIMetadataEnricher
from app.storage import LocalStorage

_MARKDOWN_MEDIA_TYPES = frozenset(
    {
        "application/octet-stream",
        "text/markdown",
        "text/plain",
        "text/x-markdown",
    }
)


class UploadValidationError(ValueError):
    """An uploaded file does not satisfy the input contract."""


class DuplicateStandardError(ValueError):
    """The same source content is already registered."""

    def __init__(self, standard_id: str) -> None:
        super().__init__("A standard with the same content already exists.")
        self.standard_id = standard_id


class StandardNotFoundError(LookupError):
    """A requested standard does not exist."""


class IngestionFailedError(RuntimeError):
    """Preparation failed after the source was accepted."""


class StandardsService:
    """Validate, persist, and prepare uploaded standards."""

    def __init__(
        self,
        session: Session,
        settings: Settings | None = None,
        storage: LocalStorage | None = None,
        loader: DocumentLoader | None = None,
        enricher: MetadataEnricher | None = None,
    ) -> None:
        self._session = session
        self._settings = settings or get_settings()
        self._storage = storage or LocalStorage(self._settings)
        self._loader = loader or MarkdownDocumentLoader()
        self._enricher: MetadataEnricher | None
        if enricher is not None:
            self._enricher = enricher
        elif self._settings.openai_api_key:
            self._enricher = OpenAIMetadataEnricher(
                self._settings.openai_api_key,
                self._settings.metadata_model,
            )
        else:
            self._enricher = None

    def upload(
        self,
        filename: str,
        content: bytes,
        content_type: str | None = None,
    ) -> Standard:
        """Validate and atomically register one Markdown source."""

        safe_name = self._validate_upload(
            filename,
            content,
            content_type,
        )
        digest = hashlib.sha256(content).hexdigest()
        existing = self._session.scalar(
            select(Standard).where(Standard.sha256 == digest)
        )
        if existing is not None:
            raise DuplicateStandardError(existing.id)

        standard = Standard(
            id=str(uuid4()),
            name=Path(safe_name).stem,
            source_filename=safe_name,
            sha256=digest,
            status=ProcessingStatus.UPLOADED,
        )
        standard_directory = self._storage.standard_dir(
            "documents",
            standard.id,
        )
        try:
            self._storage.write_source(
                standard.id,
                safe_name,
                content,
            )
            self._session.add(standard)
            self._session.commit()
        except IntegrityError as error:
            self._session.rollback()
            shutil.rmtree(standard_directory, ignore_errors=True)
            duplicate = self._session.scalar(
                select(Standard).where(Standard.sha256 == digest)
            )
            if duplicate is not None:
                raise DuplicateStandardError(duplicate.id) from error
            raise
        except BaseException:
            self._session.rollback()
            shutil.rmtree(standard_directory, ignore_errors=True)
            raise
        return standard

    def prepare(self, standard_id: str) -> IngestionArtifacts:
        """Generate keyword and contents artifacts for one source."""

        standard = self._session.get(Standard, standard_id)
        if standard is None:
            raise StandardNotFoundError(standard_id)
        standard.status = ProcessingStatus.PROCESSING
        standard.error_message = None
        self._session.commit()
        try:
            source = self._source_path(standard).read_text(
                encoding="utf-8-sig"
            )
            document = self._loader.load(source)
            artifacts = build_artifacts(document, self._enricher)
            base_name = Path(standard.source_filename).stem
            keywords_name = f"{base_name}_keywords.txt"
            contents_name = f"{base_name}_contents.txt"
            self._storage.write_artifact(
                standard.id,
                keywords_name,
                artifacts.keywords,
            )
            self._storage.write_artifact(
                standard.id,
                contents_name,
                artifacts.contents,
            )
            standard.status = ProcessingStatus.READY
            self._session.commit()
            return artifacts
        except Exception as error:
            self._session.rollback()
            persisted = self._session.get(Standard, standard_id)
            if persisted is not None:
                persisted.status = ProcessingStatus.FAILED
                persisted.error_message = _diagnostic_message(error)
                self._session.commit()
            raise IngestionFailedError(
                f"Could not prepare standard {standard_id}."
            ) from error

    def delete(self, standard_id: str) -> str:
        """Remove one standard, its rows, and its stored files."""

        standard = self._session.get(Standard, standard_id)
        if standard is None:
            raise StandardNotFoundError(standard_id)
        name = standard.name
        self._storage.remove_standard(standard.id)
        from app.services.chats import ChatsService

        ChatsService(self._session).detach_standard(standard.id)
        for citation in list(standard.citations):
            self._session.delete(citation)
        self._session.delete(standard)
        try:
            self._session.commit()
        except Exception:
            self._session.rollback()
            raise
        return name

    def upload_and_prepare(
        self,
        filename: str,
        content: bytes,
        content_type: str | None = None,
    ) -> Standard:
        """Upload a source and generate its metadata artifacts."""

        standard = self.upload(filename, content, content_type)
        self.prepare(standard.id)
        self._session.refresh(standard)
        return standard

    def _validate_upload(
        self,
        filename: str,
        content: bytes,
        content_type: str | None,
    ) -> str:
        try:
            safe_name = self._storage.safe_filename(filename)
        except ValueError as error:
            raise UploadValidationError(str(error)) from error
        if Path(safe_name).suffix.casefold() != ".md":
            raise UploadValidationError("Only .md files are supported.")
        media_type = (content_type or "").partition(";")[0].strip().lower()
        if media_type and media_type not in _MARKDOWN_MEDIA_TYPES:
            raise UploadValidationError(
                f"Unsupported media type: {media_type}."
            )
        if not content:
            raise UploadValidationError("The uploaded file is empty.")
        if len(content) > self._settings.max_upload_bytes:
            raise UploadValidationError(
                "The uploaded file exceeds the configured size limit."
            )
        try:
            content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise UploadValidationError(
                "The uploaded file must be valid UTF-8."
            ) from error
        return safe_name

    def _source_path(self, standard: Standard) -> Path:
        directory = self._storage.standard_dir(
            "documents",
            standard.id,
        )
        target = (directory / standard.source_filename).resolve()
        if directory.resolve() not in target.parents:
            raise ValueError("Stored source path escapes its standard.")
        return target


def _diagnostic_message(error: Exception) -> str:
    message = " ".join(str(error).split())
    return f"{type(error).__name__}: {message}"[:2000]
