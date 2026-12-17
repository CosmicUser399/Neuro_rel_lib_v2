"""Safe, atomic local storage grouped by standard identifier."""

import os
import re
import tempfile
from pathlib import Path
from uuid import UUID

from app.core.config import Settings, get_settings

_SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


class LocalStorage:
    """Manage source files, artifacts, and indexes under one data root."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._roots = {
            "documents": self._settings.documents_dir.resolve(),
            "artifacts": self._settings.artifacts_dir.resolve(),
            "indexes": self._settings.indexes_dir.resolve(),
        }
        for root in self._roots.values():
            root.mkdir(parents=True, exist_ok=True)

    def standard_dir(self, area: str, standard_id: str) -> Path:
        """Return a contained directory for a UUID standard identifier."""

        root = self._get_root(area)
        normalized_id = str(UUID(standard_id))
        target = (root / normalized_id).resolve()
        self._ensure_contained(root, target)
        target.mkdir(parents=True, exist_ok=True)
        return target

    def write_source(
        self,
        standard_id: str,
        filename: str,
        content: bytes,
    ) -> Path:
        """Atomically store an uploaded source document."""

        safe_name = self.safe_filename(filename)
        target = (
            self.standard_dir("documents", standard_id) / safe_name
        ).resolve()
        self._ensure_contained(self._roots["documents"], target)
        self._atomic_write(target, content)
        return target

    def write_artifact(
        self,
        standard_id: str,
        filename: str,
        content: str,
    ) -> Path:
        """Atomically store a UTF-8 generated artifact."""

        safe_name = self.safe_filename(filename)
        target = (
            self.standard_dir("artifacts", standard_id) / safe_name
        ).resolve()
        self._ensure_contained(self._roots["artifacts"], target)
        self._atomic_write(target, content.encode("utf-8"))
        return target

    def index_dir(self, standard_id: str) -> Path:
        """Return the persistent index directory for a standard."""

        return self.standard_dir("indexes", standard_id)

    @staticmethod
    def safe_filename(filename: str) -> str:
        """Normalize an untrusted filename to a safe basename."""

        name = Path(filename.replace("\\", "/")).name.strip()
        name = _SAFE_FILENAME_PATTERN.sub("_", name)
        name = name.strip("._")
        if not name:
            raise ValueError("Filename must contain a usable name.")
        return name[:255]

    def _get_root(self, area: str) -> Path:
        try:
            return self._roots[area]
        except KeyError as error:
            raise ValueError(f"Unknown storage area: {area}") from error

    @staticmethod
    def _ensure_contained(root: Path, target: Path) -> None:
        if target != root and root not in target.parents:
            raise ValueError("Storage path escapes its configured root.")

    @staticmethod
    def _atomic_write(target: Path, content: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as file_object:
                file_object.write(content)
                file_object.flush()
                os.fsync(file_object.fileno())
            os.replace(temporary_path, target)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
