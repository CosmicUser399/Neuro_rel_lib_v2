"""Structural indexing and hybrid retrieval for engineering standards."""

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from html import unescape
from pathlib import Path
from typing import Any, Protocol, cast
from uuid import uuid4

import faiss
import numpy as np
from langchain_openai import OpenAIEmbeddings
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import IndexBuild, ProcessingStatus, Standard
from app.parsers.formulas import (
    formula_spans,
    range_inside_formula,
    snap_cut_end,
    snap_overlap_start,
)
from app.parsers.markdown import (
    DocumentSection,
    HtmlTable,
    HtmlTableRow,
    ParsedMarkdown,
    parse_markdown,
)
from app.parsers.numbering import chunk_boundaries
from app.services.standards import StandardNotFoundError
from app.storage import LocalStorage

_TOKEN_PATTERN = re.compile(r"[\w]+(?:[.-][\w]+)*", re.UNICODE)
_CLAUSE_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)*)\b")
_PAGE_LABEL = re.compile(
    r"^[ \t]*(?:[*_]+)?[ \t]*страница[ \t]+\d+"
    r"[ \t]*(?:[*_]+)?[ \t]*$",
    re.IGNORECASE,
)
_DASH_RULE = re.compile(r"^[ \t]*-{3,}[ \t]*$")
_HTML_TAG = re.compile(r"<[^>]+>")
_NOTE_TITLE = re.compile(r"^примечани[ея]\b", re.IGNORECASE)
_PAGE_JOIN = "\u00a0"
_MANIFEST_VERSION = 6
_RRF_K = 60
_INDEX_FILES = ("vectors.faiss", "chunks.json", "bm25.json")


class EmbeddingProvider(Protocol):
    """Minimal embedding interface used by the index service."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document texts."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query."""


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Parameters that fully determine structural chunk boundaries."""

    max_chars: int = 1800
    overlap_chars: int = 200
    table_max_chars: int = 1200

    def __post_init__(self) -> None:
        if self.max_chars < 200:
            raise ValueError("max_chars must be at least 200.")
        if self.overlap_chars < 0:
            raise ValueError("overlap_chars cannot be negative.")
        if self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must be less than max_chars.")
        if self.table_max_chars < 200:
            raise ValueError("table_max_chars must be at least 200.")


@dataclass(frozen=True, slots=True)
class IndexChunk:
    """One source-addressable retrieval unit."""

    chunk_id: str
    standard_id: str
    standard_name: str
    section: str
    clause: str | None
    text: str
    source_start_line: int
    source_end_line: int
    kind: str = "text"
    table_id: str | None = None


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A chunk returned by reciprocal-rank fusion."""

    chunk: IndexChunk
    score: float
    dense_rank: int | None
    lexical_rank: int | None


@dataclass(frozen=True, slots=True)
class _ClauseBlock:
    """Text and tables that belong to one clause or subclause."""

    clause: str | None
    start_line: int
    end_line: int
    text: str
    tables: tuple[HtmlTable, ...]


class BuildDisposition(StrEnum):
    """Outcome of an index-build request."""

    BUILT = "built"
    CONFIRMATION_REQUIRED = "confirmation_required"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class BuildResult:
    """Serializable result of a build, overwrite, or cancel request."""

    status: BuildDisposition
    standard_id: str
    build_id: str | None = None
    manifest_path: str | None = None


class IndexNotReadyError(RuntimeError):
    """No valid current index is available for retrieval."""


class IndexBuildFailedError(RuntimeError):
    """An index build failed after its database record was created."""


class IndexingService:
    """Build per-standard indexes and run hybrid retrieval."""

    def __init__(
        self,
        session: Session,
        settings: Settings | None = None,
        storage: LocalStorage | None = None,
        embeddings: EmbeddingProvider | None = None,
    ) -> None:
        self._session = session
        self._settings = settings or get_settings()
        self._storage = storage or LocalStorage(self._settings)
        self._chunking = ChunkingConfig(
            max_chars=self._settings.chunk_max_chars,
            overlap_chars=self._settings.chunk_overlap_chars,
            table_max_chars=self._settings.table_chunk_max_chars,
        )
        self._embeddings = embeddings

    def request_build(
        self,
        standard_id: str,
        *,
        overwrite: bool = False,
        cancel: bool = False,
    ) -> BuildResult:
        """Build an index or require explicit replacement confirmation."""

        standard = self._get_standard(standard_id)
        if cancel:
            return BuildResult(
                status=BuildDisposition.CANCELLED,
                standard_id=standard.id,
            )

        index_directory = self._storage.index_dir(standard.id)
        manifest = self._valid_manifest(standard, index_directory)
        if manifest is not None and not overwrite:
            return BuildResult(
                status=BuildDisposition.CONFIRMATION_REQUIRED,
                standard_id=standard.id,
                manifest_path=str(index_directory / "manifest.json"),
            )
        return self._build(standard, index_directory)

    def has_current_index(self, standard_id: str) -> bool:
        """Return whether a standard has a valid current index."""

        standard = self._session.get(Standard, standard_id)
        if standard is None:
            return False
        directory = self._settings.indexes_dir / standard.id
        if not directory.is_dir():
            return False
        return self._valid_manifest(standard, directory) is not None

    def has_index(self, standard_id: str) -> bool:
        """Return whether a standard has readable index files."""

        standard = self._session.get(Standard, standard_id)
        if standard is None:
            return False
        directory = self._storage.index_dir(standard.id)
        return self._index_present(directory)

    def search(
        self,
        standard_id: str,
        query: str,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        """Search one existing index with dense and BM25 retrieval."""

        if not query.strip():
            return []
        standard = self._get_standard(standard_id)
        index_directory = self._storage.index_dir(standard.id)
        if not self._index_present(index_directory):
            self._mark_stale(standard)
            raise IndexNotReadyError(
                f"Standard {standard_id} has no vector index."
            )
        if self._valid_manifest(standard, index_directory) is None:
            self._mark_stale(standard)

        chunks = _read_chunks(index_directory / "chunks.json")
        limit = min(top_k or self._settings.retrieval_top_k, len(chunks))
        if limit == 0:
            return []
        candidate_limit = min(max(limit * 3, limit), len(chunks))
        dense_ranks = self._dense_ranks(
            index_directory,
            query,
            candidate_limit,
        )
        lexical_ranks = _bm25_ranks(
            query,
            chunks,
            index_directory / "bm25.json",
            candidate_limit,
        )
        return _fuse_ranks(chunks, dense_ranks, lexical_ranks, limit)

    def table_notes(
        self,
        standard_id: str,
        table_id: str,
    ) -> list[IndexChunk]:
        """Return note chunks that belong to one indexed table."""

        if not table_id:
            return []
        standard = self._get_standard(standard_id)
        index_directory = self._storage.index_dir(standard.id)
        if not self._index_present(index_directory):
            return []
        chunks = _read_chunks(index_directory / "chunks.json")
        return [
            chunk
            for chunk in chunks
            if chunk.table_id == table_id and chunk.kind == "text"
        ]

    def _build(
        self,
        standard: Standard,
        index_directory: Path,
    ) -> BuildResult:
        build = IndexBuild(
            id=str(uuid4()),
            standard_id=standard.id,
            status=ProcessingStatus.PROCESSING,
            source_sha256=standard.sha256,
        )
        standard.status = ProcessingStatus.PROCESSING
        standard.error_message = None
        self._session.add(build)
        self._session.commit()

        temporary = Path(
            tempfile.mkdtemp(
                prefix=f".{standard.id}.",
                dir=index_directory.parent,
            )
        )
        try:
            source = self._source_path(standard).read_text(
                encoding="utf-8-sig"
            )
            chunks = build_structural_chunks(
                parse_markdown(source),
                standard.id,
                standard.name,
                self._chunking,
            )
            if not chunks:
                raise ValueError("The document produced no indexable chunks.")
            vectors: np.ndarray[Any, np.dtype[np.float32]] = np.asarray(
                self._embedding_provider().embed_documents(
                    [_chunk_search_text(chunk) for chunk in chunks]
                ),
                dtype=np.float32,
            )
            _validate_vectors(vectors, len(chunks))
            faiss.normalize_L2(vectors)
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            faiss.write_index(index, str(temporary / "vectors.faiss"))
            _write_json(
                temporary / "chunks.json",
                [asdict(chunk) for chunk in chunks],
            )
            _write_bm25(temporary / "bm25.json", chunks)
            manifest = self._create_manifest(
                standard,
                chunks,
                vectors.shape[1],
                temporary,
            )
            _write_json(temporary / "manifest.json", manifest)
            _replace_directory(temporary, index_directory)

            manifest_path = index_directory / "manifest.json"
            build.status = ProcessingStatus.READY
            build.manifest_path = str(manifest_path)
            build.completed_at = datetime.now(UTC)
            standard.status = ProcessingStatus.READY
            self._session.commit()
            return BuildResult(
                status=BuildDisposition.BUILT,
                standard_id=standard.id,
                build_id=build.id,
                manifest_path=str(manifest_path),
            )
        except Exception as error:
            shutil.rmtree(temporary, ignore_errors=True)
            self._session.rollback()
            persisted_build = self._session.get(IndexBuild, build.id)
            persisted_standard = self._session.get(Standard, standard.id)
            if persisted_build is not None:
                persisted_build.status = ProcessingStatus.FAILED
                persisted_build.error_message = _error_message(error)
                persisted_build.completed_at = datetime.now(UTC)
            if persisted_standard is not None:
                persisted_standard.status = ProcessingStatus.FAILED
                persisted_standard.error_message = _error_message(error)
            self._session.commit()
            raise IndexBuildFailedError(
                f"Could not index standard {standard.id}."
            ) from error

    def _dense_ranks(
        self,
        index_directory: Path,
        query: str,
        limit: int,
    ) -> dict[int, int]:
        index = faiss.read_index(str(index_directory / "vectors.faiss"))
        vector: np.ndarray[Any, np.dtype[np.float32]] = np.asarray(
            [self._embedding_provider().embed_query(query)],
            dtype=np.float32,
        )
        if vector.ndim != 2 or vector.shape[1] != index.d:
            raise IndexNotReadyError(
                "Query embedding dimension does not match the index."
            )
        faiss.normalize_L2(vector)
        _scores, identifiers = index.search(vector, limit)
        return {
            int(identifier): rank
            for rank, identifier in enumerate(identifiers[0], start=1)
            if identifier >= 0
        }

    def _embedding_provider(self) -> EmbeddingProvider:
        if self._embeddings is None:
            if not self._settings.openai_api_key:
                raise ValueError(
                    "APP_OPENAI_API_KEY is required for indexing."
                )
            self._embeddings = OpenAIEmbeddings(
                api_key=self._settings.openai_api_key,
                model=self._settings.embedding_model,
            )
        return self._embeddings

    def _index_present(self, directory: Path) -> bool:
        """Return whether the required index files exist."""

        return directory.is_dir() and all(
            (directory / filename).is_file()
            for filename in _INDEX_FILES
        )

    def _valid_manifest(
        self,
        standard: Standard,
        directory: Path,
    ) -> dict[str, Any] | None:
        path = directory / "manifest.json"
        latest_build = self._session.scalar(
            select(IndexBuild)
            .where(
                IndexBuild.standard_id == standard.id,
                IndexBuild.status == ProcessingStatus.READY,
            )
            .order_by(IndexBuild.created_at.desc())
        )
        if (
            latest_build is None
            or latest_build.source_sha256 != standard.sha256
            or latest_build.manifest_path is None
            or Path(latest_build.manifest_path).resolve()
            != path.resolve()
        ):
            return None
        try:
            manifest = cast(
                dict[str, Any],
                json.loads(path.read_text(encoding="utf-8")),
            )
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None
        expected = {
            "version": _MANIFEST_VERSION,
            "standard_id": standard.id,
            "source_sha256": standard.sha256,
            "embedding_model": self._settings.embedding_model,
            "chunking": asdict(self._chunking),
        }
        if any(manifest.get(key) != value for key, value in expected.items()):
            return None
        files = manifest.get("files")
        if not isinstance(files, dict):
            return None
        for filename in ("vectors.faiss", "chunks.json", "bm25.json"):
            digest = files.get(filename)
            target = directory / filename
            if not isinstance(digest, str) or not target.is_file():
                return None
            if _file_sha256(target) != digest:
                return None
        return manifest

    def _create_manifest(
        self,
        standard: Standard,
        chunks: Sequence[IndexChunk],
        dimension: int,
        directory: Path,
    ) -> dict[str, Any]:
        filenames = ("vectors.faiss", "chunks.json", "bm25.json")
        return {
            "version": _MANIFEST_VERSION,
            "standard_id": standard.id,
            "standard_name": standard.name,
            "source_sha256": standard.sha256,
            "embedding_model": self._settings.embedding_model,
            "embedding_dimension": dimension,
            "chunking": asdict(self._chunking),
            "chunk_count": len(chunks),
            "built_at": datetime.now(UTC).isoformat(),
            "files": {
                filename: _file_sha256(directory / filename)
                for filename in filenames
            },
        }

    def _get_standard(self, standard_id: str) -> Standard:
        standard = self._session.get(Standard, standard_id)
        if standard is None:
            raise StandardNotFoundError(standard_id)
        return standard

    def _source_path(self, standard: Standard) -> Path:
        directory = self._storage.standard_dir(
            "documents",
            standard.id,
        )
        path = (directory / standard.source_filename).resolve()
        if directory.resolve() not in path.parents:
            raise ValueError("Stored source path escapes its standard.")
        return path

    def _mark_stale(self, standard: Standard) -> None:
        standard.status = ProcessingStatus.STALE
        latest = self._session.scalar(
            select(IndexBuild)
            .where(IndexBuild.standard_id == standard.id)
            .order_by(IndexBuild.created_at.desc())
        )
        if latest is not None and latest.status == ProcessingStatus.READY:
            latest.status = ProcessingStatus.STALE
        self._session.commit()


def build_structural_chunks(
    document: ParsedMarkdown,
    standard_id: str,
    standard_name: str,
    config: ChunkingConfig | None = None,
) -> list[IndexChunk]:
    """Chunk one subclause at a time and repeat section context."""

    active_config = config or ChunkingConfig()
    chunks: list[IndexChunk] = []
    lines = document.text.splitlines()
    for section in document.sections:
        tables = [
            table
            for table in document.tables
            if _table_in_section(table, section)
        ]
        heading_path = (
            section.heading.path
            if section.heading is not None
            else (standard_name,)
        )
        section_name = " > ".join(heading_path)
        parent_clause = (
            _clause(heading_path[-1])
            if section.heading is not None
            else None
        )
        for block in _subclause_blocks(
            section,
            tables,
            lines,
            parent_clause,
        ):
            for text, start_line, end_line in _text_parts(
                block,
                active_config,
            ):
                chunks.append(
                    _make_chunk(
                        standard_id,
                        standard_name,
                        section_name,
                        block.clause,
                        text,
                        start_line,
                        end_line,
                        "text",
                    )
                )
            for table in block.tables:
                table_id = _make_table_id(standard_id, table)
                for body, start_line, end_line in _table_row_chunks(
                    table
                ):
                    chunks.append(
                        _make_chunk(
                            standard_id,
                            standard_name,
                            section_name,
                            block.clause,
                            body,
                            start_line,
                            end_line,
                            "table",
                            table_id,
                        )
                    )
    return _link_table_notes(document, chunks, standard_id)


def _make_chunk(
    standard_id: str,
    standard_name: str,
    section: str,
    clause: str | None,
    body: str,
    start_line: int,
    end_line: int,
    kind: str,
    table_id: str | None = None,
) -> IndexChunk:
    context = f"Стандарт: {standard_name}\nРаздел: {section}"
    text = f"{context}\n\n{body}".strip()
    identity = "\0".join(
        (
            standard_id,
            section,
            str(start_line),
            str(end_line),
            kind,
            body,
        )
    )
    chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
    return IndexChunk(
        chunk_id=chunk_id,
        standard_id=standard_id,
        standard_name=standard_name,
        section=section,
        clause=clause,
        text=text,
        source_start_line=start_line,
        source_end_line=end_line,
        kind=kind,
        table_id=table_id,
    )


def _split_text_section(
    text: str,
    start_line: int,
    config: ChunkingConfig,
) -> list[tuple[str, int, int]]:
    stripped = text.strip()
    if not stripped:
        return []
    paragraphs = _paragraphs_outside_formulas(stripped)
    results: list[tuple[str, int, int]] = []
    current: list[str] = []
    current_length = 0
    line_cursor = start_line
    chunk_start = start_line
    for paragraph in paragraphs:
        paragraph_lines = paragraph.count("\n") + 1
        if len(paragraph) > config.max_chars:
            if current:
                joined = "\n\n".join(current)
                results.append(
                    (joined, chunk_start, line_cursor - 1)
                )
                current = []
                current_length = 0
            for part in _split_long_text(
                paragraph,
                config.max_chars,
                config.overlap_chars,
            ):
                results.append(
                    (
                        part,
                        line_cursor,
                        line_cursor + paragraph_lines - 1,
                    )
                )
            line_cursor += paragraph_lines + 1
            chunk_start = line_cursor
            continue
        added = len(paragraph) + (2 if current else 0)
        if current and current_length + added > config.max_chars:
            results.append(
                ("\n\n".join(current), chunk_start, line_cursor - 1)
            )
            current = []
            current_length = 0
            chunk_start = line_cursor
        current.append(paragraph)
        current_length += len(paragraph) + (2 if len(current) > 1 else 0)
        line_cursor += paragraph_lines + 1
    if current:
        results.append(
            (
                "\n\n".join(current),
                chunk_start,
                max(chunk_start, line_cursor - 1),
            )
        )
    return results


def _paragraphs_outside_formulas(text: str) -> list[str]:
    """Split on blank lines that are not inside a formula."""

    spans = formula_spans(text)
    paragraphs: list[str] = []
    cursor = 0
    for match in re.finditer(r"\n\s*\n", text):
        if range_inside_formula(match.start(), match.end(), spans):
            continue
        paragraph = text[cursor:match.start()].strip()
        if paragraph:
            paragraphs.append(paragraph)
        cursor = match.end()
    tail = text[cursor:].strip()
    if tail:
        paragraphs.append(tail)
    return paragraphs


def _split_long_text(
    text: str,
    max_chars: int,
    overlap_chars: int,
) -> list[str]:
    parts: list[str] = []
    spans = formula_spans(text)
    start = 0
    while start < len(text):
        start = snap_overlap_start(start, spans)
        if start >= len(text):
            break
        desired_end = min(start + max_chars, len(text))
        end = desired_end
        if desired_end < len(text):
            boundary = max(
                text.rfind(". ", start, desired_end),
                text.rfind("\n", start, desired_end),
                text.rfind(" ", start, desired_end),
            )
            if boundary > start + max_chars // 2:
                end = boundary + 1
        end = snap_cut_end(end, spans)
        if end <= start:
            end = min(len(text), start + 1)
            end = snap_cut_end(end, spans)
        parts.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(start + 1, end - overlap_chars)
        start = snap_overlap_start(start, spans)
    return [part for part in parts if part]


def _table_row_chunks(
    table: HtmlTable,
) -> list[tuple[str, int, int]]:
    """Build one HTML body per data row, repeating the header."""

    data_rows = [
        row for row in table.table_rows if not row.is_header
    ]
    if not table.table_rows:
        body = table.html or table.text
        if not body:
            return []
        return [
            (
                body,
                table.source.start_line,
                table.source.end_line,
            )
        ]
    if not data_rows:
        header_rows = [
            row for row in table.table_rows if row.is_header
        ]
        start_line = (
            header_rows[0].source.start_line
            if header_rows
            else table.source.start_line
        )
        end_line = (
            header_rows[-1].source.end_line
            if header_rows
            else table.source.end_line
        )
        return [(_render_table_html(table, None), start_line, end_line)]
    return [
        (
            _render_table_html(table, row),
            row.source.start_line,
            row.source.end_line,
        )
        for row in data_rows
    ]


def _render_table_html(
    table: HtmlTable,
    row: HtmlTableRow | None,
) -> str:
    parts = ["<table>"]
    if table.caption:
        parts.append(table.caption)
    parts.extend(
        header.html
        for header in table.table_rows
        if header.is_header
    )
    if row is not None:
        parts.append(row.html)
    parts.append("</table>")
    return "\n".join(part for part in parts if part)


def _make_table_id(standard_id: str, table: HtmlTable) -> str:
    identity = "\0".join(
        (
            standard_id,
            str(table.source.start_line),
            str(table.source.end_line),
        )
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]


def _link_table_notes(
    document: ParsedMarkdown,
    chunks: list[IndexChunk],
    standard_id: str,
) -> list[IndexChunk]:
    """Attach a shared table_id to a table and its notes."""

    assignments: dict[str, str] = {}
    table_clauses = {
        chunk.table_id: chunk.clause
        for chunk in chunks
        if chunk.kind == "table" and chunk.table_id is not None
    }
    for table in document.tables:
        table_id = _make_table_id(standard_id, table)
        for chunk in chunks:
            if chunk.kind != "text" or chunk.chunk_id in assignments:
                continue
            if _chunk_is_heading_note(document, chunk, table):
                assignments[chunk.chunk_id] = table_id
                continue
            note_range = _adjacent_note_range(
                document,
                table,
                table_clauses.get(table_id),
            )
            if note_range is None:
                continue
            if _chunk_overlaps(chunk, note_range[0], note_range[1]):
                assignments[chunk.chunk_id] = table_id
    if not assignments:
        return chunks
    return [
        replace(chunk, table_id=assignments[chunk.chunk_id])
        if chunk.chunk_id in assignments
        else chunk
        for chunk in chunks
    ]


def _chunk_is_heading_note(
    document: ParsedMarkdown,
    chunk: IndexChunk,
    table: HtmlTable,
) -> bool:
    section = _section_for_line(document, chunk.source_start_line)
    if section is None or section.heading is None:
        return False
    heading = section.heading
    if not _is_notes_title(heading.title) or len(heading.path) < 2:
        return False
    parent_tables = _tables_in_heading_path(
        document,
        heading.path[:-1],
    )
    return bool(parent_tables) and parent_tables[-1] is table


def _adjacent_note_range(
    document: ParsedMarkdown,
    table: HtmlTable,
    table_clause: str | None,
) -> tuple[int, int] | None:
    section = _section_for_line(document, table.source.start_line)
    if section is None:
        return None
    lines = document.text.splitlines()
    cursor = table.source.end_line
    limit = min(section.source.end_line, len(lines))
    while cursor < limit and not lines[cursor].strip():
        cursor += 1
    if cursor >= limit or not _is_notes_line(lines[cursor]):
        return None
    note_start = cursor + 1
    note_end = section.source.end_line
    later_starts = [
        item.source.start_line
        for item in document.tables
        if item.source.start_line > table.source.end_line
    ]
    if later_starts:
        note_end = min(note_end, min(later_starts) - 1)
    section_tables = [
        item
        for item in document.tables
        if _table_in_section(item, section)
    ]
    for line_no, number in chunk_boundaries(
        section,
        lines,
        section_tables,
    ):
        if line_no <= note_start or line_no > note_end:
            continue
        if _note_boundary_stops(number, table_clause):
            note_end = line_no - 1
            break
    if note_end < note_start:
        return None
    return note_start, note_end


def _note_boundary_stops(
    number: str,
    table_clause: str | None,
) -> bool:
    if table_clause is None:
        return "." in number
    table_depth = table_clause.count(".") + 1
    number_depth = number.count(".") + 1
    return number_depth >= table_depth


def _tables_in_heading_path(
    document: ParsedMarkdown,
    path: tuple[str, ...],
) -> list[HtmlTable]:
    found: list[HtmlTable] = []
    for section in document.sections:
        if section.heading is None or section.heading.path != path:
            continue
        found.extend(
            table
            for table in document.tables
            if _table_in_section(table, section)
        )
    return found


def _section_for_line(
    document: ParsedMarkdown,
    line_no: int,
) -> DocumentSection | None:
    for section in document.sections:
        if (
            section.source.start_line
            <= line_no
            <= section.source.end_line
        ):
            return section
    return None


def _is_notes_title(title: str) -> bool:
    cleaned = title.strip().strip("*_`").rstrip(":").strip()
    return bool(_NOTE_TITLE.match(cleaned))


def _is_notes_line(line: str) -> bool:
    cleaned = line.strip().lstrip("*_`").strip()
    return bool(_NOTE_TITLE.match(cleaned))


def _chunk_overlaps(
    chunk: IndexChunk,
    start_line: int,
    end_line: int,
) -> bool:
    return not (
        chunk.source_end_line < start_line
        or chunk.source_start_line > end_line
    )


def _chunk_search_text(chunk: IndexChunk) -> str:
    """Return plain text used for embeddings and BM25."""

    if chunk.kind != "table":
        return chunk.text
    stripped = unescape(_HTML_TAG.sub(" ", chunk.text))
    return " ".join(stripped.split())


def _subclause_blocks(
    section: DocumentSection,
    tables: Sequence[HtmlTable],
    lines: Sequence[str],
    parent_clause: str | None,
) -> list[_ClauseBlock]:
    """Split a section at its own numbering depth."""

    if not section.text.strip():
        if not tables:
            return []
        return [
            _ClauseBlock(
                clause=parent_clause,
                start_line=section.source.start_line,
                end_line=section.source.end_line,
                text="",
                tables=tuple(tables),
            )
        ]

    excluded = {
        line_no
        for table in tables
        for line_no in range(
            table.source.start_line,
            table.source.end_line + 1,
        )
    }
    start = section.source.start_line
    end = section.source.end_line
    cuts: list[tuple[int, str | None]] = [(start, parent_clause)]
    for line_no, number in chunk_boundaries(section, lines, tables):
        if line_no == start:
            cuts[0] = (start, number)
        else:
            cuts.append((line_no, number))

    blocks: list[_ClauseBlock] = []
    for index, (cut, clause) in enumerate(cuts):
        next_cut = cuts[index + 1][0] if index + 1 < len(cuts) else end + 1
        block_lines: list[str] = []
        first_content: int | None = None
        last_content: int | None = None
        for line_no in range(cut, min(next_cut, end + 1)):
            if line_no in excluded or line_no > len(lines):
                continue
            line = lines[line_no - 1]
            if line.strip():
                if first_content is None:
                    first_content = line_no
                last_content = line_no
            if first_content is not None:
                block_lines.append(line)
        text = "\n".join(block_lines).strip()
        owned = tuple(
            table
            for table in tables
            if cut <= table.source.start_line < next_cut
        )
        if not text and not owned:
            continue
        blocks.append(
            _ClauseBlock(
                clause=clause,
                start_line=first_content if first_content is not None else cut,
                end_line=(
                    last_content
                    if last_content is not None
                    else next_cut - 1
                ),
                text=text,
                tables=owned,
            )
        )
    return blocks


def _is_page_furniture(line: str) -> bool:
    """Return whether a line is only a page rule or a page label."""

    return bool(_DASH_RULE.match(line) or _PAGE_LABEL.match(line))


def _page_break_end(lines: Sequence[str], index: int) -> int | None:
    """Return the index after a page break that starts at index."""

    if index >= len(lines):
        return None
    opening = lines[index]
    if opening.strip() and not _is_page_furniture(opening):
        return None
    cursor = index
    saw_label = False
    while cursor < len(lines):
        current = lines[cursor]
        if not current.strip() or _DASH_RULE.match(current):
            cursor += 1
            continue
        if _PAGE_LABEL.match(current):
            saw_label = True
            cursor += 1
            continue
        break
    if not saw_label:
        return None
    return cursor


def _join_page_breaks(text: str) -> tuple[str, bool]:
    """Drop page markers and stitch the sentence they interrupted.

    The join uses a non-breaking space so a later size split cannot
    fall between the two halves of the same sentence.
    """

    lines = text.split("\n")
    merged: list[str] = []
    crossed = False
    index = 0
    while index < len(lines):
        end = _page_break_end(lines, index)
        if end is None:
            merged.append(lines[index])
            index += 1
            continue
        crossed = True
        while merged and not merged[-1].strip():
            merged.pop()
        index = end
        while index < len(lines) and not lines[index].strip():
            index += 1
        if index >= len(lines):
            break
        continuation = lines[index].strip()
        if merged:
            merged[-1] = (
                f"{merged[-1].rstrip()}{_PAGE_JOIN}{continuation}"
            )
        else:
            merged.append(continuation)
        index += 1
    return "\n".join(merged).strip(), crossed


def _restore_page_join(text: str) -> str:
    return text.replace(_PAGE_JOIN, " ")


def _text_parts(
    block: _ClauseBlock,
    config: ChunkingConfig,
) -> list[tuple[str, int, int]]:
    """Split one subclause only when it exceeds the size limit.

    A page break is not a chunk boundary. Until the joined text
    exceeds two size limits, that subclause stays one chunk.
    After the join, size cuts still keep each formula whole.
    """

    if not block.text:
        return []
    joined, crossed = _join_page_breaks(block.text)
    if not joined:
        return []
    if crossed and len(joined) <= config.max_chars * 2:
        return [
            (
                _restore_page_join(joined),
                block.start_line,
                block.end_line,
            )
        ]
    parts = _split_text_section(
        joined,
        block.start_line,
        config,
    )
    if len(parts) <= 1:
        return [
            (
                _restore_page_join(joined),
                block.start_line,
                block.end_line,
            )
        ]
    clamped: list[tuple[str, int, int]] = []
    for text, start_line, end_line in parts:
        start = min(max(start_line, block.start_line), block.end_line)
        end = min(max(end_line, start), block.end_line)
        clamped.append((_restore_page_join(text), start, end))
    return clamped


def _table_in_section(
    table: HtmlTable,
    section: DocumentSection,
) -> bool:
    return (
        section.source.start_line
        <= table.source.start_line
        <= section.source.end_line
    )


def _clause(title: str) -> str | None:
    match = _CLAUSE_PATTERN.match(title)
    return match.group(1) if match else None


def _tokenize(text: str) -> list[str]:
    return [token.casefold() for token in _TOKEN_PATTERN.findall(text)]


def _write_bm25(path: Path, chunks: Sequence[IndexChunk]) -> None:
    tokenized = [
        _tokenize(_chunk_search_text(chunk)) for chunk in chunks
    ]
    frequencies: Counter[str] = Counter()
    for tokens in tokenized:
        frequencies.update(set(tokens))
    _write_json(
        path,
        {
            "version": 1,
            "k1": 1.5,
            "b": 0.75,
            "document_count": len(tokenized),
            "average_length": (
                sum(map(len, tokenized)) / len(tokenized)
                if tokenized
                else 0.0
            ),
            "document_frequencies": dict(frequencies),
        },
    )


def _bm25_ranks(
    query: str,
    chunks: Sequence[IndexChunk],
    path: Path,
    limit: int,
) -> dict[int, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    query_tokens = _tokenize(query)
    if not query_tokens:
        return {}
    document_count = int(data["document_count"])
    average_length = float(data["average_length"]) or 1.0
    frequencies = data["document_frequencies"]
    k1 = float(data["k1"])
    b = float(data["b"])
    scores: list[tuple[int, float]] = []
    for index, chunk in enumerate(chunks):
        tokens = _tokenize(_chunk_search_text(chunk))
        counts = Counter(tokens)
        score = 0.0
        for token in query_tokens:
            document_frequency = int(frequencies.get(token, 0))
            if not document_frequency:
                continue
            inverse_frequency = math.log(
                1
                + (
                    document_count
                    - document_frequency
                    + 0.5
                )
                / (document_frequency + 0.5)
            )
            term_frequency = counts[token]
            denominator = term_frequency + k1 * (
                1 - b + b * len(tokens) / average_length
            )
            score += inverse_frequency * (
                term_frequency * (k1 + 1) / denominator
            )
        if score > 0:
            scores.append((index, score))
    scores.sort(key=lambda item: (-item[1], item[0]))
    return {
        index: rank
        for rank, (index, _score) in enumerate(
            scores[:limit],
            start=1,
        )
    }


def _fuse_ranks(
    chunks: Sequence[IndexChunk],
    dense: dict[int, int],
    lexical: dict[int, int],
    limit: int,
) -> list[SearchHit]:
    identifiers = set(dense) | set(lexical)
    scored = [
        (
            identifier,
            (1 / (_RRF_K + dense[identifier]) if identifier in dense else 0)
            + (
                1 / (_RRF_K + lexical[identifier])
                if identifier in lexical
                else 0
            ),
        )
        for identifier in identifiers
    ]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [
        SearchHit(
            chunk=chunks[identifier],
            score=score,
            dense_rank=dense.get(identifier),
            lexical_rank=lexical.get(identifier),
        )
        for identifier, score in scored[:limit]
    ]


def _read_chunks(path: Path) -> list[IndexChunk]:
    values = json.loads(path.read_text(encoding="utf-8"))
    chunks: list[IndexChunk] = []
    for value in values:
        payload = dict(value)
        payload.setdefault("table_id", None)
        chunks.append(IndexChunk(**payload))
    return chunks


def _validate_vectors(vectors: np.ndarray[Any, Any], count: int) -> None:
    if vectors.ndim != 2 or vectors.shape[0] != count:
        raise ValueError("Embedding provider returned an invalid shape.")
    if vectors.shape[1] == 0:
        raise ValueError("Embedding vectors cannot be empty.")
    if not np.isfinite(vectors).all():
        raise ValueError("Embedding vectors must contain finite values.")


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_object:
        for block in iter(lambda: file_object.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _replace_directory(source: Path, target: Path) -> None:
    backup = target.with_name(f".{target.name}.backup-{uuid4().hex}")
    had_target = target.exists()
    try:
        if had_target:
            os.replace(target, backup)
        os.replace(source, target)
    except BaseException:
        if had_target and backup.exists() and not target.exists():
            os.replace(backup, target)
        raise
    else:
        shutil.rmtree(backup, ignore_errors=True)


def _error_message(error: Exception) -> str:
    message = " ".join(str(error).split())
    return f"{type(error).__name__}: {message}"[:2000]
