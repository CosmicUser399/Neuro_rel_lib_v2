"""Deterministic ingestion steps with an optional structured enricher."""

import re
from dataclasses import dataclass
from typing import Protocol

from app.parsers.markdown import Heading, ParsedMarkdown, parse_markdown
from app.parsers.numbering import document_numbering

_KEYWORD_SECTION = re.compile(
    r"^(?:ключев(?:ые|ое)\s+слов(?:а|о)|keywords?)\b",
    re.IGNORECASE,
)
_TERMS_SECTION = re.compile(
    r"^(?:термин(?:ы|ология)?(?:\s+и\s+определения)?|"
    r"terms?(?:\s+and\s+definitions)?)\b",
    re.IGNORECASE,
)
_LIST_PREFIX = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_TERM_SEPARATOR = re.compile(r"\s+(?:[—–-]|::?)\s+")
_LOOSE_PERIOD = re.compile(r"(?<!\d)\.(?!\d)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")


@dataclass(frozen=True, slots=True)
class KeywordResult:
    """Structured keyword additions returned by an enricher."""

    keywords: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ContentsItem:
    """One normalized table-of-contents entry."""

    level: int
    title: str


@dataclass(frozen=True, slots=True)
class ContentsResult:
    """Structured contents returned by an enricher."""

    items: tuple[ContentsItem, ...]


@dataclass(frozen=True, slots=True)
class IngestionArtifacts:
    """Rendered metadata artifacts for an uploaded standard."""

    keywords: str
    contents: str


class DocumentLoader(Protocol):
    """Load one source format into the shared document representation."""

    def load(self, source: str) -> ParsedMarkdown:
        """Parse source text."""


class MetadataEnricher(Protocol):
    """Optional LLM boundary returning validated structured values."""

    def generate_keywords(
        self,
        document: ParsedMarkdown,
        seed_keywords: tuple[str, ...],
    ) -> KeywordResult:
        """Add keywords after explicit document metadata is extracted."""

    def normalize_contents(
        self,
        headings: tuple[Heading, ...],
    ) -> ContentsResult:
        """Normalize actual headings without inventing entries."""


class MarkdownDocumentLoader:
    """Load Markdown while preserving its structural metadata."""

    def load(self, source: str) -> ParsedMarkdown:
        """Parse a Markdown source."""

        return parse_markdown(source)


def build_artifacts(
    document: ParsedMarkdown,
    enricher: MetadataEnricher | None = None,
) -> IngestionArtifacts:
    """Build deterministic artifacts, then apply optional enrichment."""

    keywords = extract_explicit_keywords(document)
    contents = tuple(
        ContentsItem(level=heading.level, title=heading.title)
        for heading in document.headings
    )
    if enricher is not None:
        additions = enricher.generate_keywords(document, keywords)
        keywords = _unique((*keywords, *additions.keywords))
        normalized = enricher.normalize_contents(document.headings)
        contents = _validate_contents(normalized.items, document.headings)
    preamble_depth, depths = document_numbering(document)
    return IngestionArtifacts(
        keywords=_render_keywords(keywords),
        contents=_render_contents(contents, depths, preamble_depth),
    )


def extract_explicit_keywords(
    document: ParsedMarkdown,
) -> tuple[str, ...]:
    """Extract keywords and terms from designated source sections."""

    values: list[str] = []
    for section in document.sections:
        if section.heading is None:
            continue
        title = section.heading.title.strip()
        if _KEYWORD_SECTION.match(title):
            values.extend(_split_keywords(section.text))
        elif _TERMS_SECTION.match(title):
            values.extend(_extract_terms(section.text))
            for table in document.tables:
                if (
                    section.source.start_line
                    <= table.source.start_line
                    <= section.source.end_line
                ):
                    values.extend(_extract_table_terms(table.rows))
    return _unique(values)


def _split_keywords(text: str) -> list[str]:
    values: list[str] = []
    for line in text.splitlines():
        cleaned = _LIST_PREFIX.sub("", line).strip()
        values.extend(
            item.strip(" \t.;")
            for item in re.split(r"[,;]", cleaned)
            if item.strip(" \t.;")
        )
    return values


def _extract_terms(text: str) -> list[str]:
    terms: list[str] = []
    for line in text.splitlines():
        cleaned = _LIST_PREFIX.sub("", line).strip()
        if not cleaned or cleaned.startswith(("#", "<")):
            continue
        term = _TERM_SEPARATOR.split(cleaned, maxsplit=1)[0]
        term = term.strip(" \t.;:")
        if term:
            terms.append(term)
    return terms


def _extract_table_terms(
    rows: tuple[tuple[str, ...], ...],
) -> list[str]:
    terms: list[str] = []
    for row in rows:
        if not row:
            continue
        term = row[0].strip(" \t.;:")
        if term.casefold() in {"термин", "term"}:
            continue
        if term:
            terms.append(term)
    return terms


def _contents_key(title: str) -> str:
    """Ignore emphasis, markdown links, and loose periods."""

    cleaned = _MD_LINK.sub(r"\1", title)
    cleaned = cleaned.casefold().replace("*", "").replace("`", "")
    cleaned = _LOOSE_PERIOD.sub("", cleaned)
    return " ".join(cleaned.split())


def _validate_contents(
    items: tuple[ContentsItem, ...],
    headings: tuple[Heading, ...],
) -> tuple[ContentsItem, ...]:
    actual_raw = [heading.title for heading in headings]
    normalized_raw = [item.title for item in items]
    actual_keys = [_contents_key(title) for title in actual_raw]
    normalized_keys = [_contents_key(title) for title in normalized_raw]
    if actual_keys != normalized_keys:
        raise ValueError(
            "Normalized contents must retain every actual heading in order."
        )
    return tuple(
        ContentsItem(level=heading.level, title=item.title.strip())
        for item, heading in zip(items, headings, strict=True)
    )


def _unique(values: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = " ".join(value.split())
        key = normalized.casefold()
        if normalized and key not in seen:
            seen.add(key)
            result.append(normalized)
    return tuple(result)


def _render_keywords(keywords: tuple[str, ...]) -> str:
    return "".join(f"{keyword}\n" for keyword in keywords)


def _render_contents(
    items: tuple[ContentsItem, ...],
    depths: tuple[int, ...],
    preamble_depth: int,
) -> str:
    """Render headings and the numbering depth of each section."""

    lines: list[str] = []
    if preamble_depth > 0:
        lines.append(f"preamble_depth={preamble_depth}\n")
    for item, depth in zip(items, depths, strict=True):
        suffix = f" | depth={depth}" if depth > 0 else ""
        indent = "  " * (max(item.level, 1) - 1)
        lines.append(f"{indent}- {item.title}{suffix}\n")
    return "".join(lines)
