"""Structure-aware Markdown and embedded HTML-table parsing."""

import re
from dataclasses import dataclass
from html.parser import HTMLParser

_ATX_HEADING = re.compile(
    r"^[ \t]{0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$"
)
_SETEXT_HEADING = re.compile(r"^[ \t]{0,3}(=+|-+)[ \t]*$")
_FENCE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")


@dataclass(frozen=True, slots=True)
class SourceRange:
    """Inclusive source coordinates for a parsed element."""

    start_line: int
    end_line: int
    start_column: int = 1
    end_column: int = 1


@dataclass(frozen=True, slots=True)
class Heading:
    """A Markdown heading with its complete parent path."""

    level: int
    title: str
    path: tuple[str, ...]
    source: SourceRange


@dataclass(frozen=True, slots=True)
class HtmlTable:
    """A normalized HTML table embedded in Markdown."""

    rows: tuple[tuple[str, ...], ...]
    text: str
    source: SourceRange


@dataclass(frozen=True, slots=True)
class DocumentSection:
    """Text belonging to one heading."""

    heading: Heading | None
    text: str
    source: SourceRange


@dataclass(frozen=True, slots=True)
class ParsedMarkdown:
    """A parsed document and its source-addressable structures."""

    text: str
    headings: tuple[Heading, ...]
    sections: tuple[DocumentSection, ...]
    tables: tuple[HtmlTable, ...]


@dataclass(slots=True)
class _MutableTable:
    start_line: int
    start_column: int
    rows: list[tuple[str, ...]]
    current_row: list[str]
    cell_parts: list[str] | None = None


class _TableParser(HTMLParser):
    """Extract tables while retaining HTML source locations."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[HtmlTable] = []
        self._active: _MutableTable | None = None
        self._nested_depth = 0

    def handle_starttag(
        self,
        tag: str,
        _attrs: list[tuple[str, str | None]],
    ) -> None:
        tag = tag.casefold()
        line, column = self.getpos()
        if tag == "table":
            if self._active is None:
                self._active = _MutableTable(
                    start_line=line,
                    start_column=column + 1,
                    rows=[],
                    current_row=[],
                )
            else:
                self._nested_depth += 1
            return
        if self._active is None or self._nested_depth:
            return
        if tag == "tr":
            self._active.current_row = []
        elif tag in {"td", "th"}:
            self._active.cell_parts = []
        elif tag == "br" and self._active.cell_parts is not None:
            self._active.cell_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if (
            self._active is not None
            and not self._nested_depth
            and self._active.cell_parts is not None
        ):
            self._active.cell_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.casefold()
        if self._active is None:
            return
        if tag == "table" and self._nested_depth:
            self._nested_depth -= 1
            return
        if self._nested_depth:
            return
        if tag in {"td", "th"}:
            value = " ".join(
                "".join(self._active.cell_parts or []).split()
            )
            self._active.current_row.append(value)
            self._active.cell_parts = None
        elif tag == "tr" and self._active.current_row:
            self._active.rows.append(tuple(self._active.current_row))
            self._active.current_row = []
        elif tag == "table":
            line, column = self.getpos()
            rows = tuple(self._active.rows)
            text = "\n".join(" | ".join(row) for row in rows)
            self.tables.append(
                HtmlTable(
                    rows=rows,
                    text=text,
                    source=SourceRange(
                        start_line=self._active.start_line,
                        end_line=line,
                        start_column=self._active.start_column,
                        end_column=column + len("</table>") + 1,
                    ),
                )
            )
            self._active = None


def parse_markdown(text: str) -> ParsedMarkdown:
    """Parse headings, sections, and embedded HTML tables."""

    lines = text.splitlines()
    headings = _parse_headings(lines)
    sections = _build_sections(lines, headings)
    table_parser = _TableParser()
    table_parser.feed(text)
    table_parser.close()
    return ParsedMarkdown(
        text=text,
        headings=tuple(headings),
        sections=tuple(sections),
        tables=tuple(table_parser.tables),
    )


def _parse_headings(lines: list[str]) -> list[Heading]:
    headings: list[Heading] = []
    path: list[str] = []
    fence_marker: str | None = None
    for index, line in enumerate(lines):
        fence = _FENCE.match(line)
        if fence:
            marker = fence.group(1)
            if fence_marker is None:
                fence_marker = marker
            elif marker[0] == fence_marker[0] and (
                len(marker) >= len(fence_marker)
            ):
                fence_marker = None
            continue
        if fence_marker is not None:
            continue

        match = _ATX_HEADING.match(line)
        level: int | None = None
        title: str | None = None
        start_line = index + 1
        end_line = index + 1
        if match:
            level = len(match.group(1))
            title = match.group(2).strip()
        elif (
            index > 0
            and lines[index - 1].strip()
            and (setext := _SETEXT_HEADING.match(line))
        ):
            level = 1 if setext.group(1).startswith("=") else 2
            title = lines[index - 1].strip()
            start_line = index
            end_line = index + 1
        if level is None or title is None:
            continue
        path = path[: level - 1]
        path.append(title)
        headings.append(
            Heading(
                level=level,
                title=title,
                path=tuple(path),
                source=SourceRange(
                    start_line=start_line,
                    end_line=end_line,
                    end_column=len(line) + 1,
                ),
            )
        )
    return headings


def _build_sections(
    lines: list[str],
    headings: list[Heading],
) -> list[DocumentSection]:
    if not lines:
        return []
    sections: list[DocumentSection] = []
    first_heading_line = (
        headings[0].source.start_line if headings else len(lines) + 1
    )
    if first_heading_line > 1:
        _append_section(sections, None, lines, 1, first_heading_line - 1)
    for index, heading in enumerate(headings):
        content_start = heading.source.end_line + 1
        content_end = (
            headings[index + 1].source.start_line - 1
            if index + 1 < len(headings)
            else len(lines)
        )
        _append_section(
            sections,
            heading,
            lines,
            content_start,
            content_end,
        )
    return sections


def _append_section(
    sections: list[DocumentSection],
    heading: Heading | None,
    lines: list[str],
    start_line: int,
    end_line: int,
) -> None:
    if start_line > end_line:
        text = ""
        source_line = heading.source.end_line if heading else 1
        source = SourceRange(source_line, source_line)
    else:
        text = "\n".join(lines[start_line - 1 : end_line]).strip()
        source = SourceRange(
            start_line=start_line,
            end_line=end_line,
            end_column=len(lines[end_line - 1]) + 1,
        )
    sections.append(
        DocumentSection(heading=heading, text=text, source=source)
    )
