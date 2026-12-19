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
class HtmlTableRow:
    """One HTML table row with original markup and coordinates."""

    cells: tuple[str, ...]
    html: str
    is_header: bool
    source: SourceRange


@dataclass(frozen=True, slots=True)
class HtmlTable:
    """A normalized HTML table embedded in Markdown."""

    rows: tuple[tuple[str, ...], ...]
    text: str
    source: SourceRange
    html: str = ""
    caption: str | None = None
    table_rows: tuple[HtmlTableRow, ...] = ()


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
class _RawRow:
    start_offset: int
    start_line: int
    start_column: int
    cells: list[str]
    has_th: bool
    in_thead: bool
    html: str = ""
    end_line: int = 0
    end_column: int = 1


@dataclass(slots=True)
class _MutableTable:
    start_offset: int
    start_line: int
    start_column: int
    rows: list[_RawRow]
    current_row: _RawRow | None = None
    cell_parts: list[str] | None = None
    in_thead: bool = False
    caption_start: int | None = None
    caption_html: str | None = None


class _TableParser(HTMLParser):
    """Extract tables while retaining HTML source locations."""

    def __init__(self, source: str) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[HtmlTable] = []
        self._source = source
        self._line_starts = _line_starts(source)
        self._active: _MutableTable | None = None
        self._nested_depth = 0

    def handle_starttag(
        self,
        tag: str,
        _attrs: list[tuple[str, str | None]],
    ) -> None:
        tag = tag.casefold()
        line, column = self.getpos()
        offset = _source_offset(self._line_starts, line, column)
        if tag == "table":
            if self._active is None:
                self._active = _MutableTable(
                    start_offset=offset,
                    start_line=line,
                    start_column=column + 1,
                    rows=[],
                )
            else:
                self._nested_depth += 1
            return
        if self._active is None or self._nested_depth:
            return
        if tag == "thead":
            self._active.in_thead = True
        elif tag == "caption":
            self._active.caption_start = offset
        elif tag == "tr":
            self._finish_row(offset, line, column + 1)
            self._active.current_row = _RawRow(
                start_offset=offset,
                start_line=line,
                start_column=column + 1,
                cells=[],
                has_th=False,
                in_thead=self._active.in_thead,
            )
        elif tag in {"td", "th"}:
            self._active.cell_parts = []
            if tag == "th" and self._active.current_row is not None:
                self._active.current_row.has_th = True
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
        line, column = self.getpos()
        offset = _source_offset(self._line_starts, line, column)
        end_offset = _tag_end(self._source, offset)
        if tag == "table" and self._nested_depth:
            self._nested_depth -= 1
            return
        if self._nested_depth:
            return
        if tag in {"td", "th"}:
            value = " ".join(
                "".join(self._active.cell_parts or []).split()
            )
            if self._active.current_row is not None:
                self._active.current_row.cells.append(value)
            self._active.cell_parts = None
        elif tag == "tr":
            self._finish_row(end_offset, line, column + 5)
        elif tag == "thead":
            self._finish_row(offset, line, column + 1)
            self._active.in_thead = False
        elif tag == "caption" and self._active.caption_start is not None:
            start = self._active.caption_start
            self._active.caption_html = self._source[start:end_offset]
            self._active.caption_start = None
        elif tag == "table":
            self._finish_row(offset, line, column + 1)
            raw_rows = tuple(self._active.rows)
            classified = _classify_rows(raw_rows)
            rows = tuple(row.cells for row in classified)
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
                    html=self._source[
                        self._active.start_offset:end_offset
                    ],
                    caption=self._active.caption_html,
                    table_rows=classified,
                )
            )
            self._active = None

    def _finish_row(
        self,
        end_offset: int,
        end_line: int,
        end_column: int,
    ) -> None:
        if self._active is None or self._active.current_row is None:
            return
        row = self._active.current_row
        if not row.cells and not row.html:
            self._active.current_row = None
            return
        row.html = self._source[row.start_offset:end_offset].strip()
        row.end_line = end_line
        row.end_column = max(end_column, 1)
        if row.cells:
            self._active.rows.append(row)
        self._active.current_row = None


def parse_markdown(text: str) -> ParsedMarkdown:
    """Parse headings, sections, and embedded HTML tables."""

    lines = text.splitlines()
    headings = _parse_headings(lines)
    sections = _build_sections(lines, headings)
    table_parser = _TableParser(text)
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


def _line_starts(text: str) -> list[int]:
    starts = [0]
    for index, char in enumerate(text):
        if char == "\n":
            starts.append(index + 1)
    return starts


def _source_offset(
    line_starts: list[int],
    line: int,
    column: int,
) -> int:
    if line < 1:
        return 0
    if line > len(line_starts):
        return line_starts[-1] if line_starts else 0
    return line_starts[line - 1] + max(column, 0)


def _tag_end(source: str, start: int) -> int:
    close = source.find(">", start)
    if close < 0:
        return len(source)
    return close + 1


def _classify_rows(
    rows: tuple[_RawRow, ...],
) -> tuple[HtmlTableRow, ...]:
    header_flags = _header_flags(rows)
    classified: list[HtmlTableRow] = []
    for row, is_header in zip(rows, header_flags, strict=True):
        classified.append(
            HtmlTableRow(
                cells=tuple(row.cells),
                html=row.html,
                is_header=is_header,
                source=SourceRange(
                    start_line=row.start_line,
                    end_line=row.end_line or row.start_line,
                    start_column=row.start_column,
                    end_column=row.end_column,
                ),
            )
        )
    return tuple(classified)


def _header_flags(rows: tuple[_RawRow, ...]) -> tuple[bool, ...]:
    if not rows:
        return ()
    if any(row.in_thead for row in rows):
        return tuple(row.in_thead for row in rows)
    flags = [False] * len(rows)
    index = 0
    while index < len(rows) and rows[index].has_th:
        flags[index] = True
        index += 1
    if index == 0:
        flags[0] = True
    return tuple(flags)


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
