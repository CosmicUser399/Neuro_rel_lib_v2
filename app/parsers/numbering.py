"""Clause depth shared by contents and structural chunking."""

import re
from collections.abc import Sequence

from app.parsers.formulas import (
    formula_spans,
    line_start_offsets,
    line_starts_inside_formula,
)
from app.parsers.markdown import (
    DocumentSection,
    HtmlTable,
    ParsedMarkdown,
)

_TRAILING_DOT_CLAUSE = re.compile(
    r"^(\d+(?:\.\d+)*)\.(?:[ \t]+|$)"
)
_BARE_DEEP_CLAUSE = re.compile(
    r"^(\d+(?:\.\d+){2,})(?:[ \t]+|$)"
)


def document_numbering(
    document: ParsedMarkdown,
) -> tuple[int, tuple[int, ...]]:
    """Return preamble depth and one depth per heading.

    Depth zero means the section body has no clause lines.
    """

    lines = document.text.splitlines()
    preamble_depth = 0
    depths: list[int] = []
    for section in document.sections:
        depth = _section_depth(
            _section_clause_lines(section, lines, document.tables)
        )
        if section.heading is None:
            preamble_depth = depth
        else:
            depths.append(depth)
    return preamble_depth, tuple(depths)


def chunk_boundaries(
    section: DocumentSection,
    lines: Sequence[str],
    tables: Sequence[HtmlTable],
) -> list[tuple[int, str]]:
    """Return clause lines that open a chunk in this section."""

    return _clause_cuts(
        _section_clause_lines(section, lines, tables)
    )


def clause_number(line: str) -> str | None:
    """Return a clause number that can open a chunk.

    The line must have no leading space or tab. Forms ``1.``,
    ``5.1.`` and ``8.3.2.`` qualify. ``2.5 МПа`` does not. A
    number with two or more dots may omit the final dot.
    """

    if not line or line[0] in " \t":
        return None
    match = _TRAILING_DOT_CLAUSE.match(line)
    if match is not None:
        return match.group(1)
    match = _BARE_DEEP_CLAUSE.match(line)
    if match is None:
        return None
    return match.group(1)


def _section_clause_lines(
    section: DocumentSection,
    lines: Sequence[str],
    tables: Sequence[HtmlTable],
) -> list[tuple[int, str]]:
    """Collect clause lines outside tables and formulas."""

    excluded = _excluded_lines(section, tables)
    found: list[tuple[int, str]] = []
    start = section.source.start_line
    end = min(section.source.end_line, len(lines))
    joined = "\n".join(lines)
    spans = formula_spans(joined)
    offsets = line_start_offsets(lines)
    for line_no in range(start, end + 1):
        if line_no in excluded:
            continue
        if line_no <= len(offsets) and line_starts_inside_formula(
            offsets[line_no - 1],
            spans,
        ):
            continue
        number = clause_number(lines[line_no - 1])
        if number is not None:
            found.append((line_no, number))
    return found


def _excluded_lines(
    section: DocumentSection,
    tables: Sequence[HtmlTable],
) -> set[int]:
    excluded: set[int] = set()
    for table in tables:
        if not _table_in_section(table, section):
            continue
        excluded.update(
            range(
                table.source.start_line,
                table.source.end_line + 1,
            )
        )
    return excluded


def _table_in_section(
    table: HtmlTable,
    section: DocumentSection,
) -> bool:
    return (
        section.source.start_line
        <= table.source.start_line
        <= section.source.end_line
    )


def _section_depth(clauses: Sequence[tuple[int, str]]) -> int:
    """Return the deepest clause level, or zero when absent."""

    if not clauses:
        return 0
    return max(_depth(number) for _, number in clauses)


def _clause_cuts(
    clauses: Sequence[tuple[int, str]],
) -> list[tuple[int, str]]:
    """Keep numbers at the section depth, plus their parents.

    A shallower number opens a chunk only when it is a strict
    prefix of a later number at that depth.
    """

    depth = _section_depth(clauses)
    if depth == 0:
        return []
    cuts: list[tuple[int, str]] = []
    for index, (line_no, number) in enumerate(clauses):
        if _depth(number) == depth or _prefixes_later(
            number,
            clauses[index + 1:],
            depth,
        ):
            cuts.append((line_no, number))
    return cuts


def _prefixes_later(
    number: str,
    later: Sequence[tuple[int, str]],
    depth: int,
) -> bool:
    return any(
        _depth(child) == depth and _is_strict_prefix(number, child)
        for _, child in later
    )


def _depth(number: str) -> int:
    return number.count(".") + 1


def _is_strict_prefix(parent: str, child: str) -> bool:
    parent_parts = parent.split(".")
    child_parts = child.split(".")
    if len(parent_parts) >= len(child_parts):
        return False
    return child_parts[:len(parent_parts)] == parent_parts
