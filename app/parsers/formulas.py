"""Locate complete LaTeX formula spans in source text."""

import re
from collections.abc import Sequence

_ENVIRONMENT_OPEN = re.compile(
    r"\\begin\{(equation\*|equation|gather\*|gather|"
    r"multline\*|multline)\}"
)


def formula_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Return half-open spans of closed formulas.

    Display environments and ``$$...$$`` are recognized before
    inline ``$...$``. An escaped ``\\$`` is not a delimiter.
    An unclosed opener is ordinary text.
    """

    spans: list[tuple[int, int]] = []
    index = 0
    length = len(text)
    while index < length:
        if _is_escaped(text, index):
            index += 1
            continue
        opened = _environment_at(text, index)
        if opened is not None:
            name, open_end = opened
            close_end = _environment_close(text, open_end, name)
            if close_end is None:
                index = open_end
                continue
            spans.append((index, close_end))
            index = close_end
            continue
        if text.startswith("$$", index):
            close = _find_double_dollar(text, index + 2)
            if close is None:
                index += 2
                continue
            spans.append((index, close + 2))
            index = close + 2
            continue
        if text[index] == "$":
            close = _find_single_dollar(text, index + 1)
            if close is None:
                index += 1
                continue
            spans.append((index, close + 1))
            index = close + 1
            continue
        index += 1
    return tuple(spans)


def span_containing(
    position: int,
    spans: Sequence[tuple[int, int]],
) -> tuple[int, int] | None:
    """Return the span whose interior contains ``position``."""

    for start, end in spans:
        if start < position < end:
            return start, end
        if position < start:
            return None
    return None


def snap_cut_end(
    position: int,
    spans: Sequence[tuple[int, int]],
) -> int:
    """Move an exclusive cut to the end of a split formula."""

    span = span_containing(position, spans)
    if span is None:
        return position
    return span[1]


def snap_overlap_start(
    position: int,
    spans: Sequence[tuple[int, int]],
) -> int:
    """Move an overlap start off a formula fragment."""

    span = span_containing(position, spans)
    if span is None:
        return position
    return span[1]


def range_inside_formula(
    start: int,
    end: int,
    spans: Sequence[tuple[int, int]],
) -> bool:
    """Return whether ``[start, end)`` overlaps a formula."""

    for span_start, span_end in spans:
        if start < span_end and end > span_start:
            return True
        if end <= span_start:
            return False
    return False


def line_starts_inside_formula(
    offset: int,
    spans: Sequence[tuple[int, int]],
) -> bool:
    """Return whether a line start lies inside a formula."""

    return span_containing(offset, spans) is not None


def line_start_offsets(lines: Sequence[str]) -> list[int]:
    """Return start offsets of ``lines`` joined by newlines."""

    offsets: list[int] = []
    cursor = 0
    for line in lines:
        offsets.append(cursor)
        cursor += len(line) + 1
    return offsets


def _environment_at(
    text: str,
    index: int,
) -> tuple[str, int] | None:
    match = _ENVIRONMENT_OPEN.match(text, index)
    if match is None:
        return None
    return match.group(1), match.end()


def _environment_close(
    text: str,
    start: int,
    name: str,
) -> int | None:
    closer = f"\\end{{{name}}}"
    found = text.find(closer, start)
    if found < 0:
        return None
    return found + len(closer)


def _find_double_dollar(text: str, start: int) -> int | None:
    index = start
    while index < len(text) - 1:
        if text.startswith("$$", index) and not _is_escaped(
            text,
            index,
        ):
            return index
        index += 1
    return None


def _find_single_dollar(text: str, start: int) -> int | None:
    index = start
    while index < len(text):
        if text[index] != "$" or _is_escaped(text, index):
            index += 1
            continue
        if text.startswith("$$", index):
            index += 2
            continue
        return index
    return None


def _is_escaped(text: str, index: int) -> bool:
    slashes = 0
    cursor = index - 1
    while cursor >= 0 and text[cursor] == "\\":
        slashes += 1
        cursor -= 1
    return slashes % 2 == 1
