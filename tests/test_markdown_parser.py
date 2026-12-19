"""Tests for structure-aware Markdown parsing."""

from app.parsers.markdown import parse_markdown


def test_parser_tracks_heading_hierarchy_and_ignores_fences() -> None:
    source = """# Standard

## 1 Scope
Body.

```markdown
# Not a heading
```

Terms and definitions
---------------------
term — meaning
"""

    document = parse_markdown(source)

    assert [heading.title for heading in document.headings] == [
        "Standard",
        "1 Scope",
        "Terms and definitions",
    ]
    assert document.headings[1].path == ("Standard", "1 Scope")
    assert document.headings[2].source.start_line == 10
    assert document.sections[1].text == "Body.\n\n```markdown\n" + (
        "# Not a heading\n```"
    )


def test_parser_extracts_html_table_with_coordinates() -> None:
    source = """# Values
<table>
  <tr><th>Name</th><th>Value</th></tr>
  <tr><td>Pressure</td><td>10 MPa</td></tr>
</table>
"""

    document = parse_markdown(source)

    assert document.tables[0].rows == (
        ("Name", "Value"),
        ("Pressure", "10 MPa"),
    )
    assert document.tables[0].text == (
        "Name | Value\nPressure | 10 MPa"
    )
    assert document.tables[0].source.start_line == 2
    assert document.tables[0].source.end_line == 5
    assert document.tables[0].html.startswith("<table>")
    assert document.tables[0].table_rows[0].is_header
    assert not document.tables[0].table_rows[1].is_header
    assert document.tables[0].table_rows[1].source.start_line == 4
    assert document.tables[0].table_rows[1].source.end_line == 4


def test_parser_keeps_html_header_spans_and_caption() -> None:
    source = """# Values
<table>
  <caption>Нагрузки</caption>
  <tr>
    <th rowspan="2">Item</th>
    <th colspan="2">Load</th>
  </tr>
  <tr>
    <th>Min</th>
    <th>Max</th>
  </tr>
  <tr>
    <td>A</td>
    <td>1</td>
    <td>2</td>
  </tr>
</table>
"""

    document = parse_markdown(source)
    table = document.tables[0]

    assert table.caption == "<caption>Нагрузки</caption>"
    assert [row.is_header for row in table.table_rows] == [
        True,
        True,
        False,
    ]
    assert 'rowspan="2"' in table.table_rows[0].html
    assert 'colspan="2"' in table.table_rows[0].html
    assert table.table_rows[2].source.start_line == 12
    assert table.table_rows[2].source.end_line == 16
    assert table.rows[2] == ("A", "1", "2")


def test_parser_treats_thead_rows_as_header() -> None:
    source = """# Values
<table>
  <thead>
    <tr><td>Name</td><td>Value</td></tr>
  </thead>
  <tbody>
    <tr><td>Pressure</td><td>10 MPa</td></tr>
  </tbody>
</table>
"""

    document = parse_markdown(source)
    table = document.tables[0]

    assert [row.is_header for row in table.table_rows] == [
        True,
        False,
    ]
    assert table.table_rows[0].source.start_line == 4
    assert table.table_rows[1].source.start_line == 7
