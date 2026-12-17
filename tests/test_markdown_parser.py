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
