"""Tests for ingestion metadata generation."""

import pytest

from app.graphs.ingestion import (
    ContentsItem,
    ContentsResult,
    KeywordResult,
    build_artifacts,
)
from app.parsers.markdown import Heading, ParsedMarkdown, parse_markdown


class StubEnricher:
    """Return predictable structured enrichment."""

    def generate_keywords(
        self,
        _document: ParsedMarkdown,
        seed_keywords: tuple[str, ...],
    ) -> KeywordResult:
        assert seed_keywords == ("прочность", "давление", "клапан")
        return KeywordResult(("материал", "ПРОЧНОСТЬ"))

    def normalize_contents(
        self,
        headings: tuple[Heading, ...],
    ) -> ContentsResult:
        return ContentsResult(
            tuple(
                ContentsItem(item.level, item.title.strip())
                for item in headings
            )
        )


def test_explicit_metadata_precedes_structured_enrichment() -> None:
    document = parse_markdown(
        """# Standard
## Ключевые слова
прочность, давление
## Термины и определения
клапан — устройство управления потоком
"""
    )

    artifacts = build_artifacts(document, StubEnricher())

    assert artifacts.keywords == (
        "прочность\nдавление\nклапан\nматериал\n"
    )
    assert artifacts.contents == (
        "- Standard\n"
        "  - Ключевые слова\n"
        "  - Термины и определения\n"
    )


def test_enricher_may_normalize_heading_text() -> None:
    class CleaningEnricher(StubEnricher):
        def generate_keywords(
            self,
            _document: ParsedMarkdown,
            _seed_keywords: tuple[str, ...],
        ) -> KeywordResult:
            return KeywordResult(())

        def normalize_contents(
            self,
            _headings: tuple[Heading, ...],
        ) -> ContentsResult:
            return ContentsResult(
                (
                    ContentsItem(
                        1,
                        "ГЛАВА III. ЗАКЛЮЧИТЕЛЬНЫЕ ПОЛОЖЕНИЯ",
                    ),
                    ContentsItem(
                        2,
                        "СТАТЬЯ 7. ТЕХНИЧЕСКИЕ УСТРОЙСТВА",
                    ),
                )
            )

    document = parse_markdown(
        "# **ГЛАВА III ЗАКЛЮЧИТЕЛЬНЫЕ ПОЛОЖЕНИЯ**\n"
        "## **СТАТЬЯ 7. ТЕХНИЧЕСКИЕ УСТРОЙСТВА**\n"
    )

    artifacts = build_artifacts(document, CleaningEnricher())

    assert artifacts.contents == (
        "- ГЛАВА III. ЗАКЛЮЧИТЕЛЬНЫЕ ПОЛОЖЕНИЯ\n"
        "  - СТАТЬЯ 7. ТЕХНИЧЕСКИЕ УСТРОЙСТВА\n"
    )


def test_enricher_may_unwrap_heading_markdown_link() -> None:
    class LinkEnricher(StubEnricher):
        def generate_keywords(
            self,
            _document: ParsedMarkdown,
            _seed_keywords: tuple[str, ...],
        ) -> KeywordResult:
            return KeywordResult(())

        def normalize_contents(
            self,
            _headings: tuple[Heading, ...],
        ) -> ContentsResult:
            return ContentsResult(
                (ContentsItem(1, "E-mail: ornd@safety.ru"),)
            )

    document = parse_markdown(
        "# E-mail: [ornd@safety.ru](http://www.mosexp.ru#)\n"
    )

    artifacts = build_artifacts(document, LinkEnricher())

    assert artifacts.contents == "- E-mail: ornd@safety.ru\n"


def test_enricher_cannot_invent_contents_entries() -> None:
    class InvalidEnricher(StubEnricher):
        def generate_keywords(
            self,
            _document: ParsedMarkdown,
            _seed_keywords: tuple[str, ...],
        ) -> KeywordResult:
            return KeywordResult(())

        def normalize_contents(
            self,
            _headings: tuple[Heading, ...],
        ) -> ContentsResult:
            return ContentsResult((ContentsItem(1, "Invented"),))

    document = parse_markdown("# Actual")

    with pytest.raises(ValueError, match="retain every actual heading"):
        build_artifacts(document, InvalidEnricher())


def test_contents_record_section_numbering_depth() -> None:
    document = parse_markdown(
        "1. Текст до заголовка.\n\n"
        "# 4. Требования\n\n"
        "1. Первый пункт.\n\n"
        "2. Второй пункт.\n\n"
        "# 5. Методы\n\n"
        "5.1. Первый метод.\n\n"
        "5.2. Второй метод.\n\n"
        "# Без номеров\n\n"
        "Обычный текст.\n"
    )

    artifacts = build_artifacts(document)

    assert artifacts.contents == (
        "preamble_depth=1\n"
        "- 4. Требования | depth=1\n"
        "- 5. Методы | depth=2\n"
        "- Без номеров\n"
    )


def test_numbering_depth_is_not_taken_from_the_enricher() -> None:
    class TitleEnricher(StubEnricher):
        def generate_keywords(
            self,
            _document: ParsedMarkdown,
            _seed_keywords: tuple[str, ...],
        ) -> KeywordResult:
            return KeywordResult(())

        def normalize_contents(
            self,
            _headings: tuple[Heading, ...],
        ) -> ContentsResult:
            return ContentsResult((ContentsItem(1, "Раздел"),))

    document = parse_markdown(
        "# Раздел\n\n"
        "1. Первый пункт.\n\n"
        "2. Второй пункт.\n"
    )

    artifacts = build_artifacts(document, TitleEnricher())

    assert artifacts.contents == "- Раздел | depth=1\n"
