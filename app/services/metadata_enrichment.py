"""Structured OpenAI enrichment for ingestion metadata."""

import json

from openai import OpenAI
from pydantic import BaseModel, Field

from app.graphs.ingestion import (
    ContentsItem,
    ContentsResult,
    KeywordResult,
)
from app.parsers.markdown import Heading, ParsedMarkdown

_MAX_DOCUMENT_CHARS = 100_000


class _KeywordPayload(BaseModel):
    keywords: list[str] = Field(default_factory=list, max_length=100)


class _ContentsPayloadItem(BaseModel):
    level: int = Field(ge=1, le=6)
    title: str


class _ContentsPayload(BaseModel):
    items: list[_ContentsPayloadItem]


class OpenAIMetadataEnricher:
    """Enrich metadata through schema-validated OpenAI responses."""

    def __init__(self, api_key: str, model: str) -> None:
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def generate_keywords(
        self,
        document: ParsedMarkdown,
        seed_keywords: tuple[str, ...],
    ) -> KeywordResult:
        """Generate additional search terms from document content."""

        seed_json = json.dumps(seed_keywords, ensure_ascii=False)
        completion = self._client.beta.chat.completions.parse(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract concise engineering search keywords. "
                        "Return only terms supported by the document. "
                        "Do not repeat the supplied seed terms."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Seed terms: {seed_json}\n\n"
                        f"Document:\n"
                        f"{document.text[:_MAX_DOCUMENT_CHARS]}"
                    ),
                },
            ],
            response_format=_KeywordPayload,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise ValueError("OpenAI returned no structured keywords.")
        return KeywordResult(tuple(parsed.keywords))

    def normalize_contents(
        self,
        headings: tuple[Heading, ...],
    ) -> ContentsResult:
        """Normalize heading text while retaining order and hierarchy."""

        source_items = [
            {"level": heading.level, "title": heading.title}
            for heading in headings
        ]
        completion = self._client.beta.chat.completions.parse(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Normalize heading whitespace and obvious OCR "
                        "noise. Keep every item, level, order, and meaning. "
                        "Never add or remove headings."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        source_items,
                        ensure_ascii=False,
                    ),
                },
            ],
            response_format=_ContentsPayload,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise ValueError("OpenAI returned no structured contents.")
        return ContentsResult(
            tuple(
                ContentsItem(level=item.level, title=item.title)
                for item in parsed.items
            )
        )

