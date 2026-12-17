"""Tests for bounded multi-standard RAG orchestration."""

from pathlib import Path
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.base import Base
from app.db.models import ProcessingStatus, Standard
from app.graphs.rag import (
    AnswerDraft,
    RAGGraph,
    RouteDecision,
    StandardProfile,
    VerificationDecision,
)
from app.services.indexing import IndexChunk, SearchHit
from app.storage import LocalStorage


class StubRetriever:
    """Return one relevant chunk per selected standard."""

    def __init__(self, hits: dict[str, list[SearchHit]]) -> None:
        self._hits = hits
        self.queries: list[tuple[str, str]] = []

    def search(
        self,
        standard_id: str,
        query: str,
        top_k: int,
    ) -> list[SearchHit]:
        self.queries.append((standard_id, query))
        return self._hits.get(standard_id, [])[:top_k]


class StubModel:
    """Drive a successful two-standard graph execution."""

    def __init__(self, standard_ids: tuple[str, ...]) -> None:
        self._standard_ids = standard_ids

    def rewrite(
        self,
        question: str,
        history: tuple[str, ...],
        summary: str | None,
    ) -> str:
        if history:
            assert history == ("user: earlier",)
            assert summary == "Клапаны"
        return f"{question} давление"

    def route(
        self,
        query: str,
        profiles: tuple[StandardProfile, ...],
        limit: int,
    ) -> RouteDecision:
        assert {item.standard_id for item in profiles} == set(
            self._standard_ids
        )
        return RouteDecision(self._standard_ids[:limit], 0.9)

    def verify(
        self,
        query: str,
        evidence: tuple[SearchHit, ...],
    ) -> VerificationDecision:
        return VerificationDecision(bool(evidence), "supported")

    def answer(
        self,
        question: str,
        evidence: tuple[SearchHit, ...],
    ) -> AnswerDraft:
        return AnswerDraft(
            "Требования различаются.",
            (
                evidence[0].chunk.chunk_id,
                "invented-chunk",
                evidence[-1].chunk.chunk_id,
            ),
        )


class RetryModel(StubModel):
    """Force the graph through its single retry."""

    def verify(
        self,
        query: str,
        evidence: tuple[SearchHit, ...],
    ) -> VerificationDecision:
        return VerificationDecision(
            False,
            "insufficient",
            "расширенный запрос",
        )


def _hit(
    standard_id: str,
    standard_name: str,
    clause: str,
    score: float,
) -> SearchHit:
    chunk = IndexChunk(
        chunk_id=f"{standard_id}-{clause}",
        standard_id=standard_id,
        standard_name=standard_name,
        section=f"Раздел {clause}",
        clause=clause,
        text=f"Требование пункта {clause}.",
        source_start_line=1,
        source_end_line=2,
    )
    return SearchHit(
        chunk=chunk,
        score=score,
        dense_rank=1,
        lexical_rank=1,
    )


def _parts(
    tmp_path: Path,
) -> tuple[Session, Settings, LocalStorage, tuple[Standard, ...]]:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = Session(engine)
    standards = (
        Standard(
            id=str(uuid4()),
            name="ГОСТ A",
            source_filename="a.md",
            sha256="a" * 64,
            status=ProcessingStatus.READY,
        ),
        Standard(
            id=str(uuid4()),
            name="ГОСТ B",
            source_filename="b.md",
            sha256="b" * 64,
            status=ProcessingStatus.READY,
        ),
    )
    session.add_all(standards)
    session.commit()
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        database_url="sqlite://",
        rag_max_standards=2,
        rag_hits_per_standard=2,
        rag_max_evidence=4,
    )
    storage = LocalStorage(settings)
    for standard in standards:
        storage.write_artifact(
            standard.id,
            f"{Path(standard.source_filename).stem}_keywords.txt",
            "клапан\nдавление\n",
        )
    return session, settings, storage, standards


def test_graph_searches_multiple_standards_and_validates_citations(
    tmp_path: Path,
) -> None:
    session, settings, storage, standards = _parts(tmp_path)
    identifiers = tuple(standard.id for standard in standards)
    retriever = StubRetriever(
        {
            standards[0].id: [
                _hit(standards[0].id, standards[0].name, "4.1", 0.4)
            ],
            standards[1].id: [
                _hit(standards[1].id, standards[1].name, "7.2", 0.5)
            ],
        }
    )
    graph = RAGGraph(
        session,
        StubModel(identifiers),
        retriever,
        settings,
        storage,
    )

    result = graph.invoke(
        "Каковы требования?",
        ("user: earlier",),
        "Клапаны",
    )

    assert result.found
    assert {item[0] for item in retriever.queries} == set(identifiers)
    assert len(result.citations) == 2
    assert "invented-chunk" not in {
        citation.chunk_id for citation in result.citations
    }
    assert "ГОСТ A" in result.answer
    assert "п. 7.2" in result.answer
    assert [item["stage"] for item in result.trace] == [
        "analyze",
        "route",
        "search",
        "verify",
        "answer",
    ]


def test_graph_retries_once_then_returns_explicit_no_answer(
    tmp_path: Path,
) -> None:
    session, settings, storage, standards = _parts(tmp_path)
    identifiers = tuple(standard.id for standard in standards)
    retriever = StubRetriever(
        {
            standard.id: [
                _hit(standard.id, standard.name, "1", 0.1)
            ]
            for standard in standards
        }
    )
    graph = RAGGraph(
        session,
        RetryModel(identifiers),
        retriever,
        settings,
        storage,
    )

    result = graph.invoke("Нет ли требования?")

    assert not result.found
    assert result.citations == ()
    assert "недостаточно сведений" in result.answer
    assert len(retriever.queries) == 4
    assert {query for _identifier, query in retriever.queries} == {
        "Нет ли требования? давление",
        "расширенный запрос",
    }
    assert [item["stage"] for item in result.trace].count("expand") == 1
    assert [item["stage"] for item in result.trace].count("search") == 2
