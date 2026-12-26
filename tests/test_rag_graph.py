"""Tests for bounded multi-standard RAG orchestration."""

from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.base import Base
from app.db.models import ProcessingStatus, Standard
from app.graphs.rag import (
    AnswerDraft,
    OpenAIRAGModel,
    RAGGraph,
    RouteDecision,
    StandardProfile,
    VerificationDecision,
)
from app.services.indexing import IndexChunk, SearchHit
from app.storage import LocalStorage


class StubRetriever:
    """Return one relevant chunk per selected standard."""

    def __init__(
        self,
        hits: dict[str, list[SearchHit]],
        notes: dict[tuple[str, str], list[IndexChunk]] | None = None,
    ) -> None:
        self._hits = hits
        self._notes = notes or {}
        self.queries: list[tuple[str, str]] = []

    def search(
        self,
        standard_id: str,
        query: str,
        top_k: int,
    ) -> list[SearchHit]:
        self.queries.append((standard_id, query))
        return self._hits.get(standard_id, [])[:top_k]

    def table_notes(
        self,
        standard_id: str,
        table_id: str,
    ) -> list[IndexChunk]:
        return list(self._notes.get((standard_id, table_id), []))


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
    *,
    kind: str = "text",
    table_id: str | None = None,
    chunk_id: str | None = None,
    text: str | None = None,
) -> SearchHit:
    chunk = IndexChunk(
        chunk_id=chunk_id or f"{standard_id}-{clause}",
        standard_id=standard_id,
        standard_name=standard_name,
        section=f"Раздел {clause}",
        clause=clause,
        text=text or f"Требование пункта {clause}.",
        source_start_line=1,
        source_end_line=2,
        kind=kind,
        table_id=table_id,
    )
    return SearchHit(
        chunk=chunk,
        score=score,
        dense_rank=1,
        lexical_rank=1,
    )


def _note_chunk(
    standard_id: str,
    standard_name: str,
    table_id: str,
    suffix: str,
) -> IndexChunk:
    return IndexChunk(
        chunk_id=f"{standard_id}-note-{suffix}",
        standard_id=standard_id,
        standard_name=standard_name,
        section="Таблица 2 > Примечания",
        clause=suffix,
        text=f"Примечание {suffix}.",
        source_start_line=10,
        source_end_line=11,
        kind="text",
        table_id=table_id,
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


class EvidenceModel(StubModel):
    """Keep retrieved evidence for assertions."""

    def __init__(self, standard_ids: tuple[str, ...]) -> None:
        super().__init__(standard_ids)
        self.evidence: tuple[SearchHit, ...] = ()

    def verify(
        self,
        query: str,
        evidence: tuple[SearchHit, ...],
    ) -> VerificationDecision:
        self.evidence = evidence
        return super().verify(query, evidence)


def test_found_table_row_appends_notes_beyond_evidence_limit(
    tmp_path: Path,
) -> None:
    session, settings, storage, standards = _parts(tmp_path)
    settings.rag_max_evidence = 1
    identifiers = tuple(standard.id for standard in standards)
    table_id = "table-1"
    notes = [
        _note_chunk(standards[0].id, standards[0].name, table_id, "1"),
        _note_chunk(standards[0].id, standards[0].name, table_id, "2"),
    ]
    retriever = StubRetriever(
        {
            standards[0].id: [
                _hit(
                    standards[0].id,
                    standards[0].name,
                    "2",
                    0.9,
                    kind="table",
                    table_id=table_id,
                    chunk_id=f"{standards[0].id}-row-a",
                    text="<table><tr><td>A</td></tr></table>",
                )
            ],
            standards[1].id: [
                _hit(standards[1].id, standards[1].name, "7.2", 0.1)
            ],
        },
        notes={(standards[0].id, table_id): notes},
    )
    model = EvidenceModel(identifiers)
    graph = RAGGraph(
        session,
        model,
        retriever,
        settings,
        storage,
    )

    result = graph.invoke("Какова нагрузка?")

    assert result.found
    evidence_ids = [hit.chunk.chunk_id for hit in model.evidence]
    assert evidence_ids[0] == f"{standards[0].id}-row-a"
    assert f"{standards[0].id}-note-1" in evidence_ids
    assert f"{standards[0].id}-note-2" in evidence_ids
    assert len(model.evidence) == 3
    citation_ids = [item.chunk_id for item in result.citations]
    assert f"{standards[0].id}-note-1" in citation_ids
    assert f"{standards[0].id}-note-2" in citation_ids
    row_citation = next(
        item
        for item in result.citations
        if item.chunk_id == f"{standards[0].id}-row-a"
    )
    assert "<td>A</td>" in row_citation.excerpt
    assert "Примечания:" in result.answer
    assert "Примечание 1." in result.answer
    assert "Примечание 2." in result.answer


def test_two_rows_of_one_table_attach_notes_once(
    tmp_path: Path,
) -> None:
    session, settings, storage, standards = _parts(tmp_path)
    settings.rag_max_evidence = 2
    identifiers = tuple(standard.id for standard in standards)
    table_id = "table-1"
    notes = [
        _note_chunk(standards[0].id, standards[0].name, table_id, "1"),
    ]
    retriever = StubRetriever(
        {
            standards[0].id: [
                _hit(
                    standards[0].id,
                    standards[0].name,
                    "2",
                    0.9,
                    kind="table",
                    table_id=table_id,
                    chunk_id=f"{standards[0].id}-row-a",
                    text="<table><tr><td>A</td></tr></table>",
                ),
                _hit(
                    standards[0].id,
                    standards[0].name,
                    "2",
                    0.8,
                    kind="table",
                    table_id=table_id,
                    chunk_id=f"{standards[0].id}-row-b",
                    text="<table><tr><td>B</td></tr></table>",
                ),
            ]
        },
        notes={(standards[0].id, table_id): notes},
    )
    model = EvidenceModel(identifiers)
    graph = RAGGraph(
        session,
        model,
        retriever,
        settings,
        storage,
    )

    result = graph.invoke("Какова нагрузка?")

    assert result.found
    evidence_ids = [hit.chunk.chunk_id for hit in model.evidence]
    assert evidence_ids.count(f"{standards[0].id}-note-1") == 1
    assert evidence_ids[:2] == [
        f"{standards[0].id}-row-a",
        f"{standards[0].id}-row-b",
    ]


class CiteAllRowsModel(EvidenceModel):
    """Cite every retrieved table row."""

    def answer(
        self,
        question: str,
        evidence: tuple[SearchHit, ...],
    ) -> AnswerDraft:
        return AnswerDraft(
            "Для вещества A нагрузка равна 12.",
            tuple(
                hit.chunk.chunk_id
                for hit in evidence
                if hit.chunk.kind == "table"
            ),
        )


def test_fragments_keep_only_the_asked_table_row(
    tmp_path: Path,
) -> None:
    session, settings, storage, standards = _parts(tmp_path)
    identifiers = tuple(standard.id for standard in standards)
    table_id = "table-1"
    retriever = StubRetriever(
        {
            standards[0].id: [
                _hit(
                    standards[0].id,
                    standards[0].name,
                    "2",
                    0.9,
                    kind="table",
                    table_id=table_id,
                    chunk_id=f"{standards[0].id}-row-a",
                    text=(
                        "<table><tr><th>Item</th></tr>"
                        "<tr><td>Акрилонитрил</td>"
                        "<td>2000</td></tr></table>"
                    ),
                ),
                _hit(
                    standards[0].id,
                    standards[0].name,
                    "2",
                    0.8,
                    kind="table",
                    table_id=table_id,
                    chunk_id=f"{standards[0].id}-row-b",
                    text=(
                        "<table><tr><th>Item</th></tr>"
                        "<tr><td>Аммиак</td>"
                        "<td>5000</td></tr></table>"
                    ),
                ),
            ]
        }
    )
    graph = RAGGraph(
        session,
        CiteAllRowsModel(identifiers),
        retriever,
        settings,
        storage,
    )

    result = graph.invoke(
        "Каковы классы для объектов с акрилонитрин?"
    )

    citation_ids = [item.chunk_id for item in result.citations]
    assert f"{standards[0].id}-row-a" in citation_ids
    assert f"{standards[0].id}-row-b" not in citation_ids
    assert "Акрилонитрил" in result.citations[0].excerpt
    assert "Аммиак" not in "".join(
        item.excerpt for item in result.citations
    )


def test_answer_instruction_keeps_original_formula_delimiters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, str] = {}

    def fake_parse(
        _self: OpenAIRAGModel,
        _response_format: type[object],
        instruction: str,
        _payload: object,
    ) -> SimpleNamespace:
        captured["instruction"] = instruction
        return SimpleNamespace(
            answer="ok",
            cited_chunk_ids=["chunk-1"],
        )

    monkeypatch.setattr(OpenAIRAGModel, "_parse", fake_parse)
    model = OpenAIRAGModel("test-key", "test-model")
    evidence = (_hit("std-1", "ГОСТ", "1", 1.0, text="$a+b$"),)

    draft = model.answer("Какова формула?", evidence)

    assert draft.answer == "ok"
    instruction = captured["instruction"]
    assert "original delimiters" in instruction
    assert "$...$" in instruction
    assert "$$...$$" in instruction
    assert "equation*" in instruction
    assert "gather*" in instruction
    assert "multline*" in instruction
    assert "Do not strip delimiters" in instruction
    assert "already marked formula" in instruction


_EXCERPT_FORMULAS = (
    "$E = mc^{2}$",
    "$$R = K W / W_T$$",
    r"\begin{equation}R = K\end{equation}",
    r"\begin{equation*}R = K\end{equation*}",
    r"\begin{gather}R = K\end{gather}",
    r"\begin{gather*}R = K\end{gather*}",
    r"\begin{multline}R = K\end{multline}",
    r"\begin{multline*}R = K\end{multline*}",
)


def _text_crossing_old_excerpt_limit(formula: str) -> str:
    prefix = "Радиус зоны разрушения: "
    padding = "я" * (490 - len(prefix))
    text = f"{prefix}{padding} {formula} Конец пункта."
    assert len(text) > 500
    assert formula not in text[:500]
    return text


@pytest.mark.parametrize("formula", _EXCERPT_FORMULAS)
def test_text_excerpt_keeps_formula_past_old_limit(
    tmp_path: Path,
    formula: str,
) -> None:
    session, settings, storage, standards = _parts(tmp_path)
    identifiers = tuple(standard.id for standard in standards)
    text = _text_crossing_old_excerpt_limit(formula)
    retriever = StubRetriever(
        {
            standards[0].id: [
                _hit(
                    standards[0].id,
                    standards[0].name,
                    "1.5.1",
                    0.9,
                    text=text,
                )
            ]
        }
    )
    graph = RAGGraph(
        session,
        StubModel(identifiers),
        retriever,
        settings,
        storage,
    )

    result = graph.invoke("Какова формула радиуса?")

    assert result.found
    assert len(result.citations) == 1
    excerpt = result.citations[0].excerpt
    assert excerpt == text
    assert formula in excerpt
    assert excerpt.endswith("Конец пункта.")


def test_table_excerpt_keeps_cell_formulas_whole(
    tmp_path: Path,
) -> None:
    session, settings, storage, standards = _parts(tmp_path)
    identifiers = tuple(standard.id for standard in standards)
    inline = "$E = mc^{2}$"
    display = "$$\nA = 0,4A_s + 0,4A_p\n$$"
    text = (
        "<table><tr><th>Item</th><th>Formula</th></tr>"
        f"<tr><td>A</td><td>{inline}</td></tr>"
        f"<tr><td>B</td><td>{display}</td></tr></table>"
    )
    retriever = StubRetriever(
        {
            standards[0].id: [
                _hit(
                    standards[0].id,
                    standards[0].name,
                    "2",
                    0.9,
                    kind="table",
                    table_id="table-1",
                    text=text,
                )
            ]
        }
    )
    graph = RAGGraph(
        session,
        StubModel(identifiers),
        retriever,
        settings,
        storage,
    )

    result = graph.invoke("Какова формула в таблице?")

    assert result.found
    excerpt = result.citations[0].excerpt
    assert excerpt == text
    assert inline in excerpt
    assert display in excerpt
    assert "<td>A</td>" in excerpt
    assert "<td>B</td>" in excerpt


def test_graph_searches_only_allowed_standards(tmp_path: Path) -> None:
    session, settings, storage, standards = _parts(tmp_path)
    identifiers = (standards[0].id,)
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
        allowed_standard_ids=identifiers,
    )

    assert result.found
    assert {item[0] for item in retriever.queries} == {standards[0].id}
    assert standards[1].id not in {
        citation.standard_id for citation in result.citations
    }
