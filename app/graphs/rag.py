"""Bounded multi-standard RAG workflow with source-safe citations."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict, TypeVar, cast

from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.db.models import ProcessingStatus, Standard
from app.services.indexing import (
    IndexChunk,
    IndexingService,
    IndexNotReadyError,
    SearchHit,
)
from app.storage import LocalStorage

_NO_ANSWER = (
    "В доступном корпусе стандартов недостаточно сведений для "
    "обоснованного ответа."
)
_MAX_PROFILE_CHARS = 12_000
_MAX_HISTORY_MESSAGES = 8
_PayloadT = TypeVar("_PayloadT", bound=BaseModel)
_TABLE_ROW = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.I | re.S)
_TABLE_CELL = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.I | re.S)
_HTML_TAG = re.compile(r"<[^>]+>")
_TOKEN = re.compile(r"[\w]+(?:[.-][\w]+)*", re.UNICODE)


@dataclass(frozen=True, slots=True)
class StandardProfile:
    """Search-routing metadata for one ready standard."""

    standard_id: str
    name: str
    keywords: str
    contents: str


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Structured standard selection returned by a model."""

    standard_ids: tuple[str, ...]
    confidence: float
    reason: str = ""


@dataclass(frozen=True, slots=True)
class VerificationDecision:
    """Evidence sufficiency result."""

    sufficient: bool
    reason: str
    expanded_query: str | None = None


@dataclass(frozen=True, slots=True)
class AnswerDraft:
    """Grounded prose and the chunks that support it."""

    answer: str
    cited_chunk_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RAGCitation:
    """A citation constructed exclusively from retrieved metadata."""

    chunk_id: str
    standard_id: str
    standard_name: str
    section: str
    clause: str | None
    excerpt: str


@dataclass(frozen=True, slots=True)
class RAGResult:
    """Public result of a graph invocation."""

    answer: str
    citations: tuple[RAGCitation, ...]
    selected_standard_ids: tuple[str, ...]
    trace: tuple[dict[str, object], ...]
    found: bool


class RAGModel(Protocol):
    """LLM boundary used by the workflow."""

    def rewrite(
        self,
        question: str,
        history: tuple[str, ...],
        summary: str | None,
    ) -> str:
        """Return a standalone retrieval query."""

    def route(
        self,
        query: str,
        profiles: tuple[StandardProfile, ...],
        limit: int,
    ) -> RouteDecision:
        """Select likely standards from the supplied profiles."""

    def verify(
        self,
        query: str,
        evidence: tuple[SearchHit, ...],
    ) -> VerificationDecision:
        """Decide whether evidence is sufficient for an answer."""

    def answer(
        self,
        question: str,
        evidence: tuple[SearchHit, ...],
    ) -> AnswerDraft:
        """Answer using evidence and identify supporting chunk IDs."""


class Retriever(Protocol):
    """Thread-safe retrieval boundary."""

    def search(
        self,
        standard_id: str,
        query: str,
        top_k: int,
    ) -> list[SearchHit]:
        """Search one standard index."""

    def table_notes(
        self,
        standard_id: str,
        table_id: str,
    ) -> list[IndexChunk]:
        """Load note chunks that belong to one table."""


class _IndexingRetriever:
    """Create an isolated database session for each parallel search."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        storage: LocalStorage,
    ) -> None:
        self._sessions = sessionmaker(
            bind=session.get_bind(),
            expire_on_commit=False,
        )
        self._settings = settings
        self._storage = storage

    def search(
        self,
        standard_id: str,
        query: str,
        top_k: int,
    ) -> list[SearchHit]:
        """Search through a worker-local SQLAlchemy session."""

        with self._sessions() as session:
            service = IndexingService(
                session,
                self._settings,
                self._storage,
            )
            return service.search(standard_id, query, top_k)

    def table_notes(
        self,
        standard_id: str,
        table_id: str,
    ) -> list[IndexChunk]:
        """Load table notes through a worker-local session."""

        with self._sessions() as session:
            service = IndexingService(
                session,
                self._settings,
                self._storage,
            )
            return service.table_notes(standard_id, table_id)


class _RAGState(TypedDict, total=False):
    question: str
    history: tuple[str, ...]
    summary: str | None
    profiles: tuple[StandardProfile, ...]
    query: str
    selected_ids: tuple[str, ...]
    evidence: tuple[SearchHit, ...]
    retry_count: int
    verification: VerificationDecision
    result: RAGResult
    trace: tuple[dict[str, object], ...]


class _CompiledGraph(Protocol):
    """Typed subset of a compiled LangGraph used by this service."""

    def invoke(self, state: _RAGState) -> _RAGState:
        """Run the graph to completion."""


class _RewritePayload(BaseModel):
    query: str


class _RoutePayload(BaseModel):
    standard_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class _VerificationPayload(BaseModel):
    sufficient: bool
    reason: str
    expanded_query: str | None = None


class _AnswerPayload(BaseModel):
    answer: str
    cited_chunk_ids: list[str] = Field(default_factory=list)


class OpenAIRAGModel:
    """Schema-validated OpenAI implementation of the graph model."""

    def __init__(self, api_key: str, model: str) -> None:
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def rewrite(
        self,
        question: str,
        history: tuple[str, ...],
        summary: str | None,
    ) -> str:
        """Rewrite a contextual question as a standalone query."""

        payload = {
            "question": question,
            "summary": summary,
            "recent_messages": history[-_MAX_HISTORY_MESSAGES:],
        }
        parsed = self._parse(
            _RewritePayload,
            (
                "Rewrite the engineering question as a standalone search "
                "query. Preserve clause numbers, symbols, and exact terms."
            ),
            payload,
        )
        return parsed.query.strip() or question

    def route(
        self,
        query: str,
        profiles: tuple[StandardProfile, ...],
        limit: int,
    ) -> RouteDecision:
        """Select standards without inventing identifiers."""

        payload = {
            "query": query,
            "limit": limit,
            "standards": [
                {
                    "standard_id": item.standard_id,
                    "name": item.name,
                    "keywords": item.keywords,
                    "contents": item.contents,
                }
                for item in profiles
            ],
        }
        parsed = self._parse(
            _RoutePayload,
            (
                "Select at most limit relevant engineering standards. "
                "Use only supplied standard_id values. Confidence is the "
                "confidence that this selection does not omit a relevant "
                "standard."
            ),
            payload,
        )
        return RouteDecision(
            tuple(parsed.standard_ids),
            parsed.confidence,
            parsed.reason,
        )

    def verify(
        self,
        query: str,
        evidence: tuple[SearchHit, ...],
    ) -> VerificationDecision:
        """Assess whether chunks directly support a complete answer."""

        parsed = self._parse(
            _VerificationPayload,
            (
                "Determine whether the evidence directly and sufficiently "
                "answers the query. If not, provide one improved search "
                "query. Never use outside knowledge."
            ),
            {
                "query": query,
                "evidence": _serialize_evidence(evidence),
            },
        )
        return VerificationDecision(
            parsed.sufficient,
            parsed.reason,
            parsed.expanded_query,
        )

    def answer(
        self,
        question: str,
        evidence: tuple[SearchHit, ...],
    ) -> AnswerDraft:
        """Generate grounded prose and supporting chunk identifiers."""

        parsed = self._parse(
            _AnswerPayload,
            (
                "Answer only from supplied evidence. State conflicts "
                "explicitly. If table notes are present, add the relevant "
                "note comments after the table answer. Return every "
                "chunk_id that directly supports the answer. Do not "
                "invent references. Copy every table cell number, range, "
                "bound, and inequality exactly as written in the "
                "evidence. Do not round, convert, interpolate, or "
                "rewrite values such as changing 'менее 200' to '199' "
                "or 'до 199'. Keep original decimal separators. Add "
                "units of measurement from the table header, caption, "
                "or nearby evidence wherever a quantity is stated. "
                "Copy every formula from the evidence together with "
                "its original delimiters. Preserve $...$, $$...$$, "
                "equation, equation*, gather, gather*, multline, and "
                "multline*. Do not paraphrase a formula in words when "
                "the question asks for the formula itself or a "
                "calculation based on it. Do not strip delimiters and "
                "do not change one environment into another. Do not "
                "wrap an already marked formula again. Leave "
                "explanations around a formula as ordinary text."
            ),
            {
                "question": question,
                "evidence": _serialize_evidence(evidence),
            },
        )
        return AnswerDraft(
            parsed.answer,
            tuple(parsed.cited_chunk_ids),
        )

    def _parse(
        self,
        response_format: type[_PayloadT],
        instruction: str,
        payload: object,
    ) -> _PayloadT:
        completion = self._client.beta.chat.completions.parse(
            model=self._model,
            messages=[
                {"role": "system", "content": instruction},
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False),
                },
            ],
            response_format=response_format,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise ValueError("OpenAI returned no structured RAG result.")
        return parsed


class RAGGraph:
    """Compile and run the bounded LangGraph RAG workflow."""

    def __init__(
        self,
        session: Session,
        model: RAGModel | None = None,
        retriever: Retriever | None = None,
        settings: Settings | None = None,
        storage: LocalStorage | None = None,
    ) -> None:
        self._session = session
        self._settings = settings or get_settings()
        self._storage = storage or LocalStorage(self._settings)
        self._model = model or self._openai_model()
        self._retriever = retriever or _IndexingRetriever(
            session,
            self._settings,
            self._storage,
        )
        self._graph = self._build_graph()

    def invoke(
        self,
        question: str,
        history: tuple[str, ...] = (),
        summary: str | None = None,
        allowed_standard_ids: tuple[str, ...] | None = None,
    ) -> RAGResult:
        """Run one question through routing, retrieval, and grounding."""

        cleaned = " ".join(question.split())
        if not cleaned:
            raise ValueError("Question cannot be empty.")
        profiles = self._load_profiles(allowed_standard_ids)
        if not profiles:
            return RAGResult(
                answer=_NO_ANSWER,
                citations=(),
                selected_standard_ids=(),
                trace=({"stage": "route", "reason": "no_ready_standards"},),
                found=False,
            )
        final = self._graph.invoke(
            {
                "question": cleaned,
                "history": history[-_MAX_HISTORY_MESSAGES:],
                "summary": summary,
                "profiles": profiles,
                "retry_count": 0,
                "trace": (),
            }
        )
        return final["result"]

    def _build_graph(self) -> _CompiledGraph:
        workflow = StateGraph(_RAGState)
        workflow.add_node("analyze", self._analyze)
        workflow.add_node("route", self._route)
        workflow.add_node("search", self._search)
        workflow.add_node("verify", self._verify)
        workflow.add_node("expand", self._expand)
        workflow.add_node("answer", self._answer)
        workflow.add_node("not_found", self._not_found)
        workflow.add_edge(START, "analyze")
        workflow.add_edge("analyze", "route")
        workflow.add_edge("route", "search")
        workflow.add_edge("search", "verify")
        workflow.add_conditional_edges(
            "verify",
            self._after_verify,
            {
                "answer": "answer",
                "expand": "expand",
                "not_found": "not_found",
            },
        )
        workflow.add_edge("expand", "route")
        workflow.add_edge("answer", END)
        workflow.add_edge("not_found", END)
        return cast(_CompiledGraph, workflow.compile())

    def _analyze(self, state: _RAGState) -> dict[str, object]:
        query = self._model.rewrite(
            state["question"],
            state["history"],
            state["summary"],
        )
        return {
            "query": query,
            "trace": _trace(
                state,
                "analyze",
                query=query,
            ),
        }

    def _route(self, state: _RAGState) -> dict[str, object]:
        profiles = state["profiles"]
        limit = min(self._settings.rag_max_standards, len(profiles))
        if state["retry_count"]:
            selected = tuple(
                profile.standard_id for profile in profiles[:limit]
            )
            reason = "retry_fallback"
            confidence = 0.0
        else:
            decision = self._model.route(
                state["query"],
                profiles,
                limit,
            )
            allowed = {profile.standard_id for profile in profiles}
            selected = tuple(
                dict.fromkeys(
                    identifier
                    for identifier in decision.standard_ids
                    if identifier in allowed
                )
            )[:limit]
            confidence = decision.confidence
            reason = decision.reason
            if (
                not selected
                or confidence < self._settings.rag_route_confidence
            ):
                selected = tuple(
                    profile.standard_id for profile in profiles[:limit]
                )
                reason = "low_confidence_fallback"
        return {
            "selected_ids": selected,
            "trace": _trace(
                state,
                "route",
                standard_ids=list(selected),
                confidence=confidence,
                reason=reason,
            ),
        }

    def _search(self, state: _RAGState) -> dict[str, object]:
        selected = state["selected_ids"]
        hits: list[SearchHit] = []
        failures: dict[str, str] = {}
        workers = max(1, min(len(selected), self._settings.rag_max_standards))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                identifier: executor.submit(
                    self._retriever.search,
                    identifier,
                    state["query"],
                    self._settings.rag_hits_per_standard,
                )
                for identifier in selected
            }
            for identifier, future in futures.items():
                try:
                    hits.extend(future.result())
                except IndexNotReadyError:
                    failures[identifier] = "index_not_ready"
        merged = _merge_evidence(
            hits,
            self._settings.rag_max_evidence,
        )
        evidence = _attach_table_notes(
            merged,
            self._retriever,
        )
        return {
            "evidence": evidence,
            "trace": _trace(
                state,
                "search",
                evidence_count=len(evidence),
                failures=failures,
            ),
        }

    def _verify(self, state: _RAGState) -> dict[str, object]:
        evidence = state["evidence"]
        decision = (
            self._model.verify(state["query"], evidence)
            if evidence
            else VerificationDecision(
                False,
                "no_evidence",
                state["query"],
            )
        )
        return {
            "verification": decision,
            "trace": _trace(
                state,
                "verify",
                sufficient=decision.sufficient,
                reason=decision.reason,
            ),
        }

    @staticmethod
    def _after_verify(state: _RAGState) -> str:
        if state["verification"].sufficient and state["evidence"]:
            return "answer"
        if state["retry_count"] == 0:
            return "expand"
        return "not_found"

    def _expand(self, state: _RAGState) -> dict[str, object]:
        expanded = state["verification"].expanded_query
        query = expanded.strip() if expanded else state["query"]
        return {
            "query": query,
            "retry_count": 1,
            "trace": _trace(state, "expand", query=query),
        }

    def _answer(self, state: _RAGState) -> dict[str, object]:
        draft = self._model.answer(
            state["question"],
            state["evidence"],
        )
        citations = _validated_citations(
            draft.cited_chunk_ids,
            state["evidence"],
            state["question"],
            draft.answer,
        )
        if not citations or not draft.answer.strip():
            return self._not_found(state)
        answer = _render_answer(
            _answer_with_notes(
                draft.answer,
                citations,
                state["evidence"],
            ),
            citations,
        )
        trace = _trace(
            state,
            "answer",
            cited_chunk_ids=[
                citation.chunk_id for citation in citations
            ],
        )
        return {
            "trace": trace,
            "result": RAGResult(
                answer=answer,
                citations=citations,
                selected_standard_ids=state["selected_ids"],
                trace=trace,
                found=True,
            ),
        }

    def _not_found(self, state: _RAGState) -> dict[str, object]:
        trace = _trace(state, "not_found")
        return {
            "trace": trace,
            "result": RAGResult(
                answer=_NO_ANSWER,
                citations=(),
                selected_standard_ids=state.get("selected_ids", ()),
                trace=trace,
                found=False,
            ),
        }

    def _load_profiles(
        self,
        allowed_standard_ids: tuple[str, ...] | None = None,
    ) -> tuple[StandardProfile, ...]:
        statement = select(Standard).order_by(
            Standard.created_at.desc(),
            Standard.id,
        )
        if allowed_standard_ids is not None:
            if not allowed_standard_ids:
                return ()
            statement = statement.where(
                Standard.id.in_(allowed_standard_ids)
            )
        else:
            statement = statement.where(
                Standard.status.in_(
                    (
                        ProcessingStatus.READY,
                        ProcessingStatus.STALE,
                    )
                )
            )
        standards = self._session.scalars(statement)
        return tuple(self._profile(standard) for standard in standards)

    def _profile(self, standard: Standard) -> StandardProfile:
        directory = self._storage.standard_dir("artifacts", standard.id)
        base_name = Path(standard.source_filename).stem
        return StandardProfile(
            standard_id=standard.id,
            name=standard.name,
            keywords=_read_profile(
                directory / f"{base_name}_keywords.txt"
            ),
            contents=_read_profile(
                directory / f"{base_name}_contents.txt"
            ),
        )

    def _openai_model(self) -> RAGModel:
        if not self._settings.openai_api_key:
            raise ValueError("APP_OPENAI_API_KEY is required for RAG.")
        return OpenAIRAGModel(
            self._settings.openai_api_key,
            self._settings.rag_model,
        )


def _merge_evidence(
    hits: list[SearchHit],
    limit: int,
) -> tuple[SearchHit, ...]:
    best: dict[str, SearchHit] = {}
    for hit in hits:
        current = best.get(hit.chunk.chunk_id)
        if current is None or hit.score > current.score:
            best[hit.chunk.chunk_id] = hit
    ranked = sorted(
        best.values(),
        key=lambda hit: (-hit.score, hit.chunk.chunk_id),
    )
    return tuple(ranked[:limit])


def _attach_table_notes(
    evidence: tuple[SearchHit, ...],
    retriever: Retriever,
) -> tuple[SearchHit, ...]:
    """Append notes of retrieved table rows beyond the evidence cap."""

    seen = {hit.chunk.chunk_id for hit in evidence}
    extra: list[SearchHit] = []
    requested: set[tuple[str, str]] = set()
    for hit in evidence:
        table_id = hit.chunk.table_id
        if hit.chunk.kind != "table" or table_id is None:
            continue
        key = (hit.chunk.standard_id, table_id)
        if key in requested:
            continue
        requested.add(key)
        for chunk in retriever.table_notes(
            hit.chunk.standard_id,
            table_id,
        ):
            if chunk.chunk_id in seen:
                continue
            seen.add(chunk.chunk_id)
            extra.append(
                SearchHit(
                    chunk=chunk,
                    score=0.0,
                    dense_rank=None,
                    lexical_rank=None,
                )
            )
    return (*evidence, *extra)


def _validated_citations(
    requested_ids: tuple[str, ...],
    evidence: tuple[SearchHit, ...],
    question: str,
    answer: str,
) -> tuple[RAGCitation, ...]:
    by_id = {hit.chunk.chunk_id: hit.chunk for hit in evidence}
    citations: list[RAGCitation] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    for identifier in requested_ids:
        chunk = by_id.get(identifier)
        if chunk is None or identifier in seen_ids:
            continue
        if chunk.text in seen_texts:
            continue
        seen_ids.add(identifier)
        seen_texts.add(chunk.text)
        citations.append(_citation_from_chunk(chunk))
    citations = _filter_unrelated_table_rows(
        citations,
        evidence,
        question,
        answer,
    )
    seen_ids = {citation.chunk_id for citation in citations}
    citations = _append_cited_table_notes(
        citations,
        evidence,
        seen_ids,
    )
    return tuple(citations)


def _citation_excerpt(chunk: IndexChunk) -> str:
    """Return the full chunk text as the citation excerpt."""

    return chunk.text


def _citation_from_chunk(chunk: IndexChunk) -> RAGCitation:
    return RAGCitation(
        chunk_id=chunk.chunk_id,
        standard_id=chunk.standard_id,
        standard_name=chunk.standard_name,
        section=chunk.section,
        clause=chunk.clause,
        excerpt=_citation_excerpt(chunk),
    )


def _append_cited_table_notes(
    citations: list[RAGCitation],
    evidence: tuple[SearchHit, ...],
    seen_ids: set[str],
) -> list[RAGCitation]:
    """Add notes of cited table rows to the fragment list."""

    by_id = {hit.chunk.chunk_id: hit.chunk for hit in evidence}
    cited_tables: set[tuple[str, str]] = set()
    for citation in citations:
        chunk = by_id.get(citation.chunk_id)
        if (
            chunk is None
            or chunk.kind != "table"
            or chunk.table_id is None
        ):
            continue
        cited_tables.add((chunk.standard_id, chunk.table_id))
    if not cited_tables:
        return citations
    extra: list[RAGCitation] = []
    for hit in evidence:
        chunk = hit.chunk
        key = (chunk.standard_id, chunk.table_id)
        if (
            chunk.kind != "text"
            or chunk.table_id is None
            or key not in cited_tables
            or chunk.chunk_id in seen_ids
        ):
            continue
        seen_ids.add(chunk.chunk_id)
        extra.append(_citation_from_chunk(chunk))
    return [*citations, *extra]


def _filter_unrelated_table_rows(
    citations: list[RAGCitation],
    evidence: tuple[SearchHit, ...],
    question: str,
    answer: str,
) -> list[RAGCitation]:
    """Keep table-row fragments that match the question or answer."""

    by_id = {hit.chunk.chunk_id: hit.chunk for hit in evidence}
    table_citations = [
        citation
        for citation in citations
        if (
            (chunk := by_id.get(citation.chunk_id)) is not None
            and chunk.kind == "table"
        )
    ]
    if not table_citations:
        return citations
    matched_ids = {
        citation.chunk_id
        for citation in table_citations
        if _table_row_matches(
            by_id[citation.chunk_id],
            question,
            answer,
        )
    }
    if not matched_ids:
        return citations
    return [
        citation
        for citation in citations
        if (
            (chunk := by_id.get(citation.chunk_id)) is None
            or chunk.kind != "table"
            or citation.chunk_id in matched_ids
        )
    ]


def _table_row_matches(
    chunk: IndexChunk,
    question: str,
    answer: str,
) -> bool:
    label = _table_row_label(chunk.text)
    if not label:
        return False
    return _label_matches(label, question) or _label_matches(
        label,
        answer,
    )


def _table_row_label(text: str) -> str:
    rows = _TABLE_ROW.findall(text)
    if not rows:
        return ""
    cells = _TABLE_CELL.findall(rows[-1])
    if not cells:
        return ""
    return " ".join(_HTML_TAG.sub(" ", cells[0]).split())


def _label_matches(label: str, text: str) -> bool:
    normalized_label = " ".join(label.casefold().split())
    normalized_text = " ".join(text.casefold().split())
    if not normalized_label or not normalized_text:
        return False
    if normalized_label in normalized_text:
        return True
    label_tokens = _TOKEN.findall(normalized_label)
    text_tokens = _TOKEN.findall(normalized_text)
    if not label_tokens or not text_tokens:
        return False
    return all(
        any(
            _tokens_close(label_token, text_token)
            for text_token in text_tokens
        )
        for label_token in label_tokens
    )


def _tokens_close(left: str, right: str) -> bool:
    if left == right:
        return True
    if min(len(left), len(right)) < 6:
        return False
    return _edit_distance(left, right) <= 1


def _edit_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            replace_cost = previous[j - 1] + (
                0 if left_char == right_char else 1
            )
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def _note_body(text: str) -> str:
    parts = text.split("\n\n", 1)
    if len(parts) == 2:
        return parts[1].strip()
    return text.strip()


def _answer_with_notes(
    answer: str,
    citations: tuple[RAGCitation, ...],
    evidence: tuple[SearchHit, ...],
) -> str:
    """Append cited table notes to the chat answer."""

    by_id = {hit.chunk.chunk_id: hit.chunk for hit in evidence}
    notes: list[str] = []
    for citation in citations:
        chunk = by_id.get(citation.chunk_id)
        if (
            chunk is None
            or chunk.kind != "text"
            or chunk.table_id is None
        ):
            continue
        body = _note_body(chunk.text)
        if body and body not in answer and body not in notes:
            notes.append(body)
    if not notes:
        return answer
    return answer.rstrip() + "\n\nПримечания:\n" + "\n".join(notes)


def _render_answer(
    answer: str,
    citations: tuple[RAGCitation, ...],
) -> str:
    sources: list[str] = []
    seen: set[tuple[str, str, str | None]] = set()
    for citation in citations:
        source_key = (
            citation.standard_id,
            citation.section,
            citation.clause,
        )
        if source_key in seen:
            continue
        seen.add(source_key)
        clause = f", п. {citation.clause}" if citation.clause else ""
        sources.append(
            f"[{len(sources) + 1}] {citation.standard_name} — "
            f"{citation.section}{clause}"
        )
    return f"{answer.strip()}\n\nИсточники:\n" + "\n".join(sources)


def _serialize_evidence(
    evidence: tuple[SearchHit, ...],
) -> list[dict[str, object]]:
    return [
        {
            "chunk_id": hit.chunk.chunk_id,
            "standard": hit.chunk.standard_name,
            "section": hit.chunk.section,
            "clause": hit.chunk.clause,
            "text": hit.chunk.text,
        }
        for hit in evidence
    ]


def _read_profile(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")[:_MAX_PROFILE_CHARS]
    except OSError:
        return ""


def _trace(
    state: _RAGState,
    stage: str,
    **details: object,
) -> tuple[dict[str, object], ...]:
    return (*state.get("trace", ()), {"stage": stage, **details})
