"""Integration tests for REST chat contracts and HTMX pages."""

from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.core.config import Settings
from app.db.base import Base
from app.db.models import ProcessingStatus, Standard
from app.db.session import get_session
from app.main import app
from app.web.routes import _standard_row, templates


@pytest.fixture
def engine() -> Engine:
    """Create an isolated in-memory database engine."""

    database = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(database)
    return database


@pytest.fixture
def client(engine) -> Generator[TestClient, None, None]:
    """Provide an application client with an isolated database."""

    def override_session() -> Generator[Session, None, None]:
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _add_standard(engine: Engine, name: str, digest: str) -> Standard:
    """Insert one ready standard into the isolated database."""

    with Session(engine) as session:
        standard = Standard(
            name=name,
            source_filename=f"{name}.md",
            sha256=digest * 64,
            status=ProcessingStatus.READY,
        )
        session.add(standard)
        session.commit()
        session.refresh(standard)
        session.expunge(standard)
        return standard


def test_standards_page_renders_upload_workspace(
    client: TestClient,
) -> None:
    response = client.get("/standards")

    assert response.status_code == 200
    assert "Инженерные стандарты" in response.text
    assert 'hx-post="/standards/upload"' in response.text
    assert "Стандарты ещё не загружены" in response.text
    assert 'hx-trigger="every 3s"' not in response.text
    assert "form.htmx-request .loading" in response.text
    assert "data-stable-poll" in response.text


def test_standards_table_polls_only_while_processing() -> None:
    template = templates.env.get_template("partials/standards_table.html")
    ready = SimpleNamespace(
        id="standard-1",
        name="ГОСТ",
        source_filename="gost.md",
        error_message=None,
        load_status="Загружен",
        load_state="ok",
        index_status="Не индексирован",
        index_state="idle",
        is_processing=False,
    )
    processing = SimpleNamespace(
        id="standard-1",
        name="ГОСТ",
        source_filename="gost.md",
        error_message=None,
        load_status="Загружен",
        load_state="ok",
        index_status="Индексируется",
        index_state="progress",
        is_processing=True,
    )

    idle = template.render(
        standards=[ready],
        standards_state="ready-state",
    )
    active = template.render(
        standards=[processing],
        standards_state="processing-state",
    )

    assert 'hx-trigger="every 3s"' not in idle
    assert "Загружен" in idle
    assert "Не индексирован" in idle
    assert "gost.md" not in idle
    assert "<th>Ошибка</th>" not in idle
    assert "<th>Действия</th>" in idle
    assert idle.count('class="center"') == 3
    assert 'hx-trigger="every 3s"' in active
    assert "Индексируется" in active
    assert 'data-state="processing-state"' in active

    failed = SimpleNamespace(
        id="standard-2",
        name="ГОСТ",
        source_filename="gost.md",
        error_message="Не удалось прочитать файл.",
        load_status="Ошибка",
        load_state="error",
        index_status="Не индексирован",
        index_state="idle",
        is_processing=False,
    )
    broken = template.render(
        standards=[failed],
        standards_state="failed-state",
    )

    assert "Не удалось прочитать файл." in broken
    assert 'class="standard-error"' in broken
    assert 'colspan="4"' in broken
    assert "gost.md" not in broken


def _row(
    status: str,
    builds: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    """Build a standard-shaped object for status labels."""

    return SimpleNamespace(
        id="standard-1",
        name="ГОСТ",
        source_filename="gost.md",
        status=status,
        error_message=None,
        index_builds=builds or [],
    )


def _build(
    status: str,
    stamp: datetime,
    build_id: str,
) -> SimpleNamespace:
    """Build an index-record shaped object."""

    return SimpleNamespace(
        id=build_id,
        status=status,
        created_at=stamp,
    )


def test_standard_row_splits_load_and_index_status() -> None:
    loaded = _standard_row(_row("ready"))
    preparing = _standard_row(_row("processing"))
    rejected = _standard_row(_row("failed"))
    indexing = _standard_row(
        _row(
            "processing",
            [
                _build(
                    "processing",
                    datetime(2026, 1, 2, tzinfo=UTC),
                    "b2",
                )
            ],
        )
    )
    indexed = _standard_row(
        _row(
            "ready",
            [
                _build(
                    "failed",
                    datetime(2026, 1, 1, tzinfo=UTC),
                    "b1",
                ),
                _build(
                    "ready",
                    datetime(2026, 1, 2, tzinfo=UTC),
                    "b2",
                ),
            ],
        )
    )
    index_failed = _standard_row(
        _row(
            "failed",
            [
                _build(
                    "failed",
                    datetime(2026, 1, 2, tzinfo=UTC),
                    "b2",
                )
            ],
        )
    )
    stale = _standard_row(
        _row(
            "stale",
            [
                _build(
                    "stale",
                    datetime(2026, 1, 2, tzinfo=UTC),
                    "b2",
                )
            ],
        )
    )

    assert (loaded.load_status, loaded.index_status) == (
        "Загружен",
        "Не индексирован",
    )
    assert loaded.is_processing is False
    assert preparing.load_status == "Обрабатывается"
    assert preparing.is_processing is True
    assert rejected.load_status == "Ошибка"
    assert (indexing.load_status, indexing.index_status) == (
        "Загружен",
        "Индексируется",
    )
    assert indexing.is_processing is True
    assert indexed.index_status == "Проиндексирован"
    assert (index_failed.load_status, index_failed.index_status) == (
        "Загружен",
        "Ошибка",
    )
    assert (stale.load_status, stale.index_status) == (
        "Загружен",
        "Устарел",
    )


def _use_storage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Settings:
    """Point standard routes at an isolated data directory."""

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        database_url="sqlite://",
        openai_api_key=None,
    )
    monkeypatch.setattr("app.web.routes.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.routes.get_settings", lambda: settings)
    return settings


def _upload_standard(client: TestClient, filename: str, body: bytes) -> str:
    """Upload one Markdown file and return its standard id."""

    response = client.post(
        "/standards/upload",
        files={"document": (filename, body, "text/markdown")},
    )
    assert response.status_code == 200
    standards = client.get("/api/standards").json()
    matched = [
        item
        for item in standards
        if item["source_filename"] == filename
    ]
    assert len(matched) == 1
    return str(matched[0]["id"])


def test_standards_page_deletes_standard_files(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_storage(monkeypatch, tmp_path)
    standard_id = _upload_standard(client, "ГОСТ.md", "# ГОСТ\n".encode())
    kept_id = _upload_standard(
        client,
        "Оставить.md",
        "# Оставить\n".encode(),
    )
    index_dir = tmp_path / "indexes" / standard_id
    index_dir.mkdir(parents=True)
    (index_dir / "manifest.json").write_text("{}\n", encoding="utf-8")
    temporary = tmp_path / "indexes" / f".{standard_id}.build"
    temporary.mkdir()
    (temporary / "part.bin").write_bytes(b"idx")

    page = client.get("/standards")
    assert page.status_code == 200
    assert f'/standards/{standard_id}/delete' in page.text
    assert "Построить индекс" in page.text
    assert "Удалить" in page.text
    assert "Загружен" in page.text
    assert "Не индексирован" in page.text
    assert "ready" not in page.text
    assert 'hx-trigger="every 3s"' not in page.text

    deleted = client.post(f"/standards/{standard_id}/delete")
    assert deleted.status_code == 200
    assert "Стандарт «ГОСТ» удалён." in deleted.text
    assert "Оставить" in deleted.text
    assert "ГОСТ.md" not in deleted.text
    assert client.get("/api/standards").json()[0]["id"] == kept_id
    assert not (tmp_path / "documents" / standard_id).exists()
    assert not (tmp_path / "artifacts" / standard_id).exists()
    assert not index_dir.exists()
    assert not temporary.exists()
    assert (tmp_path / "documents" / kept_id).is_dir()
    assert client.post(
        f"/standards/{standard_id}/delete"
    ).status_code == 404


def test_api_deletes_standard(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_storage(monkeypatch, tmp_path)
    standard_id = _upload_standard(
        client,
        "ГОСТ.md",
        "# ГОСТ\n".encode(),
    )

    deleted = client.delete(f"/api/standards/{standard_id}")

    assert deleted.status_code == 204
    assert client.get("/api/standards").json() == []
    assert not (tmp_path / "documents" / standard_id).exists()
    assert not (tmp_path / "artifacts" / standard_id).exists()
    assert client.delete(
        f"/api/standards/{standard_id}"
    ).status_code == 404


def test_chat_rest_contract_and_history_page(
    client: TestClient,
) -> None:
    created = client.post("/api/chats", json={"title": "Клапаны"})

    assert created.status_code == 201
    chat_id = created.json()["id"]
    detail = client.get(f"/api/chats/{chat_id}")
    assert detail.status_code == 200
    assert detail.json()["messages"] == []

    history = client.get("/chats")
    assert history.status_code == 200
    assert "Клапаны" in history.text
    assert f'/chats/{chat_id}' in history.text
    assert f'/chats/{chat_id}/rename' in history.text
    assert f'/chats/{chat_id}/delete' in history.text
    assert "Редактировать" in history.text
    assert "Удалить" in history.text


def test_htmx_new_chat_redirects_to_conversation(
    client: TestClient,
) -> None:
    response = client.post(
        "/chats",
        headers={"HX-Request": "true"},
    )

    assert response.status_code == 204
    location = response.headers["HX-Redirect"]
    assert location.startswith("/chats/")
    page = client.get(location)
    assert page.status_code == 200
    assert "Вопрос по стандартам" in page.text


def test_history_renames_and_deletes_chat(client: TestClient) -> None:
    created = client.post("/api/chats", json={"title": "Клапаны"})
    chat_id = created.json()["id"]
    client.post("/api/chats", json={"title": "Оставить"})

    form = client.get(f"/chats/{chat_id}/rename")
    assert form.status_code == 200
    assert 'name="title"' in form.text
    assert 'hx-disabled-elt="find button"' in form.text
    assert "Клапаны" in form.text

    renamed = client.post(
        f"/chats/{chat_id}/title",
        data={"title": "  Насосы  "},
    )
    assert renamed.status_code == 200
    assert "Насосы" in renamed.text
    assert "Редактировать" in renamed.text

    blank = client.post(
        f"/chats/{chat_id}/title",
        data={"title": "   "},
    )
    assert "не может быть пустым" in blank.text
    too_long = client.post(
        f"/chats/{chat_id}/title",
        data={"title": "Я" * 256},
    )
    assert "не длиннее 255" in too_long.text
    assert client.get(f"/api/chats/{chat_id}").json()["title"] == "Насосы"

    confirm = client.get(f"/chats/{chat_id}/delete")
    assert confirm.status_code == 200
    assert "Удалить диалог?" in confirm.text
    assert "Насосы" in confirm.text

    deleted = client.post(f"/chats/{chat_id}/delete")
    assert deleted.status_code == 200
    assert "Оставить" in deleted.text
    assert "Насосы" not in deleted.text
    assert client.get(f"/api/chats/{chat_id}").status_code == 404

    remaining_id = client.get("/api/chats").json()[0]["id"]
    emptied = client.post(f"/chats/{remaining_id}/delete")
    assert "Диалогов пока нет" in emptied.text


def test_api_renames_and_deletes_chat(client: TestClient) -> None:
    created = client.post("/api/chats", json={"title": "Клапаны"})
    chat_id = created.json()["id"]

    renamed = client.patch(
        f"/api/chats/{chat_id}",
        json={"title": "  Насосы "},
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Насосы"

    empty = client.patch(
        f"/api/chats/{chat_id}",
        json={"title": " "},
    )
    assert empty.status_code == 400
    missing = client.patch(
        "/api/chats/missing",
        json={"title": "Имя"},
    )
    assert missing.status_code == 404

    deleted = client.delete(f"/api/chats/{chat_id}")
    assert deleted.status_code == 204
    assert client.delete(f"/api/chats/{chat_id}").status_code == 404


def test_missing_chat_actions_are_not_found(client: TestClient) -> None:
    assert client.get("/chats/missing/card").status_code == 404
    assert client.get("/chats/missing/rename").status_code == 404
    assert client.get("/chats/missing/delete").status_code == 404
    rename = client.post(
        "/chats/missing/title",
        data={"title": "Имя"},
    )
    assert rename.status_code == 404
    assert client.post("/chats/missing/delete").status_code == 404


_FORMULA_MARKERS = (
    r"\begin{equation}",
    r"\begin{equation*}",
    r"\begin{gather}",
    r"\begin{gather*}",
    r"\begin{multline}",
    r"\begin{multline*}",
)


def test_chat_page_loads_mathjax_contract(client: TestClient) -> None:
    created = client.post("/api/chats", json={"title": "Формулы"})
    chat_id = created.json()["id"]

    page = client.get(f"/chats/{chat_id}")

    assert page.status_code == 200
    assert "mathjax@3.2.2" in page.text
    assert "tex-chtml" in page.text
    assert 'inlineMath: [["$", "$"]]' in page.text
    assert '["$$", "$$"]' in page.text
    for marker in _FORMULA_MARKERS:
        assert marker in page.text
    assert "processEnvironments" in page.text
    assert "htmx:afterSwap" in page.text
    assert "typesetClear" in page.text
    assert 'id="question"' in page.text
    assert "Настройки" in page.text


def test_history_and_standards_pages_omit_mathjax(
    client: TestClient,
) -> None:
    history = client.get("/chats")
    standards = client.get("/standards")

    assert history.status_code == 200
    assert standards.status_code == 200
    assert "mathjax" not in history.text.lower()
    assert "mathjax" not in standards.text.lower()


def test_messages_partial_escapes_html_and_keeps_delimiters() -> None:
    formula_text = (
        "<script>alert(1)</script> "
        "$a+b$ $$c=d$$ "
        r"\begin{equation}x\end{equation} "
        r"\begin{equation*}y\end{equation*} "
        r"\begin{gather}z\end{gather} "
        r"\begin{gather*}w\end{gather*} "
        r"\begin{multline}u\end{multline} "
        r"\begin{multline*}v\end{multline*}"
    )
    excerpt = (
        "$E=mc^2$ $$F=ma$$ "
        r"\begin{equation}p\end{equation} "
        r"\begin{equation*}q\end{equation*} "
        r"\begin{gather}r\end{gather} "
        r"\begin{gather*}s\end{gather*} "
        r"\begin{multline}t\end{multline} "
        r"\begin{multline*}n\end{multline*}"
    )
    chat = SimpleNamespace(
        messages=[
            SimpleNamespace(
                role="assistant",
                content=formula_text,
                citations=[
                    SimpleNamespace(
                        standard_id="std-1",
                        section="1",
                        clause="1.1",
                        excerpt=excerpt,
                    )
                ],
            )
        ]
    )
    html = templates.env.get_template(
        "partials/messages.html"
    ).render(chat=chat)

    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    for marker in (
        "$a+b$",
        "$$c=d$$",
        r"\begin{equation}",
        r"\begin{equation*}",
        r"\begin{gather}",
        r"\begin{gather*}",
        r"\begin{multline}",
        r"\begin{multline*}",
        "$E=mc^2$",
        "$$F=ma$$",
        r"\end{equation}",
        r"\end{equation*}",
        r"\end{gather}",
        r"\end{gather*}",
        r"\end{multline}",
        r"\end{multline*}",
    ):
        assert marker in html


def test_messages_partial_keeps_long_closed_formula_excerpt() -> None:
    formula = "$$R = K W / W_T$$"
    excerpt = ("я" * 490) + " " + formula + " Конец пункта."
    chat = SimpleNamespace(
        messages=[
            SimpleNamespace(
                role="assistant",
                content="См. фрагмент.",
                citations=[
                    SimpleNamespace(
                        standard_id="std-1",
                        section="1",
                        clause="1.5.1",
                        excerpt=excerpt,
                    )
                ],
            )
        ]
    )
    html = templates.env.get_template(
        "partials/messages.html"
    ).render(chat=chat)

    assert len(excerpt) > 500
    assert formula in html
    assert "$$R = K W / W_T$$" in html
    assert "Конец пункта." in html


def test_chat_settings_save_collections_and_reject_empty_selection(
    client: TestClient,
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _add_standard(engine, "ГОСТ A", "a")
    second = _add_standard(engine, "ГОСТ B", "b")
    monkeypatch.setattr(
        "app.services.indexing.IndexingService.has_index",
        lambda self, standard_id: True,
    )
    created = client.post("/api/chats", json={"title": "Черновик"})
    chat_id = created.json()["id"]

    page = client.get(f"/chats/{chat_id}")
    assert "Настройки" in page.text

    form = client.get(f"/chats/{chat_id}/settings")
    assert form.status_code == 200
    assert "Название диалога" in form.text
    assert "Документы диалога" in form.text
    assert "Все документы" in form.text
    assert "ГОСТ A" in form.text
    assert "ГОСТ B" in form.text
    assert "(2)" in form.text

    empty = client.post(
        f"/chats/{chat_id}/settings",
        data={
            "title": "Черновик",
            "description": "",
            "document_scope": "selected",
        },
    )
    assert empty.status_code == 200
    assert "хотя бы один документ" in empty.text

    saved = client.post(
        f"/chats/{chat_id}/settings",
        data={
            "title": "Клапаны",
            "description": "Только ГОСТ A",
            "document_scope": "selected",
            "standard_ids": first.id,
        },
    )
    assert saved.status_code == 200
    assert "Клапаны" in saved.text
    assert "Только ГОСТ A" in saved.text
    detail = client.get(f"/api/chats/{chat_id}").json()
    assert detail["document_scope"] == "selected"
    assert detail["standard_ids"] == [first.id]
    assert detail["description"] == "Только ГОСТ A"

    collection = client.post(
        f"/chats/{chat_id}/collections",
        data={"name": "Клапаны", "standard_ids": first.id},
    )
    assert collection.status_code == 200
    assert "сохранена" in collection.text
    listed = client.get("/api/document-collections").json()
    assert listed[0]["name"] == "Клапаны"
    assert listed[0]["document_count"] == 1

    other = client.post("/api/chats", json={"title": "Другой"}).json()
    missing = client.get(f"/api/chats/{other['id']}/last-collection")
    assert missing.status_code == 404

    indexed = client.get("/api/documents/indexed").json()
    assert {item["id"] for item in indexed} == {first.id, second.id}
