"""Integration tests for REST chat contracts and HTMX pages."""

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.session import get_session
from app.main import app


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Provide an application client with an isolated database."""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    def override_session() -> Generator[Session, None, None]:
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_standards_page_renders_upload_workspace(
    client: TestClient,
) -> None:
    response = client.get("/standards")

    assert response.status_code == 200
    assert "Инженерные стандарты" in response.text
    assert 'hx-post="/standards/upload"' in response.text
    assert "Стандарты ещё не загружены" in response.text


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
