# Engineering Standards RAG

RAG-сервис для загрузки инженерных стандартов в Markdown, гибридного
поиска FAISS + BM25 и диалогов с проверяемыми ссылками на источники.
FastAPI предоставляет REST API, а Jinja2 + HTMX — браузерный интерфейс.

Подробное описание архитектуры, данных, API, запуска и диагностики:
[`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md).

## Быстрый запуск в Docker

Требуются Docker Engine и Docker Compose.

1. Создайте `.env` из `.env.example`.
2. Укажите `APP_OPENAI_API_KEY` в `.env`.
3. Запустите сервис:

```shell
docker compose up --build
```

Интерфейс будет доступен на <http://localhost:8000>, документация API —
на <http://localhost:8000/docs>. Compose автоматически применяет
миграции Alembic перед запуском приложения. Состояние хранится в
именованном томе `rag-data`.

Проверка состояния:

```shell
docker compose ps
curl http://localhost:8000/api/health
```

Ожидаемый ответ: `{"status":"ok"}`.

## Локальная разработка

Требуется Python 3.11 или новее.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
alembic upgrade head
uvicorn app.main:app --reload
```

### Linux и macOS

```shell
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
alembic upgrade head
uvicorn app.main:app --reload
```

## Рабочий процесс

1. Откройте `/standards` и загрузите один UTF-8 файл `.md`.
2. Постройте индекс. Для существующего индекса интерфейс потребует
   явного подтверждения перезаписи.
3. Откройте `/chats`, создайте диалог и задайте вопрос.
4. При необходимости откройте «Настройки», ограничьте поиск
   выбранными документами и сохраните подборку.
5. Ответ и ссылки на найденные фрагменты сохранятся в истории.

У каждого стандарта собственный FAISS-индекс, лексический индекс,
метаданные фрагментов и manifest с контрольными суммами. Индекс
считается устаревшим при изменении исходника, модели embedding,
параметров chunking, записи сборки или индексных файлов.

## Основные REST-маршруты

- `GET /api/health` — состояние приложения и БД;
- `GET /api/standards` — список стандартов;
- `POST /api/standards` — загрузка `.md` в поле `document`;
- `POST /api/standards/{id}/index` — действие `build`, `overwrite`
  или `cancel`;
- `POST /api/chats` — создать диалог;
- `GET /api/chats` — история диалогов;
- `GET /api/chats/{id}` — диалог с сообщениями и ссылками;
- `PATCH /api/chats/{id}` — переименовать диалог и сохранить
  настройки документов;
- `DELETE /api/chats/{id}` — удалить диалог и сообщения;
- `POST /api/chats/{id}/messages` — задать `question`;
- `GET /api/documents/indexed` — документы с векторным индексом;
- `GET/POST /api/document-collections` — список и сохранение
  подборок;
- `GET /api/chats/{id}/last-collection` — последняя подборка.

Полные схемы запросов и ответов опубликованы в OpenAPI на `/docs`.

## Конфигурация и данные

Все параметры имеют префикс `APP_`; актуальный список и безопасные
значения по умолчанию находятся в `.env.example`. Секреты нельзя
добавлять в репозиторий.

Локально каталог `data/` содержит:

- `app.db` — SQLite;
- `documents/` — исходные стандарты;
- `artifacts/` — ключевые слова и оглавления;
- `indexes/` — FAISS, BM25, chunks и manifest.

Для резервной копии остановите запись и скопируйте весь каталог, а не
только БД:

```shell
docker compose stop
docker run --rm -v neuro_rel_lib_v2_rag-data:/data \
    -v "${PWD}:/backup" alpine \
    tar czf /backup/rag-backup.tar.gz -C /data .
docker compose start
```

Имя тома можно уточнить командой `docker volume ls`. Для восстановления
разверните архив в пустой том при остановленном приложении.

## Проверки качества

```shell
python -m ruff check app tests
python -m mypy app
python -m pytest
```

Эти же проверки выполняет workflow `.github/workflows/quality.yml`.
Тесты используют временные БД, файловые каталоги и заглушки LLM /
embeddings; ключ OpenAI для них не требуется.

## Ограничения MVP

- поддерживается один Markdown-файл за загрузку;
- OCR, архивы и изображения не поддерживаются;
- подготовка и индексация выполняются в процессе веб-приложения;
- SQLite и локальное хранилище рассчитаны на один экземпляр сервиса;
- для индексации и ответов требуется доступ к OpenAI API;
- HTMX загружается с CDN, поэтому браузерному интерфейсу нужен доступ
  к `unpkg.com`;
- MathJax загружается с CDN на странице диалога, поэтому без сети
  формулы остаются исходным LaTeX.

Для многопроцессной или горизонтально масштабируемой поставки длительные
задачи следует перенести в отдельную очередь, а SQLite и локальный том —
заменить общими сервисами хранения.
