# Engineering Standards RAG

FastAPI foundation for uploading, indexing, and querying engineering
standards.

## Local development

Requires Python 3.11 or newer.

```shell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
copy .env.example .env
alembic upgrade head
uvicorn app.main:app --reload
```

The health endpoint is available at `GET /api/health`. Runtime state is
stored below `data/`: SQLite in `app.db`, source documents in
`documents/`, generated files in `artifacts/`, and search indexes in
`indexes/`.

Database schema changes must be delivered through Alembic migrations.
Do not store an OpenAI API key in source control.
