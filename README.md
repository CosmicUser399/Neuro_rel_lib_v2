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

## Indexing

`POST /api/standards/{standard_id}/index` accepts an `action` of
`build`, `overwrite`, or `cancel`. A build request returns
`confirmation_required` when a current index already exists; replacement
only occurs after an explicit `overwrite`.

Each standard has an independent FAISS vector index, BM25 metadata, chunk
metadata, and a checksummed manifest below `data/indexes/`. Indexes are
rejected as stale when the source hash, embedding model, chunk settings,
database build record, or any checksummed file differs from the manifest.
