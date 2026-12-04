# Palm Mind Document Assistant

FastAPI backend for PDF/TXT ingestion, document-grounded conversational question answering, Redis-backed chat history, and interview booking. LM Studio provides local embeddings and chat completions; Qdrant stores vectors and SQLite stores document and booking records.

## Features

- Upload one or multiple PDF/TXT files.
- Split text with recursive or character-based chunking.
- Generate one embedding per chunk and store vectors with document IDs, filename, page, and chunk metadata.
- Ask follow-up questions using retrieved document context and session-specific Redis history.
- Collect interview details over multiple chat turns and save only after explicit confirmation.
- Interactive API documentation at `/docs`.

## Technology

Python 3.12+, FastAPI, LangChain OpenAI-compatible clients, LM Studio, Qdrant local storage, Redis, SQLAlchemy, and SQLite. No paid APIs, FAISS, ChromaDB, or prebuilt RetrievalQA chain are used.

## Project layout

```text
app/
  api/                 Upload and booking-confirmation routes
  services/            Loading, chunking, vectors, RAG, chat memory, bookings
  config.py            Environment-backed configuration
  database.py          SQLAlchemy engine and session dependency
  models.py            Document and interview-booking tables
  schemas.py           API request and response models
  main.py              FastAPI app and lifecycle
tests/                 Automated tests with mocked external services
```

## Prerequisites

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)
- [LM Studio](https://lmstudio.ai/) with its local server enabled
- Redis server

Qdrant runs in local persistent mode and does not need a separate service.

## Installation and configuration

```bash
uv sync
cp .env.example .env
```

Edit `.env` if your LM Studio, Redis, or storage locations differ:

```dotenv
BASE_URL=http://127.0.0.1:1234/v1
API_KEY=lm_studio
EMBED_MODEL=text-embedding-nomic-embed-text-v1.5
CHAT_MODEL=qwen3-vl-8b-instruct
QDRANT_PATH=./qdrant_data
QDRANT_COLLECTION=documents
DATABASE_URL=sqlite:///./palmmind.db
REDIS_URL=redis://localhost:6379/0
CHAT_HISTORY_LIMIT=20
RETRIEVAL_LIMIT=4
```

The API key is the local compatibility placeholder required by LM Studio; it is not a paid provider credential. Keep real secrets out of `.env.example`.

## Start external services

### LM Studio

1. Download/load `text-embedding-nomic-embed-text-v1.5` and `qwen3-vl-8b-instruct`.
2. Start the LM Studio local server on port `1234` (or update `BASE_URL`).
3. Ensure the loaded model identifiers match `EMBED_MODEL` and `CHAT_MODEL`.

### Redis

Start Redis locally, for example with Docker:

```bash
docker run --name palmmind-redis --rm -p 6379:6379 redis:7
```

If Redis is unavailable, the chat and booking conversation endpoints return HTTP 503; document upload does not depend on Redis.

## Run the application

```bash
uv run uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). The SQLite tables are created when the application starts. Qdrant's local collection is created on first successful document ingestion and reused on later uploads.

## API

### `POST /document/upload`

Multipart form. Send one `file`, or repeat the `files` field for multiple documents. Optional fields: `strategy` (`recursive` or `character`), `chunk_size` (default `500`), and `chunk_overlap` (default `100`, smaller than `chunk_size`).

```bash
curl -X POST http://127.0.0.1:8000/document/upload \
  -F "files=@handbook.pdf" \
  -F "files=@notes.txt" \
  -F "strategy=recursive" \
  -F "chunk_size=500" \
  -F "chunk_overlap=100"
```

Example:

```json
{
  "documents": [
    {
      "document_id": "a0b475e1-12f3-4ba0-9ba7-839caddb392b",
      "filename": "handbook.pdf",
      "chunk_count": 24,
      "storage_status": "stored",
      "error": null
    }
  ],
  "status": "stored"
}
```

Each document's SQL ID matches its Qdrant point payload. Individual failures are described in the response; a partially successful multi-file request returns HTTP 207.

### `POST /chat`

Provide a `session_id` returned on the first response to continue that conversation. Omit it to create a new UUID session. Redis stores only that session's recent history, limited by `CHAT_HISTORY_LIMIT`.

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"What are the main recommendations?","session_id":"optional-existing-session-id"}'
```

Example response:

```json
{
  "session_id": "optional-existing-session-id",
  "answer": "The document recommends ...",
  "sources": [
    {
      "document_id": "a0b475e1-12f3-4ba0-9ba7-839caddb392b",
      "filename": "handbook.pdf",
      "page": 2,
      "chunk_index": 4,
      "score": 0.81
    }
  ],
  "booking_status": null,
  "booking": null
}
```

The answer uses retrieved chunks only. If no chunks are found, the endpoint responds that the information was not found in the uploaded documents.

### Interview booking through `/chat`

State the intent to book an interview, then provide the requested details in the same session. The assistant asks for missing information, validates email/date/time, and asks for explicit confirmation before saving. Reply `yes` to confirm or `no` to cancel.

```json
{"message":"I want to book an interview"}
{"message":"Jane Smith","session_id":"<session_id-from-previous-response>"}
{"message":"jane@example.com","session_id":"<session_id>"}
{"message":"2026-12-15","session_id":"<session_id>"}
{"message":"10:00 AM","session_id":"<session_id>"}
{"message":"yes","session_id":"<session_id>"}
```

Confirmed replies include `booking_status: "confirmed"` and a unique booking ID and details in `booking`. Duplicate candidate/date/time bookings reuse the existing booking rather than inserting another row.

### `POST /booking/confirm`

Alternative explicit confirmation endpoint for a complete draft already marked as awaiting confirmation:

```bash
curl -X POST http://127.0.0.1:8000/booking/confirm \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"<session_id>"}'
```

An absent or incomplete draft returns HTTP 409.

## Database and vector storage

SQLite (`palmmind.db` by default) contains `documents` and `interview_bookings`. Qdrant persists under `qdrant_data/`; chunk payloads include `document_id`, extracted text, filename, original loader metadata, page when available, and chunk index. The vector collection is created once and reused. Local data directories and `.env` are ignored by Git.

## Testing

Run the automated suite:

```bash
uv run pytest
```

Tests mock LM Studio, Redis, and Qdrant where suitable, and cover loading/splitting, single-pass embeddings/vector writes, retrieval and multi-turn RAG, Redis session history, booking validation/confirmation, SQL persistence, and API routes. They do not require external services.

For a manual integration check, start LM Studio and Redis, start the API, upload a small TXT/PDF through `/docs`, ask a question grounded in it, then ask a follow-up using the returned `session_id`. Start an interview booking in that session and confirm it; verify rows in `palmmind.db` and vectors in `qdrant_data/`.
