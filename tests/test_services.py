import asyncio
from datetime import date, timedelta
from types import SimpleNamespace

import pymupdf
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app import models
from app.database import Base
from app.main import app
from app.services import booking_service, chat_service, document_service, ingestion_service
from app.services.chunking_service import split_documents
from app.services.memory_service import ChatMemory
from app.services import vector_service
from app.services.embedding_service import generate_embeddings


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}

    async def lrange(self, key: str, start: int, stop: int) -> list[str]:
        return self.lists.get(key, [])[start:stop + 1]

    async def lpush(self, key: str, *values: str) -> None:
        self.lists[key] = list(values) + self.lists.get(key, [])

    async def ltrim(self, key: str, start: int, stop: int) -> None:
        self.lists[key] = self.lists.get(key, [])[start:stop + 1]

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def set(self, key: str, value: str) -> None:
        self.values[key] = value

    async def delete(self, key: str) -> None:
        self.values.pop(key, None)


def make_session() -> tuple[Session, object]:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return Session(engine), engine


def test_pdf_and_txt_loaders_and_chunking() -> None:
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Palm Mind document page")
    pdf_bytes = pdf.tobytes()

    pdf_documents = document_service.load_document(pdf_bytes, "manual.pdf")
    text_documents = document_service.load_document(b"First paragraph.\n\nSecond paragraph.", "notes.txt")

    assert pdf_documents[0].metadata["source"] == "manual.pdf"
    assert pdf_documents[0].metadata["page"] == 0
    assert text_documents[0].metadata["source"] == "notes.txt"
    assert len(split_documents(text_documents, "recursive", 12, 2)) > 1
    assert len(split_documents(text_documents, "character", 12, 2)) > 1


def test_ingestion_stores_database_metadata_and_calls_vector_storage_once(monkeypatch) -> None:
    db, engine = make_session()
    store_calls: list[tuple[list[Document], str]] = []

    def fake_store(chunks: list[Document], document_id: str) -> int:
        store_calls.append((chunks, document_id))
        return len(chunks)

    monkeypatch.setattr(ingestion_service, "store_documents", fake_store)
    document_id, chunk_count = ingestion_service.ingest_document(
        db, b"Document contents for a test.", "test.txt", "recursive", 12, 2
    )

    record = db.get(models.DocumentRecord, document_id)
    assert record is not None
    assert record.filename == "test.txt"
    assert record.chunk_count == chunk_count
    assert store_calls == [(store_calls[0][0], document_id)]
    assert all(chunk.metadata["filename"] == "test.txt" for chunk in store_calls[0][0])
    db.close()
    engine.dispose()


class FakeVectorClient:
    def __init__(self) -> None:
        self.exists = False
        self.creates = 0
        self.points = []

    def collection_exists(self, name: str) -> bool:
        return self.exists

    def create_collection(self, **kwargs) -> None:
        self.exists = True
        self.creates += 1

    def upsert(self, **kwargs) -> None:
        self.points.extend(kwargs["points"])

    def query_points(self, **kwargs):
        return SimpleNamespace(
            points=[
                SimpleNamespace(
                    payload={
                        "page_content": "source text",
                        "metadata": {"source": "doc.txt"},
                        "document_id": "doc-id",
                        "filename": "doc.txt",
                        "page": 2,
                        "chunk_index": 0,
                    },
                    score=0.9,
                )
            ]
        )


def test_vector_storage_reuses_collection_and_embeds_once_per_call(monkeypatch) -> None:
    client = FakeVectorClient()
    embedding_calls: list[list[str]] = []
    monkeypatch.setattr(vector_service, "client", client)
    monkeypatch.setattr(
        vector_service,
        "generate_embeddings",
        lambda chunks: embedding_calls.append([chunk.page_content for chunk in chunks])
        or [[0.1, 0.2] for _ in chunks],
    )
    chunks = [Document(page_content="one"), Document(page_content="two")]

    vector_service.store_documents(chunks, "first-document")
    vector_service.store_documents(chunks, "second-document")

    assert len(embedding_calls) == 2
    assert client.creates == 1
    assert len({point.id for point in client.points}) == 4
    assert {point.payload["document_id"] for point in client.points} == {
        "first-document", "second-document"
    }


def test_embedding_generation_and_local_qdrant_retrieval(monkeypatch, tmp_path) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(
        "app.services.embedding_service.embed",
        SimpleNamespace(
            embed_documents=lambda texts: calls.append(texts) or [[0.1, 0.2] for _ in texts]
        ),
    )
    chunks = [Document(page_content="retrievable text", metadata={"filename": "local.txt", "page": 0})]
    vectors = generate_embeddings(chunks)
    assert vectors == [[0.1, 0.2]]
    assert calls == [["retrievable text"]]

    qdrant = vector_service.QdrantClient(path=str(tmp_path / "vectors"))
    monkeypatch.setattr(vector_service, "client", qdrant)
    monkeypatch.setattr(vector_service, "generate_embeddings", lambda docs: vectors)
    monkeypatch.setattr(vector_service, "embed", SimpleNamespace(aembed_query=lambda query: None))

    async def query_vector(query: str) -> list[float]:
        return [0.1, 0.2]

    monkeypatch.setattr(
        vector_service,
        "embed",
        SimpleNamespace(aembed_query=query_vector),
    )
    vector_service.store_documents(chunks, "local-document")
    results = asyncio.run(vector_service.retrieve_documents("retrievable text"))

    assert len(results) == 1
    assert results[0]["document_id"] == "local-document"
    assert results[0]["filename"] == "local.txt"
    qdrant.close()


def test_chat_retrieval_uses_session_history_and_returns_sources(monkeypatch) -> None:
    redis = FakeRedis()
    queries: list[str] = []

    async def fake_retrieve(question: str) -> list[dict]:
        queries.append(question)
        return [{
            "document_id": "doc-id",
            "filename": "manual.pdf",
            "page": 1,
            "chunk_index": 0,
            "score": 0.8,
            "page_content": "Grounded context",
        }]

    class FakeLLM:
        async def ainvoke(self, messages):
            return AIMessage(content="Grounded answer")

    monkeypatch.setattr(chat_service, "retrieve_documents", fake_retrieve)
    monkeypatch.setattr(chat_service, "llm", FakeLLM())
    db, engine = make_session()

    first = asyncio.run(chat_service.respond("What is in the manual?", "session-a", redis, db))
    second = asyncio.run(chat_service.respond("Can you summarize that?", "session-a", redis, db))
    isolated = asyncio.run(chat_service.respond("What about this?", "session-b", redis, db))

    assert first["answer"] == "Grounded answer"
    assert first["sources"][0]["document_id"] == "doc-id"
    assert "What is in the manual?" in queries[1]
    assert "What is in the manual?" not in queries[2]
    assert second["session_id"] == "session-a"
    assert isolated["session_id"] == "session-b"
    db.close()
    engine.dispose()


def test_missing_context_has_safe_answer(monkeypatch) -> None:
    redis = FakeRedis()
    called = False

    async def no_matches(question: str) -> list[dict]:
        return []

    class UnexpectedLLM:
        async def ainvoke(self, messages):
            nonlocal called
            called = True
            raise AssertionError("LLM must not answer without document context")

    monkeypatch.setattr(chat_service, "retrieve_documents", no_matches)
    monkeypatch.setattr(chat_service, "llm", UnexpectedLLM())
    db, engine = make_session()
    result = asyncio.run(chat_service.respond("Unknown fact?", None, redis, db))

    assert result["answer"] == chat_service.NO_CONTEXT_ANSWER
    assert result["sources"] == []
    assert not called
    db.close()
    engine.dispose()


def test_booking_collects_validates_and_persists_after_confirmation(monkeypatch) -> None:
    db, engine = make_session()
    redis = FakeRedis()
    memory = ChatMemory(redis)
    interview_date = (date.today() + timedelta(days=14)).isoformat()

    async def fake_extract(message: str, known: dict) -> booking_service.BookingExtraction:
        fields = {}
        if "Jane" in message:
            fields["candidate_name"] = "Jane Smith"
        elif "@" in message or message == "bad-email":
            fields["candidate_email"] = message
        elif message.startswith("202"):
            fields["interview_date"] = message
        elif "AM" in message or ":" in message:
            fields["interview_time"] = "10:00"
        return booking_service.BookingExtraction(booking_intent=True, **fields)

    monkeypatch.setattr(booking_service, "extract_booking", fake_extract)
    session_id = "booking-session"
    messages = [
        "I want to book an interview",
        "Jane Smith",
        "bad-email",
    ]
    for message in messages:
        result = asyncio.run(booking_service.handle_booking_message(session_id, message, memory, db))
    assert "email address" in result["answer"]

    for message in ["jane@example.com", interview_date, "10:00 AM"]:
        result = asyncio.run(booking_service.handle_booking_message(session_id, message, memory, db))
    assert result["booking_status"] == "awaiting_confirmation"
    assert db.scalar(select(func.count()).select_from(models.InterviewBooking)) == 0

    result = asyncio.run(booking_service.handle_booking_message(session_id, "yes", memory, db))
    saved = db.scalar(select(models.InterviewBooking))
    assert result["booking_status"] == "confirmed"
    assert saved is not None
    assert saved.candidate_email == "jane@example.com"
    assert saved.interview_date.isoformat() == interview_date
    assert db.scalar(select(func.count()).select_from(models.InterviewBooking)) == 1
    db.close()
    engine.dispose()


def test_booking_rejects_invalid_date_and_duplicate_slots(monkeypatch) -> None:
    db, engine = make_session()
    redis = FakeRedis()
    memory = ChatMemory(redis)
    future = (date.today() + timedelta(days=10)).isoformat()

    async def fake_extract(message: str, known: dict) -> booking_service.BookingExtraction:
        if message == "book interview":
            return booking_service.BookingExtraction(booking_intent=True)
        if message == "not-a-date":
            return booking_service.BookingExtraction(booking_intent=True, interview_date=message)
        return booking_service.BookingExtraction(booking_intent=True)

    monkeypatch.setattr(booking_service, "extract_booking", fake_extract)
    asyncio.run(booking_service.handle_booking_message("invalid-date", "book interview", memory, db))
    result = asyncio.run(
        booking_service.handle_booking_message("invalid-date", "not-a-date", memory, db)
    )
    assert "valid interview date" in result["answer"]

    draft = {
        "candidate_name": "Jane Smith",
        "candidate_email": "jane@example.com",
        "interview_date": future,
        "interview_time": "10:00",
        "awaiting_confirmation": True,
    }
    asyncio.run(memory.set_booking("first", draft))
    first = asyncio.run(booking_service.confirm_booking("first", memory, db))
    asyncio.run(memory.set_booking("second", draft))
    second = asyncio.run(booking_service.confirm_booking("second", memory, db))
    assert first.id == second.id
    assert db.scalar(select(func.count()).select_from(models.InterviewBooking)) == 1
    db.close()
    engine.dispose()


def test_docs_and_multiple_upload_api(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.api.ingestion.ingest_document",
        lambda db, content, filename, strategy, chunk_size, chunk_overlap: (f"id-{filename}", 2),
    )
    async def fake_chat(message: str, session_id: str | None, redis_client, db) -> dict:
        return {
            "session_id": session_id or "created-session",
            "answer": "API answer",
            "sources": [],
            "booking_status": None,
            "booking": None,
        }

    monkeypatch.setattr("app.main.respond", fake_chat)
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 200
        chat = client.post("/chat", json={"message": "Test question"})
        response = client.post(
            "/document/upload",
            files=[
                ("files", ("first.txt", b"first", "text/plain")),
                ("files", ("second.txt", b"second", "text/plain")),
            ],
            data={"strategy": "character", "chunk_size": "100", "chunk_overlap": "10"},
        )

    assert chat.status_code == 200
    assert chat.json()["answer"] == "API answer"
    assert chat.json()["session_id"] == "created-session"
    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "stored"
    assert len(body["documents"]) == 2
    assert all(item["storage_status"] == "stored" for item in body["documents"])
