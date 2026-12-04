from threading import Lock
from uuid import uuid4

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from app.config import settings
from app.services.embedding_service import generate_embeddings
from app.services.model_service import embed


client = QdrantClient(path=settings.qdrant_path)
COLLECTION_NAME = settings.collection_name
_collection_lock = Lock()


def _ensure_collection(vector_size: int) -> None:
    if client.collection_exists(COLLECTION_NAME):
        return
    with _collection_lock:
        if not client.collection_exists(COLLECTION_NAME):
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )


def store_documents(chunks: list[Document], document_id: str) -> int:
    """Generate vectors once and upsert chunks linked to their SQL document ID."""
    if not chunks:
        return 0

    vectors = generate_embeddings(chunks)
    if len(vectors) != len(chunks):
        raise RuntimeError("Embedding service returned a different number of vectors than chunks.")
    _ensure_collection(len(vectors[0]))

    points = [
        models.PointStruct(
            id=str(uuid4()),
            vector=vector,
            payload={
                "document_id": document_id,
                "page_content": chunk.page_content,
                "metadata": chunk.metadata,
                "filename": chunk.metadata.get("filename") or chunk.metadata.get("source"),
                "page": chunk.metadata.get("page"),
                "chunk_index": index,
            },
        )
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)


async def retrieve_documents(question: str, limit: int | None = None) -> list[dict]:
    """Embed a question and return the highest-scoring Qdrant chunks."""
    if not client.collection_exists(COLLECTION_NAME):
        return []

    query_vector = await embed.aembed_query(question)
    result = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit or settings.retrieval_limit,
        with_payload=True,
    )
    return [
        {
            "page_content": point.payload.get("page_content", ""),
            "metadata": point.payload.get("metadata", {}),
            "document_id": point.payload.get("document_id", ""),
            "filename": point.payload.get("filename"),
            "page": point.payload.get("page"),
            "chunk_index": point.payload.get("chunk_index"),
            "score": point.score,
        }
        for point in result.points
        if point.payload
    ]


def delete_document_vectors(document_id: str) -> None:
    if client.collection_exists(COLLECTION_NAME):
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
        )
