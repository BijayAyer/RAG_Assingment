from uuid import uuid4

from qdrant_client import QdrantClient, models

from app.services.embedding_service import generate_embeddings


client = QdrantClient(
    path="./qdrant_data"
)

COLLECTION_NAME = "documents"


def store_documents(chunks):

    vectors = generate_embeddings(chunks)

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=len(vectors[0]),
                distance=models.Distance.COSINE,
            ),
        )

    points = [
        models.PointStruct(
            id=str(uuid4()),
            vector=vector,
            payload={
                "page_content": chunk.page_content,
                "metadata": chunk.metadata,
            },
        )
        for chunk, vector in zip(chunks, vectors)
    ]

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )

    return len(points)