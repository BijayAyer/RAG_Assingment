from langchain_core.documents import Document

from app.services.model_service import embed


def generate_embeddings(
    chunks: list[Document]
) -> list[list[float]]:

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    embeddings = embed.embed_documents(texts)

    return embeddings