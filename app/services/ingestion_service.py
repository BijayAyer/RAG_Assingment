import json
from pathlib import Path
from uuid import uuid4

from langchain_core.documents import Document
from sqlalchemy.orm import Session

from app.models import DocumentRecord
from app.services.chunking_service import split_documents
from app.services.document_service import load_document
from app.services.vector_service import delete_document_vectors, store_documents


class DocumentStorageError(RuntimeError):
    pass


def ingest_document(
    session: Session,
    content: bytes,
    filename: str,
    strategy: str,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[str, int]:
    """Persist a document record and its chunks as one coordinated operation."""
    documents = load_document(content, filename)
    chunks: list[Document] = split_documents(
        documents,
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise ValueError("No text chunks were created from the uploaded document.")

    document_id = str(uuid4())
    for chunk in chunks:
        chunk.metadata["filename"] = Path(filename).name

    record = DocumentRecord(
        id=document_id,
        filename=Path(filename).name,
        file_type=Path(filename).suffix.lower().lstrip("."),
        chunk_count=len(chunks),
        metadata_json=json.dumps(
            {
                "source": Path(filename).name,
                "page_count": len(documents),
                "chunking_strategy": strategy,
            }
        ),
    )
    session.add(record)
    session.flush()

    try:
        stored_count = store_documents(chunks, document_id)
        if stored_count != len(chunks):
            raise RuntimeError("Not all document chunks were stored in Qdrant.")
        session.commit()
    except Exception as exc:
        session.rollback()
        delete_document_vectors(document_id)
        raise DocumentStorageError("Could not store the document and its vectors.") from exc

    return document_id, stored_count
