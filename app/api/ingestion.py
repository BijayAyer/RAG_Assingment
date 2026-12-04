from fastapi import APIRouter, Form , UploadFile , File , HTTPException ,Form
from app.services.document_service import load_document
from app.services.chunking_service import split_documents

from app.servics.vector_service import store_documents

router = APIRouter()

@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    strategy: str = Form("recursive"),
    chunk_size: int = Form(500),
    chunk_overlap: int = Form(100),
):
    allowed_extensions = {".pdf" , ".txt"}

    filename = file.filename or ""
    extension = filename.lower().rsplit("." , 1 )[-1] if "." in filename else ""

    if f".{extension}" not in allowed_extensions:
        raise HTTPException (
            status_code = 400,
            detail = f"Invalid file type. only {allowed_extensions} are allowed."
        )

    if chunk_size <= 0:
        raise HTTPException(
            status_code = 400,
            detail = "Chunk size must be a positive integer."
        )

    if chunk_overlap < 0:
        raise HTTPException(
            status_code = 400,
            detail = "Chunk overlap must be a non-negative integer."
        )
    

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code = 400,
            detail = "Uploaded file is empty."
        )

    try:
        documents = load_document(content , filename)


        #split documents into chunks
        chunks = split_documents(
            documents = documents,
            strategy = strategy,
            chunk_size = chunk_size,
            chunk_overlap = chunk_overlap
        )
        stored_chunks = store_documents(chunks)

    except ValueError as exc:
        raise HTTPException(
            status_code = 400,
            detail = str(exc)
        )

    extracted_text = "\n".join(document.page_content for document in documents)

    return {
        "filename": filename,
        "Strategy": strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "total_chunks": len(chunks),
        "chunks_preview":[
            {
                "chunk_index": index + 1,
                "content": chunk.page_content,
                "metadata": chunk.metadata,
            }
            for index, chunk in enumerate(chunks[:3])
        ],
        "message": "Document loaded and chunked successfully"
    }