from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.schemas import UploadItemResult, UploadResponse
from app.services.ingestion_service import DocumentStorageError, ingest_document

router = APIRouter()
ALLOWED_EXTENSIONS = {".pdf", ".txt"}


@router.post("/upload", response_model=UploadResponse)
def upload_documents(
    response: Response,
    file: UploadFile | None = File(default=None),
    files: list[UploadFile] | None = File(default=None),
    strategy: str = Form(default="recursive"),
    chunk_size: int = Form(default=500, gt=0),
    chunk_overlap: int = Form(default=100, ge=0),
) -> UploadResponse:
    uploads = [upload for upload in [file, *(files or [])] if upload is not None]
    if not uploads:
        raise HTTPException(status_code=400, detail="Provide at least one PDF or TXT file.")
    if chunk_overlap >= chunk_size:
        raise HTTPException(status_code=400, detail="Chunk overlap must be smaller than chunk size.")

    results: list[UploadItemResult] = []
    with SessionLocal() as db:
        for upload in uploads:
            filename = Path(upload.filename or "").name
            if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
                results.append(
                    UploadItemResult(
                        filename=filename,
                        storage_status="failed",
                        error="Only PDF and TXT files are supported.",
                    )
                )
                continue
            if len(filename) > 255:
                results.append(
                    UploadItemResult(
                        filename=filename[:255],
                        storage_status="failed",
                        error="Filename must be 255 characters or fewer.",
                    )
                )
                continue
            content = upload.file.read()
            if not content:
                results.append(
                    UploadItemResult(
                        filename=filename,
                        storage_status="failed",
                        error="Uploaded file is empty.",
                    )
                )
                continue
            try:
                document_id, chunk_count = ingest_document(
                    db,
                    content,
                    filename,
                    strategy,
                    chunk_size,
                    chunk_overlap,
                )
            except ValueError as exc:
                results.append(
                    UploadItemResult(
                        filename=filename,
                        storage_status="failed",
                        error=str(exc),
                    )
                )
            except DocumentStorageError as exc:
                results.append(
                    UploadItemResult(
                        filename=filename,
                        storage_status="failed",
                        error=str(exc),
                    )
                )
            else:
                results.append(
                    UploadItemResult(
                        document_id=document_id,
                        filename=filename,
                        chunk_count=chunk_count,
                        storage_status="stored",
                    )
                )

    succeeded = sum(result.storage_status == "stored" for result in results)
    if succeeded == 0:
        response.status_code = 400
        status = "failed"
    elif succeeded < len(results):
        response.status_code = 207
        status = "partial"
    else:
        response.status_code = 201
        status = "stored"
    return UploadResponse(documents=results, status=status)
