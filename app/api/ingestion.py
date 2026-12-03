from fastapi import APIRouter , UploadFile , File , HTTPException
from app.services.document_service import load_document

router = APIRouter()

@router.post("/upload")
async def upload_document(file: UploadFile = File()):
    allowed_extensions = {".pdf" , ".txt"}

    filename = file.filename or ""
    extension = filename.lower().rsplit("." , 1 )[-1] if "." in filename else ""

    if f".{extension}" not in allowed_extensions:
        raise HTTPException (
            status_code = 400,
            detail = f"Invalid file type. only {allowed_extensions} are allowed."
        )


    content = await file.read()
    if not content:
        raise HTTPException(
            status_code = 400,
            detail = "Uploaded file is empty."
        )

    try:
        documents = load_document(content , filename)

    except ValueError as exc:
        raise HTTPException(
            status_code = 400,
            detail = str(exc)
        )

    extracted_text = "\n".join(document.page_content for document in documents)
    
    return {
        "filename": filename,
        "document_count": len(documents),
        "extracted_characters": len(extracted_text),
        "extracted_text_preview": extracted_text[:500],
        "metadata": documents[0].metadata,
        "message": "Document loaded successfully"
    }