from pathlib import Path
from tempfile import NamedTemporaryFile
from langchain_community.document_loaders import (PyPDFLoader , TextLoader)
from langchain_core.documents import Document

def load_document(file_content:bytes , file_path: str) -> list[Document]:
    extension = Path(file_path).suffix.lower()

    if extension not in {".pdf" , ".txt"}:
        raise ValueError(f"Unsupported file type: {extension}. Only .pdf and .txt files are supported.")

    with NamedTemporaryFile(suffix = extension , delete = False) as temp_file:
        temp_file.write(file_content)
        temp_path = Path(temp_file.name)

    try:

        if extension ==".pdf":
            documents = PyPDFLoader(str(temp_path)).load()

        else:
            documents = TextLoader(str(temp_path), encoding = "utf-8-sig").load()


        #Preserve the org filename
        for doc in documents:
            doc.metadata["source"] = Path(file_path).name

        # Check whether text was extracted.
        if not documents or not any(
            document.page_content.strip()
            for document in documents
        ):
            raise ValueError("No readable text found in the document")

        return documents

    except ValueError:
        raise

    except Exception as exc:
        raise ValueError(
            "Could not read the uploaded document"
        ) from exc

    finally:
        # Delete the temporary file.
        temp_path.unlink(missing_ok=True)






