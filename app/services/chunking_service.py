from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def split_documents(documents: list[Document], strategy: str, chunk_size: int = 500 , chunk_overlap: int = 100) -> list[Document]:
    """Split loaded documents while retaining their source metadata."""
    if chunk_size <= 0:
        raise ValueError("Chunk size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")

    if strategy == "recursive":
        splitter = RecursiveCharacterTextSplitter(
            chunk_size = chunk_size,
            chunk_overlap = chunk_overlap,
        )

    elif strategy == "character":
        splitter = CharacterTextSplitter(
            separator = "\n\n",
            chunk_size = chunk_size,
            chunk_overlap = chunk_overlap,
        )

    else:
        raise ValueError(f"invalid splitting strategy:{strategy}. Supported strategies are 'recursive' and 'character'.")

    return splitter.split_documents(documents)