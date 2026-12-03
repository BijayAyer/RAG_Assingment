from langchain_community.Text_splitter import (RecursiveCharacterTextSplitter, CharacterTextSplitter)
from langchain_core.documents import Document


def split_documents(documents: list[Document], strategy: str, chunk_size: int = 500 , chunk_overlap: int = 100) -> list[Document]:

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