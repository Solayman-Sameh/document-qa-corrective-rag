import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .config import CHUNK_SIZE, CHUNK_OVERLAP


def prepare_chunks(documents: list[Document]) -> list[Document]:
    cleaned = []
    for document in documents:
        text = re.sub(r"[^\S\n]+", " ", document.page_content)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            cleaned.append(Document(page_content=text, metadata=document.metadata.copy()))
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,
                                               chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(cleaned)
    for number, chunk in enumerate(chunks, 1):
        chunk.metadata["chunk_id"] = number
    return chunks
