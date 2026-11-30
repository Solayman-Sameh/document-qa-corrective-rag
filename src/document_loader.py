"""Extract text with source locations preserved."""
import csv
from pathlib import Path
from docx import Document as WordDocument
from pypdf import PdfReader
from langchain_core.documents import Document
from .config import COURSES, DATA_DIR

SUPPORTED = {".pdf", ".csv", ".docx", ".txt"}


def load_file(path: Path, course: str) -> list[Document]:
    def doc(text, location):
        return Document(page_content=text, metadata={
            "course": course, "source": path.name, "location": location,
        })

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return [doc(page.extract_text() or "", f"page {i}")
                for i, page in enumerate(PdfReader(path).pages, 1)]
    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as file:
            return [doc("; ".join(f"{key}: {value}" for key, value in row.items()),
                        f"data row {i}") for i, row in enumerate(csv.DictReader(file), 1)]
    if suffix == ".docx":
        word = WordDocument(path)
        result = [doc(p.text, f"paragraph {i}") for i, p in enumerate(word.paragraphs, 1)]
        for i, table in enumerate(word.tables, 1):
            for j, row in enumerate(table.rows, 1):
                result.append(doc(" | ".join(c.text for c in row.cells), f"table {i}, row {j}"))
        return result
    if suffix == ".txt":
        return [doc(path.read_text(encoding="utf-8-sig"), "text")]
    raise ValueError(f"Unsupported file type: {suffix}")


def load_courses(data_dir: Path = DATA_DIR) -> list[Document]:
    documents = []
    for folder, course in COURSES.items():
        paths = sorted(p for p in (data_dir / folder).glob("*") if p.suffix.lower() in SUPPORTED)
        if not paths:
            raise ValueError(f"No course documents found: {course}")
        for path in paths:
            documents.extend(load_file(path, course))
    return documents
