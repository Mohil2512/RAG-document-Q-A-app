"""PDF validation, text extraction, and page-aware chunking."""

import re
from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader


class DocumentIngestionError(ValueError):
    """Raised when an uploaded document cannot be safely ingested."""


@dataclass(frozen=True)
class ExtractedPage:
    """Text extracted from a single one-based PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class DocumentChunk:
    """A text chunk with the document and page needed for citations."""

    document_name: str
    page_number: int
    chunk_id: str
    text: str


def sanitize_filename(filename: str) -> str:
    """Return a safe, readable PDF filename without directory components."""
    basename = filename.replace("\\", "/").split("/")[-1]
    safe_name = re.sub(r"[^A-Za-z0-9._ -]", "_", basename).strip(" .")
    if not safe_name:
        safe_name = "document.pdf"
    return safe_name


def extract_pdf_pages(
    filename: str,
    content: bytes,
    max_size_bytes: int = 20 * 1024 * 1024,
) -> list[ExtractedPage]:
    """Validate a PDF upload and extract non-empty text from each page."""
    safe_name = sanitize_filename(filename)
    if not safe_name.lower().endswith(".pdf"):
        raise DocumentIngestionError("Only PDF files are accepted.")
    if not content:
        raise DocumentIngestionError("The uploaded file is empty.")
    if len(content) > max_size_bytes:
        raise DocumentIngestionError("The PDF exceeds the maximum upload size.")

    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            raise DocumentIngestionError("Encrypted PDFs are not supported.")
        pages = [
            ExtractedPage(page_number=index, text=(page.extract_text() or "").strip())
            for index, page in enumerate(reader.pages, start=1)
        ]
    except DocumentIngestionError:
        raise
    except Exception as error:
        raise DocumentIngestionError("The uploaded file is not a readable PDF.") from error

    pages = [page for page in pages if page.text]
    if not pages:
        raise DocumentIngestionError("No extractable text was found in the PDF.")
    return pages


def chunk_pages(
    pages: list[ExtractedPage],
    document_name: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Split page text into overlapping chunks while retaining page metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between zero and chunk_size - 1.")

    chunks: list[DocumentChunk] = []
    for page in pages:
        start = 0
        chunk_index = 0
        while start < len(page.text):
            end = min(start + chunk_size, len(page.text))
            text = page.text[start:end].strip()
            if text:
                chunks.append(
                    DocumentChunk(
                        document_name=document_name,
                        page_number=page.page_number,
                        chunk_id=f"p{page.page_number}-c{chunk_index}",
                        text=text,
                    )
                )
                chunk_index += 1
            if end == len(page.text):
                break
            start = end - chunk_overlap
    return chunks