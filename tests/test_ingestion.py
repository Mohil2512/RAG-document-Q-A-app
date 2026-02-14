"""Tests for PDF ingestion and chunking."""

from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from app.services.ingestion import (
    DocumentIngestionError,
    ExtractedPage,
    chunk_pages,
    extract_pdf_pages,
    sanitize_filename,
)


def make_text_pdf(text: str) -> bytes:
    """Build a small in-memory PDF containing extractable text."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_reference = writer._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_reference})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_extract_pdf_pages_preserves_page_number_and_text() -> None:
    """Extracted page text keeps its original one-based page number."""
    pages = extract_pdf_pages("notes.pdf", make_text_pdf("Grounded answer"))

    assert pages == [ExtractedPage(page_number=1, text="Grounded answer")]


def test_chunk_pages_has_expected_overlap_and_page_metadata() -> None:
    """Adjacent chunks overlap and every chunk retains its source page."""
    text = "a" * 1000

    chunks = chunk_pages([ExtractedPage(page_number=3, text=text)], "notes.pdf")

    assert len(chunks) == 2
    assert chunks[0].text[-150:] == chunks[1].text[:150]
    assert [chunk.page_number for chunk in chunks] == [3, 3]
    assert [chunk.chunk_id for chunk in chunks] == ["p3-c0", "p3-c1"]


def test_chunk_pages_never_combines_different_pages() -> None:
    """Page boundaries remain intact for accurate source citations."""
    pages = [ExtractedPage(page_number=1, text="First page"), ExtractedPage(2, "Second page")]

    chunks = chunk_pages(pages, "notes.pdf", chunk_size=100, chunk_overlap=10)

    assert [(chunk.page_number, chunk.text) for chunk in chunks] == [
        (1, "First page"),
        (2, "Second page"),
    ]


@pytest.mark.parametrize(
    ("filename", "content", "maximum", "message"),
    [
        ("notes.txt", b"not a PDF", 100, "Only PDF"),
        ("notes.pdf", b"", 100, "empty"),
        ("notes.pdf", b"oversized", 2, "maximum upload size"),
        ("notes.pdf", b"not a PDF", 100, "readable PDF"),
    ],
)
def test_extract_pdf_pages_rejects_invalid_uploads(
    filename: str, content: bytes, maximum: int, message: str
) -> None:
    """Invalid upload types and contents return actionable errors."""
    with pytest.raises(DocumentIngestionError, match=message):
        extract_pdf_pages(filename, content, maximum)


def test_sanitize_filename_removes_paths_and_unsafe_characters() -> None:
    """Client-provided paths cannot escape the document storage namespace."""
    assert sanitize_filename(r"C:\\private\\Q&A notes.pdf") == "Q_A notes.pdf"


def test_chunk_pages_rejects_invalid_overlap() -> None:
    """Bad chunk parameters fail early instead of looping or losing context."""
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_pages([ExtractedPage(1, "text")], "notes.pdf", chunk_size=10, chunk_overlap=10)