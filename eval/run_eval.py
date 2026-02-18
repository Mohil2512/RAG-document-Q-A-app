"""Evaluate retrieval hit rate against ten facts in a generated sample PDF."""

import argparse
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.core.config import get_settings
from app.llm.factory import create_embedding_client
from app.services.ingestion import chunk_pages, extract_pdf_pages
from app.vectorstore.models import RetrievedChunk
from app.vectorstore.store import ChromaVectorStore

SAMPLE_FACTS = [
    "Northstar Research Cooperative was founded in 2018.",
    "Its head office is in Portland, Oregon.",
    "The cooperative has 24 staff members.",
    "The latest annual report is for 2025.",
    "Northstar operates six field sites.",
    "Its water sensor model is Riverwatch S2.",
    "Field sampling happens every 14 days.",
    "The monitored catchment covers 420 square kilometers.",
    "The current research grant is 1.2 million dollars.",
    "Raw sensor records are retained for five years.",
]

EVALUATION_PAIRS = [
    ("In what year was Northstar founded?", "2018"),
    ("Where is its head office?", "Portland, Oregon"),
    ("How many staff members work there?", "24 staff members"),
    ("Which year does the latest annual report cover?", "2025"),
    ("How many field sites does it operate?", "six field sites"),
    ("What is the water sensor model?", "Riverwatch S2"),
    ("How often does field sampling happen?", "14 days"),
    ("How large is the monitored catchment?", "420 square kilometers"),
    ("What is the current research grant amount?", "1.2 million dollars"),
    ("How long are raw sensor records retained?", "five years"),
]


def create_sample_pdf(path: Path) -> None:
    """Write the fictional evaluation facts into a small, text-searchable PDF."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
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
    commands = ["BT /F1 11 Tf 42 750 Td"]
    for fact in SAMPLE_FACTS:
        commands.append(f"({fact}) Tj 0 -24 Td")
    commands.append("ET")
    stream = DecodedStreamObject()
    stream.set_data(" ".join(commands).encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    path.write_bytes(output.getvalue())


def retrieval_hit(expected: str, chunks: list[RetrievedChunk]) -> bool:
    """Return whether the expected answer text appears in retrieved passages."""
    retrieved_text = " ".join(chunk.text.casefold() for chunk in chunks)
    return expected.casefold() in retrieved_text


def evaluate(pdf_path: Path) -> tuple[int, int]:
    """Ingest the sample PDF into temporary Chroma and score ten retrievals."""
    settings = get_settings()
    pages = extract_pdf_pages(
        pdf_path.name,
        pdf_path.read_bytes(),
        settings.max_upload_size_mb * 1024 * 1024,
    )
    chunks = chunk_pages(pages, pdf_path.name, settings.chunk_size, settings.chunk_overlap)
    embedding_client = create_embedding_client(settings)

    hits = 0
    with TemporaryDirectory(prefix="documind-eval-") as temporary_directory:
        store = ChromaVectorStore(temporary_directory)
        vectors = embedding_client.embed_texts([chunk.text for chunk in chunks])
        store.add_document("evaluation-sample", pdf_path.name, chunks, vectors)
        for question, expected in EVALUATION_PAIRS:
            query_vector = embedding_client.embed_query(question)
            results = store.query(query_vector, settings.retrieval_top_k)
            hits += retrieval_hit(expected, results)

    return hits, len(EVALUATION_PAIRS)


def main() -> int:
    """Run the sample retrieval evaluation and print its hit rate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=Path(__file__).with_name("sample.pdf"))
    parser.add_argument("--create-sample-only", action="store_true")
    arguments = parser.parse_args()
    if arguments.create_sample_only:
        create_sample_pdf(arguments.pdf)
        print(f"Created sample PDF: {arguments.pdf}")
        return 0
    if not arguments.pdf.exists():
        create_sample_pdf(arguments.pdf)
        print(f"Created fictional sample PDF: {arguments.pdf}")
    hits, total = evaluate(arguments.pdf)
    print(f"Retrieval hit rate: {hits}/{total} ({hits / total:.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())