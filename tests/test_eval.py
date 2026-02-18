"""Tests for the retrieval evaluation helper."""

from app.core.config import Settings
from app.services.ingestion import extract_pdf_pages
from app.vectorstore.models import RetrievedChunk
from eval.run_eval import EVALUATION_PAIRS, create_sample_pdf, retrieval_hit


def test_evaluation_has_ten_question_answer_pairs() -> None:
    """The sample evaluation includes the requested ten questions."""
    assert len(EVALUATION_PAIRS) == 10


def test_retrieval_hit_checks_expected_answer_in_passages() -> None:
    """A hit requires the expected answer to occur in retrieved text."""
    chunks = [RetrievedChunk("doc", "sample.pdf", 1, "p1-c0", "Founded in 2018.", 0.9)]

    assert retrieval_hit("2018", chunks)
    assert not retrieval_hit("2019", chunks)


def test_generated_sample_pdf_contains_all_evaluation_facts(tmp_path) -> None:
    """The bundled evaluation source can be regenerated as a readable PDF."""
    sample_path = tmp_path / "sample.pdf"
    create_sample_pdf(sample_path)

    pages = extract_pdf_pages(sample_path.name, sample_path.read_bytes())

    assert len(pages) == 1
    assert all(fact in pages[0].text for fact in ["founded in 2018", "Riverwatch S2", "five years"])


def test_settings_reject_overlap_at_or_above_chunk_size() -> None:
    """Invalid chunk settings fail on startup rather than on a later upload."""
    import pytest

    with pytest.raises(ValueError, match="chunk_overlap"):
        Settings(chunk_size=100, chunk_overlap=100)