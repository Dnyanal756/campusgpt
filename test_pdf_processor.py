"""Unit tests for PDF chunking and citation formatting."""
import pytest

from backend.pdf_processor import chunk_pages
from backend.rag_pipeline import format_context


def test_chunk_pages_preserves_metadata():
    pages = [
        {"text": "A" * 1000, "page": 2, "source": "notes.pdf"},
    ]
    chunks = chunk_pages(pages, chunk_size=400, chunk_overlap=100)
    assert len(chunks) >= 3
    assert chunks[0]["page"] == 2
    assert chunks[0]["source"] == "notes.pdf"
    assert chunks[0]["id"] == "notes.pdf_p2_c0"


def test_chunk_pages_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=200, chunk_overlap=200)


def test_format_context_includes_citations():
    hits = [
        {"text": "Operating systems manage memory.", "source": "os.pdf", "page": 5, "score": 0.89}
    ]
    formatted = format_context(hits)
    assert "Source: os.pdf" in formatted
    assert "Page: 5" in formatted
    assert "Operating systems manage memory." in formatted
