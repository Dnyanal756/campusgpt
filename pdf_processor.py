"""PDF text extraction and chunking with page-level metadata."""
from io import BytesIO
from typing import Dict, List, Union
from pypdf import PdfReader


def extract_pages_from_pdf(
    file_obj: Union[str, bytes, BytesIO], source_name: str = "document.pdf"
) -> List[Dict]:
    """Extract text page by page from a PDF file.

    Returns a list of dicts: {"text": str, "page": int, "source": str}.
    """
    if isinstance(file_obj, bytes):
        file_obj = BytesIO(file_obj)

    reader = PdfReader(file_obj)
    pages: List[Dict] = []

    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        cleaned = " ".join(text.split())
        if cleaned:
            pages.append(
                {
                    "text": cleaned,
                    "page": idx,
                    "source": source_name,
                }
            )
    return pages


def chunk_pages(
    pages: List[Dict],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> List[Dict]:
    """Split extracted page texts into overlapping chunks while preserving citations."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: List[Dict] = []
    step = chunk_size - chunk_overlap

    for page_item in pages:
        text = page_item["text"]
        page_num = page_item["page"]
        source = page_item["source"]

        chunk_idx = 0
        for start in range(0, len(text), step):
            segment = text[start : start + chunk_size].strip()
            if not segment:
                continue
            chunks.append(
                {
                    "id": f"{source}_p{page_num}_c{chunk_idx}",
                    "text": segment,
                    "page": page_num,
                    "source": source,
                    "chunk_index": chunk_idx,
                }
            )
            chunk_idx += 1
            if start + chunk_size >= len(text):
                break

    return chunks
