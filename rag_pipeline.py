"""RAG pipeline combining ChromaDB retrieval with OpenAI chat completions."""
from typing import Dict, List, Optional
from openai import OpenAI

from backend import config
from backend.vector_store import VectorStore

SYSTEM_PROMPT = """You are CampusGPT, an AI Academic & Career Assistant for college students.
Answer the student's question accurately using the provided context from their uploaded PDFs (syllabi, lecture notes, resumes, placement guides).
Rules:
1. Always cite the source filename and page number inline like [filename.pdf, p. 3].
2. If the provided context does not contain enough information, state that clearly before offering brief general academic/career guidance.
3. Keep answers clear, structured, and actionable."""


def format_context(hits: List[Dict]) -> str:
    """Format retrieved chunks with explicit source and page labels."""
    blocks = []
    for idx, hit in enumerate(hits, start=1):
        blocks.append(
            f"[Chunk {idx} | Source: {hit['source']} | Page: {hit['page']}]\n{hit['text']}"
        )
    return "\n\n".join(blocks)


def generate_answer(
    question: str,
    vector_store: VectorStore,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    top_k: int = config.TOP_K_RESULTS,
    mode: str = "Academic Q&A",
) -> Dict:
    """Retrieve relevant chunks and generate a grounded answer with citations."""
    hits = vector_store.query(question, top_k=top_k)
    context_text = format_context(hits)

    resolved_key = api_key or config.OPENAI_API_KEY
    if not resolved_key:
        raise ValueError("OpenAI API key is missing. Add it in the sidebar or your .env file.")

    client = OpenAI(api_key=resolved_key)
    user_prompt = (
        f"Mode: {mode}\n\n"
        f"Context from uploaded PDFs:\n{context_text if context_text else 'No documents retrieved.'}\n\n"
        f"Student Question:\n{question}"
    )

    response = client.chat.completions.create(
        model=model or config.OPENAI_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    answer = response.choices[0].message.content or "No response generated."
    citations = [
        {
            "source": h["source"],
            "page": h["page"],
            "score": h["score"],
            "snippet": h["text"][:220] + ("..." if len(h["text"]) > 220 else ""),
        }
        for h in hits
    ]

    return {"answer": answer, "citations": citations}
