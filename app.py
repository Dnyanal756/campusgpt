"""Streamlit frontend for CampusGPT – AI Academic & Career Assistant."""
import streamlit as st

from backend import config
from backend.pdf_processor import chunk_pages, extract_pages_from_pdf
from backend.rag_pipeline import generate_answer
from backend.vector_store import VectorStore

st.set_page_config(
    page_title="CampusGPT – AI Academic & Career Assistant",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def get_vector_store() -> VectorStore:
    return VectorStore()


store = get_vector_store()

st.title("🎓 CampusGPT – AI Academic & Career Assistant")
st.caption("Upload lecture notes, syllabi, resumes, or placement guides and ask questions with page-level citations.")

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "OpenAI API Key",
        value=config.OPENAI_API_KEY,
        type="password",
        help="Stored only for this session unless configured in .env",
    )
    model_name = st.selectbox(
        "OpenAI Model",
        options=["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        index=0,
    )
    mode = st.radio(
        "Assistant Mode",
        options=["Academic Q&A", "Exam Prep & Summary", "Resume & Career Advice"],
    )
    top_k = st.slider("Retrieved chunks (top-k)", min_value=1, max_value=8, value=config.TOP_K_RESULTS)

    st.divider()
    st.subheader("Upload PDFs")
    uploaded_files = st.file_uploader(
        "Add PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Process & Index PDFs", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one PDF first.")
        else:
            total_chunks = 0
            with st.spinner("Extracting text and building embeddings..."):
                for uploaded in uploaded_files:
                    pages = extract_pages_from_pdf(uploaded.getvalue(), source_name=uploaded.name)
                    chunks = chunk_pages(
                        pages,
                        chunk_size=config.CHUNK_SIZE,
                        chunk_overlap=config.CHUNK_OVERLAP,
                    )
                    total_chunks += store.add_chunks(chunks)
            st.success(f"Indexed {total_chunks} chunks from {len(uploaded_files)} file(s).")

    sources = store.list_sources()
    if sources:
        st.markdown("**Indexed Documents:**")
        for s in sources:
            st.markdown(f"- `{s}`")
        if st.button("Clear Knowledge Base", use_container_width=True):
            store.clear()
            st.success("Knowledge base cleared.")
            st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander("View Source-Page Citations"):
                for c in msg["citations"]:
                    st.markdown(f"**{c['source']} — Page {c['page']}** (similarity: `{c['score']}`)")
                    st.caption(c["snippet"])

if prompt := st.chat_input("Ask about your syllabus, notes, resume, or career prep..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and generating answer..."):
                result = generate_answer(
                    question=prompt,
                    vector_store=store,
                    api_key=api_key,
                    model=model_name,
                    top_k=top_k,
                    mode=mode,
                )
            st.markdown(result["answer"])
            if result["citations"]:
                with st.expander("View Source-Page Citations"):
                    for c in result["citations"]:
                        st.markdown(f"**{c['source']} — Page {c['page']}** (similarity: `{c['score']}`)")
                        st.caption(c["snippet"])

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "citations": result["citations"],
                }
            )
        except Exception as exc:
            st.error(f"Error: {exc}")
