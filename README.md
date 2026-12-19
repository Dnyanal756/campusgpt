# CampusGPT – AI Academic & Career Assistant

CampusGPT is a Retrieval-Augmented Generation (RAG) web app built for students. Upload lecture notes, syllabi, resumes, or placement guides as PDFs and ask academic or career questions backed by **source-page citations**.

## Features
- **PDF upload & text extraction** (`pypdf`) with page-number tracking
- **RAG pipeline** with overlapping text chunking and grounded prompting
- **Sentence Transformers embeddings** (`all-MiniLM-L6-v2` by default)
- **ChromaDB vector database** for persistent local storage
- **OpenAI API integration** (`gpt-4o-mini` / `gpt-4o`)
- **Streamlit interface** with Academic Q&A, Exam Prep, and Career Advice modes
- **Source-page citations** displayed inline and inside expandable panels
- **Unit tests** using `pytest`

## Project Structure
```text
campusgpt/
├── app.py                   # Streamlit frontend
├── backend/
│   ├── __init__.py
│   ├── config.py            # Environment & pipeline configuration
│   ├── pdf_processor.py     # PDF extraction & chunking with page metadata
│   ├── vector_store.py      # ChromaDB + Sentence Transformers wrapper
│   └── rag_pipeline.py      # Retrieval + OpenAI generation with citations
├── tests/
│   ├── __init__.py
│   └── test_pdf_processor.py
├── .env.example             # Sample environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

## Quick Start

1. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and set your `OPENAI_API_KEY`. (You can also paste it directly into the Streamlit sidebar at runtime.)

4. **Run the app**
   ```bash
   streamlit run app.py
   ```

5. **Run basic tests**
   ```bash
   pytest -v
   ```

## Pushing to GitHub

1. Initialize Git inside the project folder:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: CampusGPT RAG assistant"
   ```

2. Create a new empty repository on GitHub named `campusgpt`.

3. Link the remote and push:
   ```bash
   git branch -M main
   git remote add origin https://github.com/<your-username>/campusgpt.git
   git push -u origin main
   ```

> `.gitignore` is already configured to exclude `.env`, `venv/`, `__pycache__/`, local ChromaDB files, and uploaded PDFs so your API keys and private documents stay out of Git.
