"""ChromaDB vector database wrapper using Sentence Transformers embeddings."""
from typing import Dict, List, Optional
import chromadb
from sentence_transformers import SentenceTransformer

from backend import config


class VectorStore:
    """Manages embeddings and similarity search in ChromaDB."""

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_model_name: Optional[str] = None,
    ) -> None:
        self.persist_dir = persist_dir or config.CHROMA_DB_DIR
        self.collection_name = collection_name or config.COLLECTION_NAME
        self.embedding_model_name = embedding_model_name or config.EMBEDDING_MODEL

        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder: Optional[SentenceTransformer] = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def add_chunks(self, chunks: List[Dict]) -> int:
        """Embed and upsert text chunks into ChromaDB."""
        if not chunks:
            return 0

        ids = [c["id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {"source": c["source"], "page": int(c["page"]), "chunk_index": int(c["chunk_index"])}
            for c in chunks
        ]
        embeddings = self.embedder.encode(documents, show_progress_bar=False).tolist()

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(chunks)

    def query(self, query_text: str, top_k: int = config.TOP_K_RESULTS) -> List[Dict]:
        """Retrieve the most relevant chunks for a query."""
        if self.collection.count() == 0:
            return []

        query_embedding = self.embedder.encode([query_text], show_progress_bar=False).tolist()
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        hits: List[Dict] = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, dists):
            hits.append(
                {
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page", 0),
                    "score": round(1 - float(dist), 4),
                }
            )
        return hits

    def list_sources(self) -> List[str]:
        """Return sorted list of unique indexed PDF filenames."""
        if self.collection.count() == 0:
            return []
        data = self.collection.get(include=["metadatas"])
        sources = {m.get("source", "unknown") for m in data.get("metadatas", []) if m}
        return sorted(sources)

    def clear(self) -> None:
        """Delete all indexed documents from the collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
