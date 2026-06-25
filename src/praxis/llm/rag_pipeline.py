"""
PRAXIS — RAG Pipeline (Retrieval-Augmented Generation)
========================================================
FAISS-based retrieval over clinical knowledge base and PubMed
abstracts. Provides context-grounded generation to reduce
hallucination in clinical summarization.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FAISSRetriever:
    """Dense retrieval using FAISS index over clinical documents."""

    def __init__(
        self,
        embedding_dim: int = 768,
        index_type: str = "flat",
        nprobe: int = 10,
    ):
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.nprobe = nprobe
        self.index = None
        self.documents: list[dict] = []
        self.embedder = None

    def build_index(self, documents: list[dict], text_key: str = "text"):
        """
        Build a FAISS index from a list of documents.

        Args:
            documents: list of dicts with at least a 'text' field
            text_key: key for the text field to embed
        """
        try:
            import faiss
        except ImportError:
            logger.warning("faiss not installed — using brute-force numpy search")
            self._build_numpy_index(documents, text_key)
            return

        self.documents = documents
        embeddings = self._embed_texts([d[text_key] for d in documents])

        if self.index_type == "flat":
            self.index = faiss.IndexFlatIP(self.embedding_dim)
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            n_clusters = min(len(documents) // 10, 256)
            self.index = faiss.IndexIVFFlat(
                quantizer, self.embedding_dim, max(n_clusters, 1)
            )
            self.index.train(embeddings)
            self.index.nprobe = self.nprobe

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        logger.info("Built FAISS index: %d documents, %s", len(documents), self.index_type)

    def _build_numpy_index(self, documents: list[dict], text_key: str):
        """Fallback: numpy-based brute-force search."""
        self.documents = documents
        embeddings = self._embed_texts([d[text_key] for d in documents])
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self._numpy_embeddings = embeddings / norms
        logger.info("Built numpy index: %d documents (faiss fallback)", len(documents))

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Retrieve the top-k most relevant documents for a query."""
        query_emb = self._embed_texts([query])

        if self.index is not None:
            import faiss
            faiss.normalize_L2(query_emb)
            scores, indices = self.index.search(query_emb, top_k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx >= 0:
                    doc = self.documents[idx].copy()
                    doc["score"] = float(score)
                    doc["rank"] = len(results) + 1
                    results.append(doc)
            return results
        elif hasattr(self, "_numpy_embeddings"):
            # Numpy fallback
            q = query_emb / np.linalg.norm(query_emb)
            scores = (self._numpy_embeddings @ q.T).flatten()
            top_idx = np.argsort(scores)[::-1][:top_k]
            results = []
            for rank, idx in enumerate(top_idx):
                doc = self.documents[idx].copy()
                doc["score"] = float(scores[idx])
                doc["rank"] = rank + 1
                results.append(doc)
            return results
        else:
            logger.warning("No index built — returning empty results")
            return []

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed texts using the sentence transformer."""
        if self.embedder is None:
            self._load_embedder()
        return self.embedder.encode(texts, show_progress_bar=False).astype(np.float32)

    def _load_embedder(self):
        """Load sentence embedding model."""
        try:
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            self.embedding_dim = self.embedder.get_sentence_embedding_dimension()
            logger.info("Loaded embedding model: all-MiniLM-L6-v2 (dim=%d)", self.embedding_dim)
        except ImportError:
            logger.warning("sentence-transformers not installed — using random embeddings")
            self.embedder = _RandomEmbedder(self.embedding_dim)

    def save(self, path: str):
        """Save index and documents."""
        import pickle
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)

        if self.index is not None:
            import faiss
            faiss.write_index(self.index, str(p / "index.faiss"))

        with open(p / "documents.pkl", "wb") as f:
            pickle.dump(self.documents, f)
        logger.info("Saved index → %s", p)

    def load(self, path: str):
        """Load index and documents."""
        import pickle
        p = Path(path)

        try:
            import faiss
            self.index = faiss.read_index(str(p / "index.faiss"))
        except (ImportError, FileNotFoundError):
            pass

        with open(p / "documents.pkl", "rb") as f:
            self.documents = pickle.load(f)
        logger.info("Loaded index: %d documents", len(self.documents))


class _RandomEmbedder:
    """Fallback embedder using random projections (for testing only)."""

    def __init__(self, dim: int = 768):
        self.dim = dim
        self._cache = {}

    def encode(self, texts, **kwargs):
        results = []
        for t in texts:
            if t not in self._cache:
                np.random.seed(hash(t) % 2**31)
                self._cache[t] = np.random.randn(self.dim).astype(np.float32)
            results.append(self._cache[t])
        return np.array(results)

    def get_sentence_embedding_dimension(self):
        return self.dim


# ── RAG Pipeline ────────────────────────────────────────────────────

class RAGPipeline:
    """
    Full RAG pipeline: retrieve relevant context → augment prompt → generate.
    """

    def __init__(
        self,
        retriever: Optional[FAISSRetriever] = None,
        top_k: int = 3,
    ):
        self.retriever = retriever or FAISSRetriever()
        self.top_k = top_k

    def build_knowledge_base(self, notes_df: pd.DataFrame, text_col: str = "note_text"):
        """Build retrieval index from clinical notes."""
        documents = []
        for _, row in notes_df.iterrows():
            text = row[text_col]
            if isinstance(text, str) and len(text.strip()) > 50:
                documents.append({
                    "text": text,
                    "note_id": row.get("note_id"),
                    "admission_id": row.get("admission_id"),
                    "note_type": row.get("note_type"),
                })

        self.retriever.build_index(documents)
        return self

    def augmented_prompt(self, query: str, note_text: str) -> str:
        """Build a RAG-augmented prompt with retrieved context."""
        retrieved = self.retriever.retrieve(query, top_k=self.top_k)

        context_parts = []
        for doc in retrieved:
            ctx = doc["text"][:500]  # Truncate long contexts
            context_parts.append(f"[Relevance: {doc['score']:.2f}] {ctx}")

        context = "\n\n".join(context_parts)

        prompt = f"""<s>[INST] You are a clinical AI assistant. Use the retrieved clinical context and the patient's note to generate an accurate discharge summary.

### Retrieved Context:
{context}

### Patient Note:
{note_text}

### Summary: [/INST]"""
        return prompt

    def retrieve_and_format(self, query: str) -> list[dict]:
        """Retrieve relevant documents for inspection."""
        return self.retriever.retrieve(query, top_k=self.top_k)
