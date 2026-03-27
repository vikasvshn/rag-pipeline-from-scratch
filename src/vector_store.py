"""Vector store abstraction with ChromaDB implementation and MMR support."""

import logging
from abc import ABC, abstractmethod

import chromadb
import numpy as np

from .document_loader import Document

logger = logging.getLogger(__name__)


class VectorStore(ABC):
    """Abstract vector store interface."""

    @abstractmethod
    def add_documents(self, documents: list[Document], embeddings: np.ndarray) -> None:
        """Add documents with pre-computed embeddings."""
        ...

    @abstractmethod
    def similarity_search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[Document]:
        """Retrieve documents by similarity."""
        ...

    @abstractmethod
    def mmr_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        fetch_k: int = 20,
        lambda_mult: float = 0.7,
    ) -> list[Document]:
        """Retrieve documents using Maximal Marginal Relevance."""
        ...

    @abstractmethod
    def count(self) -> int:
        """Return number of stored documents."""
        ...


class ChromaVectorStore(VectorStore):
    """ChromaDB-backed vector store with MMR support."""

    def __init__(self, collection_name: str = "rag_documents", persist_dir: str | None = None) -> None:
        if persist_dir:
            self.client = chromadb.PersistentClient(path=persist_dir)
        else:
            self.client = chromadb.Client()

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embeddings_cache: dict[str, np.ndarray] = {}
        logger.info("ChromaDB vector store ready: %s", collection_name)

    def add_documents(self, documents: list[Document], embeddings: np.ndarray) -> None:
        """Add documents with embeddings to ChromaDB."""
        ids = [f"chunk_{i}_{hash(doc.content) % 100000}" for i, doc in enumerate(documents)]

        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=[doc.content for doc in documents],
            metadatas=[doc.metadata for doc in documents],
            ids=ids,
        )

        for doc_id, emb in zip(ids, embeddings):
            self._embeddings_cache[doc_id] = emb

        logger.info("Added %d documents to vector store", len(documents))

    def similarity_search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[Document]:
        """Retrieve top-k most similar documents."""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        documents = []
        for i in range(len(results["ids"][0])):
            doc = Document(
                content=results["documents"][0][i],
                metadata={
                    **(results["metadatas"][0][i] or {}),
                    "score": str(results["distances"][0][i]),
                },
            )
            documents.append(doc)

        return documents

    def mmr_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        fetch_k: int = 20,
        lambda_mult: float = 0.7,
    ) -> list[Document]:
        """Maximal Marginal Relevance search for diverse, relevant results.

        Balances relevance to the query with diversity among results.
        lambda_mult=1.0 → pure similarity; lambda_mult=0.0 → pure diversity.
        """
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=fetch_k,
            include=["documents", "metadatas", "distances", "embeddings"],
        )

        if not results["ids"][0]:
            return []

        candidate_embeddings = np.array(results["embeddings"][0], dtype=np.float32)
        candidate_docs = []
        for i in range(len(results["ids"][0])):
            candidate_docs.append(
                Document(
                    content=results["documents"][0][i],
                    metadata=results["metadatas"][0][i] or {},
                )
            )

        selected_indices = self._mmr_select(
            query_embedding, candidate_embeddings, top_k, lambda_mult
        )

        return [candidate_docs[i] for i in selected_indices]

    @staticmethod
    def _mmr_select(
        query_embedding: np.ndarray,
        candidate_embeddings: np.ndarray,
        top_k: int,
        lambda_mult: float,
    ) -> list[int]:
        """Select indices using the MMR algorithm."""
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        cand_norms = candidate_embeddings / (
            np.linalg.norm(candidate_embeddings, axis=1, keepdims=True) + 1e-10
        )

        query_similarities = cand_norms @ query_norm

        selected: list[int] = []
        remaining = list(range(len(candidate_embeddings)))

        for _ in range(min(top_k, len(remaining))):
            if not remaining:
                break

            if not selected:
                best = max(remaining, key=lambda i: query_similarities[i])
            else:
                best = None
                best_score = -float("inf")
                selected_embs = cand_norms[selected]

                for i in remaining:
                    relevance = float(query_similarities[i])
                    max_sim = float(np.max(cand_norms[i] @ selected_embs.T))
                    mmr_score = lambda_mult * relevance - (1 - lambda_mult) * max_sim

                    if mmr_score > best_score:
                        best_score = mmr_score
                        best = i

            if best is not None:
                selected.append(best)
                remaining.remove(best)

        return selected

    def count(self) -> int:
        """Return number of stored documents."""
        return self.collection.count()
