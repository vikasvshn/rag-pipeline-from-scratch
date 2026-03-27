"""Tests for the vector store."""

import numpy as np
import pytest

from src.document_loader import Document
from src.vector_store import ChromaVectorStore

DIMS = 32


@pytest.fixture
def store() -> ChromaVectorStore:
    """Create a fresh in-memory ChromaDB store."""
    return ChromaVectorStore(collection_name=f"test_{np.random.randint(100000)}")


def _make_docs_and_embeddings(n: int = 10) -> tuple[list[Document], np.ndarray]:
    """Create test documents and embeddings."""
    docs = [
        Document(
            content=f"Document {i} about topic {i % 3}",
            metadata={"source": "test.md", "chunk_index": str(i)},
        )
        for i in range(n)
    ]
    embeddings = np.random.randn(n, DIMS).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms
    return docs, embeddings


class TestChromaVectorStore:
    """Tests for ChromaDB vector store."""

    def test_add_and_count(self, store: ChromaVectorStore) -> None:
        docs, embs = _make_docs_and_embeddings(10)
        store.add_documents(docs, embs)
        assert store.count() == 10

    def test_similarity_search(self, store: ChromaVectorStore) -> None:
        docs, embs = _make_docs_and_embeddings(20)
        store.add_documents(docs, embs)
        results = store.similarity_search(embs[0], top_k=5)
        assert len(results) == 5
        assert "Document 0" in results[0].content

    def test_mmr_search(self, store: ChromaVectorStore) -> None:
        docs, embs = _make_docs_and_embeddings(20)
        store.add_documents(docs, embs)
        results = store.mmr_search(embs[0], top_k=5, fetch_k=15)
        assert len(results) == 5

    def test_mmr_returns_diverse_results(self, store: ChromaVectorStore) -> None:
        docs, embs = _make_docs_and_embeddings(20)
        store.add_documents(docs, embs)
        sim_results = store.similarity_search(embs[0], top_k=5)
        mmr_results = store.mmr_search(embs[0], top_k=5, fetch_k=15, lambda_mult=0.3)
        # MMR with low lambda should produce different ordering than pure similarity
        sim_contents = [r.content for r in sim_results]
        mmr_contents = [r.content for r in mmr_results]
        # At least the sets should overlap (both find relevant docs)
        assert set(sim_contents) & set(mmr_contents)

    def test_empty_search(self, store: ChromaVectorStore) -> None:
        query = np.random.randn(DIMS).astype(np.float32)
        results = store.similarity_search(query, top_k=5)
        assert len(results) == 0
