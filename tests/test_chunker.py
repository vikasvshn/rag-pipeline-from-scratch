"""Tests for chunking strategies."""

import pytest

from src.chunker import FixedSizeChunker, RecursiveChunker, SemanticChunker, get_chunker
from src.document_loader import Document


@pytest.fixture
def sample_doc() -> Document:
    """Create a sample document for testing."""
    return Document(
        content=(
            "# Introduction\n\n"
            "This is a paragraph about AI. It has multiple sentences. "
            "Each sentence adds information.\n\n"
            "# Methods\n\n"
            "This section describes methods. There are several approaches. "
            "We compare them carefully.\n\n"
            "# Results\n\n"
            "The results show improvement. Performance was measured. "
            "Accuracy increased significantly."
        ),
        metadata={"source": "test.md"},
    )


class TestFixedSizeChunker:
    """Tests for fixed-size chunking."""

    def test_basic_chunking(self, sample_doc: Document) -> None:
        chunker = FixedSizeChunker(chunk_size=100, overlap=20)
        chunks = chunker.chunk(sample_doc)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.content) <= 100

    def test_metadata_preserved(self, sample_doc: Document) -> None:
        chunker = FixedSizeChunker(chunk_size=100, overlap=20)
        chunks = chunker.chunk(sample_doc)
        for chunk in chunks:
            assert chunk.metadata["source"] == "test.md"
            assert chunk.metadata["chunk_strategy"] == "fixed"

    def test_small_document(self) -> None:
        doc = Document(content="Short text", metadata={"source": "small.md"})
        chunker = FixedSizeChunker(chunk_size=1000)
        chunks = chunker.chunk(doc)
        assert len(chunks) == 1


class TestRecursiveChunker:
    """Tests for recursive chunking."""

    def test_respects_paragraphs(self, sample_doc: Document) -> None:
        chunker = RecursiveChunker(chunk_size=200, overlap=20)
        chunks = chunker.chunk(sample_doc)
        assert len(chunks) > 1

    def test_metadata(self, sample_doc: Document) -> None:
        chunker = RecursiveChunker(chunk_size=200)
        chunks = chunker.chunk(sample_doc)
        for chunk in chunks:
            assert chunk.metadata["chunk_strategy"] == "recursive"


class TestSemanticChunker:
    """Tests for semantic chunking."""

    def test_splits_on_headers(self, sample_doc: Document) -> None:
        chunker = SemanticChunker(chunk_size=500)
        chunks = chunker.chunk(sample_doc)
        assert len(chunks) >= 3  # 3 sections

    def test_no_headers(self) -> None:
        doc = Document(content="Just a plain paragraph with no headers.", metadata={})
        chunker = SemanticChunker(chunk_size=500)
        chunks = chunker.chunk(doc)
        assert len(chunks) == 1


class TestGetChunker:
    """Tests for the factory function."""

    def test_fixed(self) -> None:
        chunker = get_chunker("fixed")
        assert isinstance(chunker, FixedSizeChunker)

    def test_recursive(self) -> None:
        chunker = get_chunker("recursive")
        assert isinstance(chunker, RecursiveChunker)

    def test_semantic(self) -> None:
        chunker = get_chunker("semantic")
        assert isinstance(chunker, SemanticChunker)

    def test_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown strategy"):
            get_chunker("unknown")
