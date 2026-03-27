"""Complete RAG pipeline — orchestrates ingestion, retrieval, and generation."""

import logging
import sys
from pathlib import Path

from .chunker import get_chunker
from .config import RAGConfig, get_config
from .document_loader import DocumentLoader
from .embedder import get_embedder
from .generator import RAGGenerator
from .vector_store import ChromaVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class RAGPipeline:
    """End-to-end RAG pipeline: load → chunk → embed → store → retrieve → generate."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or get_config()
        self.loader = DocumentLoader()
        self.chunker = get_chunker(
            strategy=self.config.chunking_strategy,
            chunk_size=self.config.chunk_size,
            overlap=self.config.chunk_overlap,
        )
        self.embedder = get_embedder(self.config)
        self.vector_store = ChromaVectorStore(persist_dir=self.config.chroma_persist_dir)
        self.generator = RAGGenerator(self.config)

    def ingest(self, source_path: str | Path) -> int:
        """Ingest documents from a file or directory into the vector store."""
        path = Path(source_path)

        if path.is_dir():
            documents = self.loader.load_directory(path)
        else:
            documents = self.loader.load(path)

        if not documents:
            logger.warning("No documents loaded from %s", source_path)
            return 0

        # Chunk
        chunks = []
        for doc in documents:
            chunks.extend(self.chunker.chunk(doc))
        logger.info("Created %d chunks from %d documents", len(chunks), len(documents))

        # Embed
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedder.embed_texts(texts)
        logger.info("Generated %d embeddings", len(embeddings))

        # Store
        self.vector_store.add_documents(chunks, embeddings)
        return len(chunks)

    def query(self, question: str) -> dict[str, str | list[dict[str, str]]]:
        """Query the RAG pipeline and return an answer with sources."""
        query_embedding = self.embedder.embed_query(question)

        if self.config.use_mmr:
            context_docs = self.vector_store.mmr_search(
                query_embedding,
                top_k=self.config.top_k,
                lambda_mult=self.config.mmr_lambda,
            )
        else:
            context_docs = self.vector_store.similarity_search(
                query_embedding,
                top_k=self.config.top_k,
            )

        answer = self.generator.generate(question, context_docs)

        sources = [
            {
                "source": doc.metadata.get("source", "unknown"),
                "chunk": doc.metadata.get("chunk_index", "?"),
                "preview": doc.content[:200],
            }
            for doc in context_docs
        ]

        return {"answer": answer, "sources": sources}


def main() -> None:
    """Demo: ingest sample data and run a query."""
    config = get_config()
    pipeline = RAGPipeline(config)

    # Create sample data if none exists
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    sample_file = data_dir / "sample.md"

    if not sample_file.exists():
        sample_file.write_text(
            "# Introduction to RAG\n\n"
            "Retrieval-Augmented Generation (RAG) is a technique that combines information "
            "retrieval with text generation. It first retrieves relevant documents from a "
            "knowledge base, then uses those documents as context for a language model.\n\n"
            "## How RAG Works\n\n"
            "1. **Document Ingestion**: Documents are loaded, chunked, and embedded into vectors.\n"
            "2. **Retrieval**: When a query arrives, it's embedded and used to find similar chunks.\n"
            "3. **Generation**: Retrieved chunks are injected as context into an LLM prompt.\n\n"
            "## Benefits\n\n"
            "RAG reduces hallucination by grounding answers in real documents. It also allows "
            "updating knowledge without retraining the model — just update the document store.\n\n"
            "## Challenges\n\n"
            "Chunking strategy matters: too small chunks lose context, too large chunks add noise. "
            "Embedding quality directly affects retrieval quality. And the generation prompt must "
            "clearly instruct the model to use only the provided context.\n"
        )

    num_chunks = pipeline.ingest(data_dir)
    print(f"Ingested {num_chunks} chunks")

    question = "How does RAG work?"
    print(f"\nQuestion: {question}")
    result = pipeline.query(question)
    print(f"\nAnswer: {result['answer']}")
    print(f"\nSources ({len(result['sources'])}):")
    for src in result["sources"]:
        print(f"  - {src['source']}, chunk {src['chunk']}: {src['preview'][:80]}...")


if __name__ == "__main__":
    main()
