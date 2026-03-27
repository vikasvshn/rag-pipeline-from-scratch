"""Example: Basic RAG query flow.

Usage:
    python -m examples.basic_rag_query
"""

from pathlib import Path

from src.chunker import RecursiveChunker
from src.config import get_config
from src.document_loader import MarkdownLoader
from src.embedder import get_embedder
from src.generator import RAGGenerator
from src.vector_store import ChromaVectorStore


def main() -> None:
    config = get_config()

    # 1. Load a document
    sample = Path("data/sample.md")
    sample.parent.mkdir(exist_ok=True)
    if not sample.exists():
        sample.write_text(
            "# Machine Learning Basics\n\n"
            "Machine learning is a subset of artificial intelligence that enables "
            "systems to learn from data. Supervised learning uses labeled examples. "
            "Unsupervised learning finds patterns in unlabeled data.\n\n"
            "# Deep Learning\n\n"
            "Deep learning uses neural networks with many layers. CNNs are used for "
            "images, RNNs for sequences, and Transformers for language tasks.\n"
        )

    loader = MarkdownLoader()
    docs = loader.load(sample)
    print(f"Loaded {len(docs)} documents")

    # 2. Chunk
    chunker = RecursiveChunker(chunk_size=200, overlap=30)
    chunks = []
    for doc in docs:
        chunks.extend(chunker.chunk(doc))
    print(f"Created {len(chunks)} chunks")

    # 3. Embed and store
    embedder = get_embedder(config)
    texts = [c.content for c in chunks]
    embeddings = embedder.embed_texts(texts)

    store = ChromaVectorStore(collection_name="example_basic")
    store.add_documents(chunks, embeddings)

    # 4. Query
    question = "What is deep learning?"
    query_emb = embedder.embed_query(question)
    results = store.similarity_search(query_emb, top_k=3)

    print(f"\nQuestion: {question}")
    print(f"\nRetrieved {len(results)} chunks:")
    for i, doc in enumerate(results):
        print(f"  {i+1}. {doc.content[:100]}...")

    # 5. Generate answer
    generator = RAGGenerator(config)
    answer = generator.generate(question, results)
    print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    main()
