# RAG Pipeline from Scratch

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

A complete Retrieval-Augmented Generation system built from scratch — document ingestion, configurable chunking, embedding, vector storage, retrieval (similarity + MMR), and grounded answer generation with citations.

## Architecture Overview

```mermaid
flowchart LR
    subgraph Ingestion
        FILES[PDF / Markdown] --> LOADER[Document Loader]
        LOADER --> CHUNKER[Chunker<br/>Fixed / Recursive / Semantic]
        CHUNKER --> EMB[Embedder<br/>OpenAI / Local]
        EMB --> STORE[(ChromaDB)]
    end

    subgraph Query
        Q[Question] --> QE[Query Embedding]
        QE --> RET{Similarity / MMR}
        RET --> CTX[Context + Sources]
        CTX --> LLM[LLM Generation]
        LLM --> ANS[Answer + Citations]
    end

    STORE --> RET
```

## Concept Explanation

**Retrieval-Augmented Generation (RAG)** addresses a key limitation of large language models: they can hallucinate or lack access to specific, up-to-date information. RAG solves this by retrieving relevant documents from a knowledge base and injecting them as context into the LLM prompt.

This implementation covers the full RAG pipeline: loading documents (PDF and Markdown), splitting them into chunks using three different strategies, generating embeddings (via OpenAI API or local sentence-transformers), storing them in ChromaDB, and retrieving relevant chunks using either plain similarity search or Maximal Marginal Relevance (MMR) for diversity.

The generation step uses an LLM with a structured prompt that enforces source citations, ensuring answers are grounded in the retrieved context rather than the model's training data.

## Prerequisites

- **Python** 3.11+
- **OpenAI API key** for embeddings and generation (or use local sentence-transformers for embeddings)
- pip for package management

## Setup Guide

```bash
git clone <repo-url> && cd rag-pipeline-from-scratch

python -m venv .venv && source .venv/bin/activate

make setup

cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

make test
```

## Usage Examples

### Example 1: Complete Pipeline

```bash
make run
```

**Expected output:**
```
Ingested 5 chunks
Question: How does RAG work?
Answer: RAG works through a three-step process [Source: sample.md, chunk 1]:
1. Document Ingestion — documents are loaded, chunked, and embedded...
2. Retrieval — queries are embedded and used to find similar chunks...
3. Generation — retrieved chunks are injected as LLM context...
Sources (3):
  - sample.md, chunk 0: Retrieval-Augmented Generation (RAG) is a technique...
  - sample.md, chunk 1: 1. Document Ingestion: Documents are loaded...
  - sample.md, chunk 2: RAG reduces hallucination by grounding...
```

### Example 2: Compare Chunking Strategies

```bash
python -m examples.chunking_comparison
```

```
Strategy: Fixed (256 chars) — 6 chunks
  Chunk 0 (256 chars): # Introduction to Neural Networks...
  Chunk 1 (256 chars): organized in layers. The input layer...

Strategy: Recursive (256 chars) — 5 chunks
  Chunk 0 (248 chars): # Introduction to Neural Networks...
  Chunk 1 (210 chars): ## Types of Neural Networks...

Strategy: Semantic (256 chars) — 5 chunks
  Chunk 0 (180 chars): # Introduction to Neural Networks...
  Chunk 1 (245 chars): ## Types of Neural Networks...
```

## Chunking Strategies

```mermaid
flowchart TD
    DOC[Document] --> CHOICE{Strategy}
    CHOICE -->|Fixed| FIXED[Equal-size character windows<br/>with configurable overlap]
    CHOICE -->|Recursive| REC[Split on paragraphs first,<br/>then sentences, then characters]
    CHOICE -->|Semantic| SEM[Split on section headers<br/>and topic boundaries]

    style FIXED fill:#fdd
    style REC fill:#dfd
    style SEM fill:#ddf
```

| Strategy | Pros | Cons | Best For |
|----------|------|------|----------|
| **Fixed** | Simple, predictable | Splits mid-sentence | Uniform-length content |
| **Recursive** | Respects structure | May produce uneven chunks | General documents |
| **Semantic** | Preserves topics | Needs structured input | Markdown/docs with headers |

## Code Walkthrough

### Document Loading (`src/document_loader.py`)

```python
loader = DocumentLoader()
docs = loader.load("paper.pdf")      # PDF → one Document per page
docs = loader.load("notes.md")       # Markdown → single Document
docs = loader.load_directory("data/") # Batch loading
```

### Chunking (`src/chunker.py`)

```python
chunker = get_chunker("recursive", chunk_size=512, overlap=50)
chunks = chunker.chunk(document)
```

### MMR Retrieval (`src/vector_store.py`)

Maximal Marginal Relevance balances relevance and diversity:

```python
# lambda=1.0 → pure similarity, lambda=0.0 → pure diversity
results = store.mmr_search(query_emb, top_k=5, lambda_mult=0.7)
```

### Generation with Citations (`src/generator.py`)

```python
generator = RAGGenerator(config)
answer = generator.generate(question, context_docs)
# Returns: "Based on [Source: paper.pdf, chunk 3], RAG works by..."
```

## Query Pipeline Flow

```mermaid
sequenceDiagram
    participant U as User
    participant P as Pipeline
    participant E as Embedder
    participant V as Vector Store
    participant L as LLM

    U->>P: "How does RAG work?"
    P->>E: Embed query
    E-->>P: Query vector
    P->>V: Search (similarity or MMR)
    V-->>P: Top-K chunks + metadata
    P->>L: Context + Question prompt
    L-->>P: Answer with citations
    P-->>U: {answer, sources}
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | Required for API embeddings + generation |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | LLM for answer generation |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHUNK_SIZE` | `512` | Maximum chunk size in characters |
| `CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `CHUNKING_STRATEGY` | `recursive` | `fixed`, `recursive`, or `semantic` |
| `RETRIEVAL_TOP_K` | `5` | Number of chunks to retrieve |
| `USE_MMR` | `true` | Use MMR instead of plain similarity |
| `MMR_LAMBDA` | `0.7` | MMR diversity parameter (0=diverse, 1=relevant) |

## Evaluation Metrics

The evaluation module (`src/evaluate.py`) uses LLM-as-judge to score:

| Metric | Description | Range |
|--------|-------------|-------|
| **Faithfulness** | Is the answer supported by the context? | 0.0 - 1.0 |
| **Relevance** | Does the answer address the question? | 0.0 - 1.0 |
| **Context Precision** | Are the retrieved chunks relevant? | 0.0 - 1.0 |

```bash
make evaluate
```

## Limitations & Next Steps

**Limitations:**
- No hybrid search (combining keyword + vector search)
- Single-turn only — no conversation history
- Evaluation requires API calls (LLM-as-judge)
- No re-ranking step after initial retrieval
- ChromaDB only — no pluggable vector store backends (see vector-database-playground)

**Next Steps:**
- Add hybrid search with BM25 + vector retrieval
- Implement cross-encoder re-ranking
- Add conversation memory for multi-turn RAG
- Support more file formats (DOCX, HTML, CSV)
- Implement query decomposition for complex questions
- Add streaming generation support

## References

- [Retrieval-Augmented Generation (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [RAGAS: Evaluation Framework for RAG](https://docs.ragas.io/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [Sentence Transformers](https://www.sbert.net/)
- [Maximal Marginal Relevance (Carbonell & Goldstein, 1998)](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf)
