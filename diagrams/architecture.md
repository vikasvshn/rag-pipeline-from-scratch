# RAG Pipeline Diagrams

## Ingestion Pipeline

```mermaid
flowchart LR
    subgraph Ingestion
        FILES[PDF / Markdown Files] --> LOADER[Document Loader]
        LOADER --> CHUNKER[Text Chunker<br/>Fixed / Recursive / Semantic]
        CHUNKER --> EMBEDDER[Embedding Generator<br/>OpenAI / sentence-transformers]
        EMBEDDER --> STORE[(ChromaDB<br/>Vector Store)]
    end
```

## Query Pipeline

```mermaid
flowchart LR
    subgraph Query
        Q[User Question] --> QE[Query Embedding]
        QE --> RETRIEVE{Retrieval Strategy}
        RETRIEVE -->|Similarity| SIM[Top-K Similar Chunks]
        RETRIEVE -->|MMR| MMR[Diverse Relevant Chunks]
        SIM --> CONTEXT[Context Assembly]
        MMR --> CONTEXT
        CONTEXT --> LLM[LLM Generation<br/>with Citations]
        LLM --> ANS[Grounded Answer<br/>+ Source References]
    end
```

## Chunking Strategy Comparison

```mermaid
flowchart TD
    DOC[Original Document] --> CHOICE{Strategy}

    CHOICE -->|Fixed| FIXED[Fixed-Size Chunks<br/>Equal character length<br/>with overlap]
    CHOICE -->|Recursive| REC[Recursive Chunks<br/>Split on paragraphs → sentences → chars]
    CHOICE -->|Semantic| SEM[Semantic Chunks<br/>Split on headers and topic boundaries]

    FIXED --> F1[Chunk 1: 512 chars]
    FIXED --> F2[Chunk 2: 512 chars]
    FIXED --> F3[Chunk 3: 512 chars]

    REC --> R1[Chunk 1: Paragraph A]
    REC --> R2[Chunk 2: Paragraph B+C]
    REC --> R3[Chunk 3: Paragraph D]

    SEM --> S1["Chunk 1: ## Introduction"]
    SEM --> S2["Chunk 2: ## Methods"]
    SEM --> S3["Chunk 3: ## Results"]

    style FIXED fill:#fdd
    style REC fill:#dfd
    style SEM fill:#ddf
```
