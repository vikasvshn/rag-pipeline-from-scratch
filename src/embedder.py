"""Embedding generation — OpenAI and local sentence-transformers support."""

import logging
from abc import ABC, abstractmethod

import numpy as np
from openai import OpenAI

from .config import RAGConfig

logger = logging.getLogger(__name__)


class Embedder(ABC):
    """Abstract base for embedding generators."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a single query."""
        return self.embed_texts([query])[0]


class OpenAIEmbedder(Embedder):
    """Generate embeddings using OpenAI's API."""

    def __init__(self, config: RAGConfig) -> None:
        self.client = OpenAI(api_key=config.api_key)
        self.model = config.embedding_model
        self.dimensions = config.embedding_dimensions

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Generate embeddings via OpenAI API."""
        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
            dimensions=self.dimensions,
        )
        vectors = [item.embedding for item in response.data]
        return np.array(vectors, dtype=np.float32)


class LocalEmbedder(Embedder):
    """Generate embeddings using sentence-transformers (local, no API needed)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        logger.info("Loaded local embedding model: %s", model_name)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Generate embeddings locally."""
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return np.array(embeddings, dtype=np.float32)


def get_embedder(config: RAGConfig, use_local: bool = False) -> Embedder:
    """Factory to create the appropriate embedder."""
    if use_local:
        return LocalEmbedder()
    if not config.api_key:
        logger.warning("No API key; falling back to local embedder.")
        return LocalEmbedder()
    return OpenAIEmbedder(config)
