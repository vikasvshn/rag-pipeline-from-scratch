"""Configuration management for the RAG pipeline."""

import logging
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


@dataclass
class RAGConfig:
    """Complete RAG pipeline configuration."""

    # API
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    chat_model: str = field(default_factory=lambda: os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"))
    embedding_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    embedding_dimensions: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSIONS", "384"))
    )

    # Chunking
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "512")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "50")))
    chunking_strategy: str = field(
        default_factory=lambda: os.getenv("CHUNKING_STRATEGY", "recursive")
    )

    # Retrieval
    top_k: int = field(default_factory=lambda: int(os.getenv("RETRIEVAL_TOP_K", "5")))
    use_mmr: bool = field(
        default_factory=lambda: os.getenv("USE_MMR", "true").lower() == "true"
    )
    mmr_lambda: float = field(
        default_factory=lambda: float(os.getenv("MMR_LAMBDA", "0.7"))
    )

    # Storage
    chroma_persist_dir: str = field(
        default_factory=lambda: os.getenv("CHROMA_PERSIST_DIR", "./chroma_data")
    )

    def __post_init__(self) -> None:
        if not self.api_key:
            logger.warning("OPENAI_API_KEY not set.")


def get_config() -> RAGConfig:
    """Return the current RAG configuration."""
    return RAGConfig()
