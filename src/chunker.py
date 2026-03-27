"""Text chunking strategies for document processing."""

import logging
import re
from abc import ABC, abstractmethod

from .document_loader import Document

logger = logging.getLogger(__name__)


class ChunkingStrategy(ABC):
    """Abstract base for text chunking strategies."""

    @abstractmethod
    def chunk(self, document: Document) -> list[Document]:
        """Split a document into chunks."""
        ...


class FixedSizeChunker(ChunkingStrategy):
    """Fixed-size character chunking with overlap.

    Splits text into chunks of exactly `chunk_size` characters
    with `overlap` characters shared between consecutive chunks.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, document: Document) -> list[Document]:
        """Split document into fixed-size chunks."""
        text = document.content
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    Document(
                        content=chunk_text,
                        metadata={
                            **document.metadata,
                            "chunk_index": str(len(chunks)),
                            "chunk_strategy": "fixed",
                        },
                    )
                )
            start += self.chunk_size - self.overlap

        logger.debug("Fixed chunking: %d chunks from %s", len(chunks), document.source)
        return chunks


class RecursiveChunker(ChunkingStrategy):
    """Recursive text splitting that respects document structure.

    Tries to split on paragraph boundaries first, then sentences,
    then falls back to character-level splitting.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = ["\n\n", "\n", ". ", " "]

    def chunk(self, document: Document) -> list[Document]:
        """Split document using recursive separator hierarchy."""
        texts = self._recursive_split(document.content, self.separators)
        chunks = self._merge_splits(texts)

        result = []
        for i, chunk_text in enumerate(chunks):
            if chunk_text.strip():
                result.append(
                    Document(
                        content=chunk_text.strip(),
                        metadata={
                            **document.metadata,
                            "chunk_index": str(i),
                            "chunk_strategy": "recursive",
                        },
                    )
                )

        logger.debug("Recursive chunking: %d chunks from %s", len(result), document.source)
        return result

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using separator hierarchy."""
        if not separators:
            return [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        separator = separators[0]
        splits = text.split(separator)

        good_splits: list[str] = []
        for split in splits:
            if len(split) <= self.chunk_size:
                good_splits.append(split)
            else:
                good_splits.extend(self._recursive_split(split, separators[1:]))

        return good_splits

    def _merge_splits(self, splits: list[str]) -> list[str]:
        """Merge small splits into chunks respecting the size limit."""
        chunks: list[str] = []
        current = ""

        for split in splits:
            if len(current) + len(split) + 1 <= self.chunk_size:
                current = f"{current} {split}".strip() if current else split
            else:
                if current:
                    chunks.append(current)
                current = split

        if current:
            chunks.append(current)

        return chunks


class SemanticChunker(ChunkingStrategy):
    """Semantic chunking based on topic boundaries.

    Splits on section headers, topic shifts, and natural document boundaries.
    """

    def __init__(self, chunk_size: int = 512) -> None:
        self.chunk_size = chunk_size
        self._header_pattern = re.compile(r"^#{1,6}\s+.+$", re.MULTILINE)

    def chunk(self, document: Document) -> list[Document]:
        """Split document on semantic boundaries (headers, sections)."""
        text = document.content
        sections = self._split_on_headers(text)

        chunks = []
        for section in sections:
            if len(section) <= self.chunk_size:
                if section.strip():
                    chunks.append(section.strip())
            else:
                # Fall back to paragraph splitting for long sections
                paragraphs = section.split("\n\n")
                current = ""
                for para in paragraphs:
                    if len(current) + len(para) + 2 <= self.chunk_size:
                        current = f"{current}\n\n{para}".strip() if current else para
                    else:
                        if current.strip():
                            chunks.append(current.strip())
                        current = para
                if current.strip():
                    chunks.append(current.strip())

        result = []
        for i, chunk_text in enumerate(chunks):
            result.append(
                Document(
                    content=chunk_text,
                    metadata={
                        **document.metadata,
                        "chunk_index": str(i),
                        "chunk_strategy": "semantic",
                    },
                )
            )

        logger.debug("Semantic chunking: %d chunks from %s", len(result), document.source)
        return result

    def _split_on_headers(self, text: str) -> list[str]:
        """Split text on markdown headers."""
        matches = list(self._header_pattern.finditer(text))
        if not matches:
            return [text]

        sections = []
        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            sections.append(text[start:end])

        # Include any text before the first header
        if matches[0].start() > 0:
            sections.insert(0, text[:matches[0].start()])

        return sections


def get_chunker(strategy: str = "recursive", chunk_size: int = 512, overlap: int = 50) -> ChunkingStrategy:
    """Factory function to create a chunking strategy."""
    strategies: dict[str, type[ChunkingStrategy]] = {
        "fixed": FixedSizeChunker,
        "recursive": RecursiveChunker,
        "semantic": SemanticChunker,
    }
    cls = strategies.get(strategy)
    if cls is None:
        raise ValueError(f"Unknown strategy: {strategy}. Options: {list(strategies.keys())}")

    if strategy == "semantic":
        return cls(chunk_size=chunk_size)
    return cls(chunk_size=chunk_size, overlap=overlap)
