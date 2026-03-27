"""Document loaders for PDF and Markdown files."""

import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """A loaded document with content and metadata."""

    content: str
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def source(self) -> str:
        """Return the source file path."""
        return self.metadata.get("source", "unknown")


class PDFLoader:
    """Load text content from PDF files using PyMuPDF."""

    def load(self, file_path: str | Path) -> list[Document]:
        """Load a PDF file and return one Document per page."""
        import fitz  # PyMuPDF

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        documents = []
        doc = fitz.open(str(path))
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text().strip()
            if text:
                documents.append(
                    Document(
                        content=text,
                        metadata={
                            "source": str(path),
                            "page": str(page_num + 1),
                            "format": "pdf",
                        },
                    )
                )
        doc.close()
        logger.info("Loaded %d pages from %s", len(documents), path.name)
        return documents


class MarkdownLoader:
    """Load text content from Markdown files."""

    def load(self, file_path: str | Path) -> list[Document]:
        """Load a Markdown file as a single Document."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Markdown file not found: {path}")

        content = path.read_text(encoding="utf-8").strip()
        if not content:
            logger.warning("Empty markdown file: %s", path.name)
            return []

        documents = [
            Document(
                content=content,
                metadata={
                    "source": str(path),
                    "format": "markdown",
                },
            )
        ]
        logger.info("Loaded markdown: %s (%d chars)", path.name, len(content))
        return documents


class DocumentLoader:
    """Unified document loader that dispatches by file extension."""

    def __init__(self) -> None:
        self._loaders = {
            ".pdf": PDFLoader(),
            ".md": MarkdownLoader(),
            ".markdown": MarkdownLoader(),
            ".txt": MarkdownLoader(),  # Plain text uses same loader
        }

    def load(self, file_path: str | Path) -> list[Document]:
        """Load a document file, dispatching by extension."""
        path = Path(file_path)
        ext = path.suffix.lower()
        loader = self._loaders.get(ext)
        if loader is None:
            raise ValueError(f"Unsupported file format: {ext}. Supported: {list(self._loaders.keys())}")
        return loader.load(path)

    def load_directory(self, dir_path: str | Path, glob_pattern: str = "**/*") -> list[Document]:
        """Load all supported documents from a directory."""
        directory = Path(dir_path)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        documents = []
        for path in sorted(directory.glob(glob_pattern)):
            if path.suffix.lower() in self._loaders:
                try:
                    documents.extend(self.load(path))
                except Exception:
                    logger.exception("Failed to load %s", path)

        logger.info("Loaded %d documents from %s", len(documents), directory)
        return documents
