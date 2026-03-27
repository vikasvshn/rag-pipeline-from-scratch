"""Tests for document loaders."""

import tempfile
from pathlib import Path

import pytest

from src.document_loader import DocumentLoader, MarkdownLoader


class TestMarkdownLoader:
    """Tests for the markdown loader."""

    def test_load_markdown(self, tmp_path: Path) -> None:
        md_file = tmp_path / "test.md"
        md_file.write_text("# Title\n\nSome content here.")
        loader = MarkdownLoader()
        docs = loader.load(md_file)
        assert len(docs) == 1
        assert "Title" in docs[0].content
        assert docs[0].metadata["format"] == "markdown"

    def test_empty_file(self, tmp_path: Path) -> None:
        md_file = tmp_path / "empty.md"
        md_file.write_text("")
        loader = MarkdownLoader()
        docs = loader.load(md_file)
        assert len(docs) == 0

    def test_missing_file(self) -> None:
        loader = MarkdownLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("/nonexistent/file.md")


class TestDocumentLoader:
    """Tests for the unified document loader."""

    def test_dispatch_markdown(self, tmp_path: Path) -> None:
        md_file = tmp_path / "test.md"
        md_file.write_text("# Test\n\nContent.")
        loader = DocumentLoader()
        docs = loader.load(md_file)
        assert len(docs) == 1

    def test_unsupported_format(self, tmp_path: Path) -> None:
        bad_file = tmp_path / "test.xlsx"
        bad_file.write_text("data")
        loader = DocumentLoader()
        with pytest.raises(ValueError, match="Unsupported"):
            loader.load(bad_file)

    def test_load_directory(self, tmp_path: Path) -> None:
        (tmp_path / "a.md").write_text("# Doc A\n\nContent A")
        (tmp_path / "b.txt").write_text("Plain text B")
        (tmp_path / "c.csv").write_text("ignored")
        loader = DocumentLoader()
        docs = loader.load_directory(tmp_path)
        assert len(docs) == 2
