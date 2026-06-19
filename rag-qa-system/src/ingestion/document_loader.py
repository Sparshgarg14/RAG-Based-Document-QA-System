"""
ingestion/document_loader.py

Loads documents from multiple sources (PDF, text, URL)
and chunks them with configurable overlap.
"""

import os
from pathlib import Path
from typing import List

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from loguru import logger


class DocumentLoader:
    """Loads and chunks documents from PDF, text files, or URLs."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def load_pdf(self, path: str) -> List[Document]:
        logger.info(f"Loading PDF: {path}")
        loader = PyPDFLoader(path)
        docs = loader.load()
        return self._chunk_and_tag(docs, source=Path(path).name, source_type="pdf")

    def load_text(self, path: str) -> List[Document]:
        logger.info(f"Loading text file: {path}")
        loader = TextLoader(path, encoding="utf-8")
        docs = loader.load()
        return self._chunk_and_tag(docs, source=Path(path).name, source_type="text")

    def load_url(self, url: str) -> List[Document]:
        logger.info(f"Loading URL: {url}")
        loader = WebBaseLoader(url)
        docs = loader.load()
        return self._chunk_and_tag(docs, source=url, source_type="web")

    def load_directory(self, directory: str) -> List[Document]:
        """Load all supported files from a directory."""
        all_docs = []
        dir_path = Path(directory)

        for file_path in dir_path.rglob("*"):
            if file_path.suffix == ".pdf":
                all_docs.extend(self.load_pdf(str(file_path)))
            elif file_path.suffix in (".txt", ".md"):
                all_docs.extend(self.load_text(str(file_path)))

        logger.info(f"Loaded {len(all_docs)} chunks from {directory}")
        return all_docs

    def _chunk_and_tag(
        self, docs: List[Document], source: str, source_type: str
    ) -> List[Document]:
        chunks = self.splitter.split_documents(docs)
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                "source": source,
                "source_type": source_type,
                "chunk_index": i,
            })
        logger.debug(f"  → {len(chunks)} chunks from '{source}'")
        return chunks
