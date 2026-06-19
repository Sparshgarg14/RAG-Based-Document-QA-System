"""
scripts/ingest.py

Run this once to embed your documents and build the ChromaDB store.

Usage:
    python scripts/ingest.py --source ./data/docs
    python scripts/ingest.py --urls https://example.com/page1 https://example.com/page2
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
from loguru import logger
from src.rag_pipeline import RAGPipeline

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG vector store.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=str, help="Directory containing PDF/txt/md files")
    group.add_argument("--urls", nargs="+", help="List of URLs to ingest")
    args = parser.parse_args()

    pipeline = RAGPipeline()

    if args.source:
        logger.info(f"Ingesting directory: {args.source}")
        count = pipeline.ingest_directory(args.source)
    else:
        logger.info(f"Ingesting {len(args.urls)} URLs")
        count = pipeline.ingest_urls(args.urls)

    logger.info(f"Done. {count} chunks indexed.")


if __name__ == "__main__":
    main()
