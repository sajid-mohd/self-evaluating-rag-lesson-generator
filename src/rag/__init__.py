"""
RAG package.

Provides document loading, chunking, embeddings, FAISS vector store,
and semantic retrieval.
"""

from .loader import load_document, load_all_reference_documents
from .chunker import chunk_markdown_document, chunk_documents
from .embeddings import EmbeddingModel
from .vector_store import FaissVectorStore
from .retriever import (
    build_search_query,
    build_index_from_documents,
    retrieve,
    format_retrieved_context,
)

__all__ = [
    "load_document",
    "load_all_reference_documents",
    "chunk_markdown_document",
    "chunk_documents",
    "EmbeddingModel",
    "FaissVectorStore",
    "build_search_query",
    "build_index_from_documents",
    "retrieve",
    "format_retrieved_context",
]
