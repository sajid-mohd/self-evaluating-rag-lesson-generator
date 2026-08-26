"""
Unit tests for the RAG subsystem.

Tests document loading, markdown chunking, FAISS vector store persistence/search,
query formulation, and end-to-end semantic retrieval.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from src.rag.loader import load_document, load_all_reference_documents
from src.rag.chunker import chunk_markdown_document, chunk_documents
from src.rag.vector_store import FaissVectorStore
from src.rag.retriever import (
    build_search_query,
    format_retrieved_context,
    retrieve,
    build_index_from_documents,
)


# ---------------------------------------------------------------------------
# Loader Tests
# ---------------------------------------------------------------------------

class TestLoader:
    def test_load_document_success(self):
        ref_path = Path(__file__).parent.parent / "reference" / "rag_reference.md"
        doc = load_document(ref_path)
        assert "filename" in doc
        assert doc["filename"] == "rag_reference.md"
        assert "text" in doc
        assert len(doc["text"]) > 100

    def test_load_document_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_document(Path("non_existent_file.md"))

    def test_load_all_reference_documents(self):
        docs = load_all_reference_documents()
        assert len(docs) >= 1
        assert any(d["filename"] == "rag_reference.md" for d in docs)


# ---------------------------------------------------------------------------
# Chunker Tests
# ---------------------------------------------------------------------------

class TestChunker:
    def test_chunk_markdown_document_headers(self):
        sample_doc = {
            "filename": "test.md",
            "source": "reference/test.md",
            "text": (
                "# Main Title\n\nIntro text.\n\n"
                "## Section One\n\nDetails about section one.\n\n"
                "## Section Two\n\nDetails about section two."
            ),
        }
        chunks = chunk_markdown_document(sample_doc)
        assert len(chunks) >= 2
        titles = [c["title"] for c in chunks]
        assert "Section One" in titles
        assert "Section Two" in titles

    def test_chunk_fields(self):
        sample_doc = {
            "filename": "sample.md",
            "source": "reference/sample.md",
            "text": "## What is RAG\n\nRAG stands for Retrieval-Augmented Generation.",
        }
        chunks = chunk_markdown_document(sample_doc)
        assert len(chunks) == 1
        chunk = chunks[0]
        assert "chunk_id" in chunk
        assert "sample.md#what-is-rag" in chunk["chunk_id"]
        assert chunk["title"] == "What is RAG"
        assert "Retrieval-Augmented Generation" in chunk["content"]
        assert "What is RAG" in chunk["text"]

    def test_chunk_rag_reference(self):
        ref_path = Path(__file__).parent.parent / "reference" / "rag_reference.md"
        doc = load_document(ref_path)
        chunks = chunk_markdown_document(doc)
        # rag_reference.md has 5 sections: What RAG is, Why it exists, How it works, Key terms, Example
        assert len(chunks) >= 5
        titles = [c["title"] for c in chunks]
        assert any("What RAG is" in t for t in titles)
        assert any("Why it exists" in t for t in titles)
        assert any("How it works" in t for t in titles)


# ---------------------------------------------------------------------------
# Vector Store Tests (Isolated with synthetic embeddings)
# ---------------------------------------------------------------------------

class TestVectorStore:
    def test_build_and_search(self, tmp_path):
        store = FaissVectorStore(data_dir=tmp_path)
        chunks = [
            {"chunk_id": "c1", "title": "Chunk 1", "text": "Text 1", "content": "Content 1"},
            {"chunk_id": "c2", "title": "Chunk 2", "text": "Text 2", "content": "Content 2"},
        ]
        # 2 vectors of dimension 4, normalized
        embeddings = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=np.float32)

        store.build_index(chunks, embeddings)
        assert store.is_indexed()

        query = np.array([[0.9, 0.1, 0.0, 0.0]], dtype=np.float32)
        results = store.search(query, top_k=2)

        assert len(results) == 2
        assert results[0]["chunk_id"] == "c1"
        assert results[0]["score"] > results[1]["score"]

    def test_save_and_load(self, tmp_path):
        store = FaissVectorStore(data_dir=tmp_path)
        chunks = [
            {"chunk_id": "c1", "title": "Chunk 1", "text": "Text 1", "content": "Content 1"},
        ]
        embeddings = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        store.build_index(chunks, embeddings)
        store.save()

        assert (tmp_path / "index.faiss").exists()
        assert (tmp_path / "metadata.json").exists()

        new_store = FaissVectorStore(data_dir=tmp_path)
        loaded = new_store.load()
        assert loaded is True
        assert len(new_store.chunks) == 1
        assert new_store.chunks[0]["title"] == "Chunk 1"


# ---------------------------------------------------------------------------
# Retriever Tests
# ---------------------------------------------------------------------------

class TestRetriever:
    def test_build_search_query(self):
        query = build_search_query("RAG")
        assert "Teach a complete beginner: RAG" in query
        assert "embeddings" in query
        assert "vector databases" in query

    def test_format_retrieved_context(self):
        chunks = [
            {"title": "Section 1", "content": "Content 1", "source": "ref.md", "score": 0.88},
            {"title": "Section 2", "content": "Content 2", "source": "ref.md", "score": 0.75},
        ]
        formatted = format_retrieved_context(chunks)
        assert "[Chunk 1: Section 1 (relevance: 0.88)]" in formatted
        assert "Content 1" in formatted
        assert "[Chunk 2: Section 2 (relevance: 0.75)]" in formatted
        assert "Content 2" in formatted

    def test_format_empty_context(self):
        formatted = format_retrieved_context([])
        assert "No relevant reference material" in formatted

    def test_end_to_end_retrieve(self, tmp_path):
        """End-to-end retrieval with MiniLM indexing and query search."""
        index_dir = tmp_path / "faiss_test"
        chunks = retrieve("RAG", top_k=3, auto_build=True, data_dir=index_dir)
        assert len(chunks) == 3
        for c in chunks:
            assert "title" in c
            assert "content" in c
            assert "score" in c
            assert isinstance(c["score"], float)
