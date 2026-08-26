"""
Retriever module.

High-level interface for semantic search:
Query -> Embedding -> FAISS Top-K -> Formatted Context Chunks.
"""

from pathlib import Path
from typing import List, Dict, Optional

from .loader import load_all_reference_documents
from .chunker import chunk_documents
from .embeddings import EmbeddingModel
from .vector_store import FaissVectorStore


def build_search_query(topic: str) -> str:
    """
    Construct a rich semantic search query tailored for beginner lesson generation.
    Expands simple topic names into key pedagogical sub-topics.
    """
    cleaned_topic = topic.strip()
    return (
        f"Teach a complete beginner: {cleaned_topic}. "
        "Need information about: what it is, why it matters, "
        "how retrieval works, embeddings, vector databases, "
        "examples, and hallucinations."
    )


def build_index_from_documents(
    reference_dir: Optional[Path | str] = None,
    data_dir: Optional[Path | str] = None,
    embedding_model: Optional[EmbeddingModel] = None,
) -> FaissVectorStore:
    """
    Load all documents, chunk them, compute embeddings, and persist to FAISS vector store.
    """
    documents = load_all_reference_documents(reference_dir)
    if not documents:
        raise ValueError(f"No reference documents found in {reference_dir or 'default reference dir'}")

    chunks = chunk_documents(documents)
    if not chunks:
        raise ValueError("No chunks generated from reference documents.")

    embedder = embedding_model or EmbeddingModel()
    texts = [c["text"] for c in chunks]
    embeddings = embedder.embed_texts(texts)

    store = FaissVectorStore(data_dir)
    store.build_index(chunks, embeddings)
    store.save()
    return store


def retrieve(
    topic_or_query: str,
    top_k: int = 4,
    auto_build: bool = True,
    data_dir: Optional[Path | str] = None,
    reference_dir: Optional[Path | str] = None,
    embedding_model: Optional[EmbeddingModel] = None,
) -> List[Dict]:
    """
    Retrieve top-k relevant knowledge chunks for a topic or query.

    Auto-builds FAISS index if not present and auto_build is True.
    """
    store = FaissVectorStore(data_dir)

    if not store.is_indexed():
        if auto_build:
            store = build_index_from_documents(
                reference_dir=reference_dir,
                data_dir=data_dir,
                embedding_model=embedding_model,
            )
        else:
            raise RuntimeError("FAISS index does not exist and auto_build is False.")
    else:
        if store.index is None:
            store.load()

    embedder = embedding_model or EmbeddingModel()
    
    # If the input is a short topic string, expand it with contextual keywords
    if len(topic_or_query.split()) <= 10:
        search_query = build_search_query(topic_or_query)
    else:
        search_query = topic_or_query

    query_vec = embedder.embed_query(search_query)
    results = store.search(query_vec, top_k=top_k)
    return results


def format_retrieved_context(chunks: List[Dict]) -> str:
    """
    Format retrieved chunks into a clean, structured context block for LLM prompts.
    """
    if not chunks:
        return "No relevant reference material found."

    formatted_chunks = []
    for i, chunk in enumerate(chunks, 1):
        title = chunk.get("title", f"Chunk {i}")
        source = chunk.get("source", "reference")
        score = chunk.get("score")
        score_str = f" (relevance: {score:.2f})" if score is not None else ""
        content = chunk.get("content") or chunk.get("text", "")

        header = f"[Chunk {i}: {title}{score_str}]"
        formatted_chunks.append(f"{header}\n{content.strip()}")

    return "\n\n".join(formatted_chunks)
