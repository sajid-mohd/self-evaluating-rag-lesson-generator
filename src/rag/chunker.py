"""
Markdown chunker module.

Splits structured knowledge documents into semantic section chunks,
preserving titles, metadata, and context for vector indexing.
"""

import re
from typing import List, Dict, Optional


def chunk_markdown_document(
    document: Dict[str, str],
    min_chunk_len: int = 50,
) -> List[Dict[str, str]]:
    """
    Split a markdown document into semantic section chunks based on markdown headers.

    Each chunk contains:
    - chunk_id: unique identifier (filename#section-slug)
    - title: section heading (e.g., "What RAG is")
    - content: raw body text of the section
    - text: full text used for embedding (Title + content)
    - source: source file path or filename
    """
    text = document.get("text", "").strip()
    filename = document.get("filename", "doc")
    source = document.get("source", filename)

    if not text:
        return []

    # Split on markdown headers (# Header 1, ## Header 2, ### Header 3)
    header_pattern = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
    matches = list(header_pattern.finditer(text))

    chunks: List[Dict[str, str]] = []

    if not matches:
        # Fallback: treat entire document as one chunk
        chunks.append({
            "chunk_id": f"{filename}#main",
            "title": "Main Content",
            "content": text,
            "text": text,
            "source": source,
        })
        return chunks

    # Handle preamble before the first header if any
    first_start = matches[0].start()
    if first_start > 0:
        preamble = text[:first_start].strip()
        if len(preamble) >= min_chunk_len:
            chunks.append({
                "chunk_id": f"{filename}#overview",
                "title": "Overview",
                "content": preamble,
                "text": f"Overview\n{preamble}",
                "source": source,
            })

    for i, match in enumerate(matches):
        header_level = match.group(1)
        title = match.group(2).strip()
        start_idx = match.end()
        end_idx = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        body = text[start_idx:end_idx].strip()
        if not body and i + 1 < len(matches):
            continue

        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        chunk_id = f"{filename}#{slug}"
        full_text = f"{title}\n{body}" if body else title

        chunks.append({
            "chunk_id": chunk_id,
            "title": title,
            "content": body,
            "text": full_text,
            "source": source,
        })

    return chunks


def chunk_documents(
    documents: List[Dict[str, str]],
    min_chunk_len: int = 50,
) -> List[Dict[str, str]]:
    """Chunk a list of document dictionaries into a flat list of chunks."""
    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_markdown_document(doc, min_chunk_len=min_chunk_len))
    return all_chunks
