"""
FAISS vector store module.

Stores chunk embeddings in a local FAISS index (IndexFlatIP for cosine similarity)
alongside chunk metadata in a JSON file.
"""

import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np

DEFAULT_DATA_DIR = Path(__file__).parent.parent.parent / "data" / "faiss"
INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "metadata.json"


class FaissVectorStore:
    """FAISS-backed local vector store with JSON metadata persistence."""

    def __init__(self, data_dir: Optional[Path | str] = None):
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self.index = None
        self.chunks: List[Dict[str, str]] = []

    @property
    def index_path(self) -> Path:
        return self.data_dir / INDEX_FILENAME

    @property
    def metadata_path(self) -> Path:
        return self.data_dir / METADATA_FILENAME

    def is_indexed(self) -> bool:
        """Check if index files exist on disk or index is currently in memory."""
        if self.index is not None and len(self.chunks) > 0:
            return True
        return self.index_path.exists() and self.metadata_path.exists()

    def build_index(
        self,
        chunks: List[Dict[str, str]],
        embeddings: np.ndarray,
    ) -> None:
        """
        Build a FAISS IndexFlatIP from normalized embeddings and chunk metadata.
        """
        import faiss

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunks count ({len(chunks)}) does not match embeddings count ({len(embeddings)})"
            )

        if len(chunks) == 0:
            raise ValueError("Cannot build index with 0 chunks.")

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        # Ensure float32 array in C-contiguous order
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index.add(vectors)
        self.chunks = list(chunks)

    def save(self, data_dir: Optional[Path | str] = None) -> None:
        """Persist FAISS index and metadata to disk."""
        import faiss

        target_dir = Path(data_dir) if data_dir else self.data_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        if self.index is None:
            raise RuntimeError("Cannot save an uninitialized vector index.")

        faiss.write_index(self.index, str(target_dir / INDEX_FILENAME))
        (target_dir / METADATA_FILENAME).write_text(
            json.dumps(self.chunks, indent=2), encoding="utf-8"
        )

    def load(self, data_dir: Optional[Path | str] = None) -> bool:
        """
        Load FAISS index and metadata from disk. Returns True if successful.
        """
        import faiss

        target_dir = Path(data_dir) if data_dir else self.data_dir
        idx_path = target_dir / INDEX_FILENAME
        meta_path = target_dir / METADATA_FILENAME

        if not idx_path.exists() or not meta_path.exists():
            return False

        try:
            self.index = faiss.read_index(str(idx_path))
            self.chunks = json.loads(meta_path.read_text(encoding="utf-8"))
            return True
        except Exception:
            return False

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 4,
    ) -> List[Dict]:
        """
        Query the FAISS index and return top-k most similar chunks with similarity scores.
        """
        if self.index is None:
            if not self.load():
                raise RuntimeError(
                    "FAISS index not loaded. Build or load an index before searching."
                )

        if self.index.ntotal == 0:
            return []

        k = min(top_k, self.index.ntotal)
        vector = np.ascontiguousarray(query_vector, dtype=np.float32)
        scores, indices = self.index.search(vector, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk_data = dict(self.chunks[idx])
            chunk_data["score"] = float(score)
            results.append(chunk_data)

        return results
