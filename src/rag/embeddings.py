"""
Embedding model abstraction.

Uses sentence-transformers (all-MiniLM-L6-v2) for local, fast semantic vectorization
with L2 normalization for cosine similarity search.
"""

from typing import List, Optional
import numpy as np


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingModel:
    """Wrapper around SentenceTransformer with lazy model loading."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed a list of text strings into a 2D float32 numpy array.
        Vectors are L2-normalized so inner product equals cosine similarity.
        """
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        model = self._get_model()
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.array(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into a 2D numpy array of shape (1, dimension)."""
        return self.embed_texts([query])
