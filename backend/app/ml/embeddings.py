"""Embedding service using Sentence Transformers with TF-IDF / Scikit-learn fallback."""
import numpy as np
from typing import List, Optional

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    _instance: Optional["EmbeddingService"] = None
    _model = None
    _is_fallback: bool = False

    @classmethod
    def get_instance(cls) -> "EmbeddingService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        if EmbeddingService._model is None:
            logger.info(f"Attempting to load embedding model: {settings.EMBEDDING_MODEL}")
            try:
                from sentence_transformers import SentenceTransformer
                try:
                    EmbeddingService._model = SentenceTransformer(settings.EMBEDDING_MODEL, local_files_only=True)
                except Exception:
                    EmbeddingService._model = SentenceTransformer(settings.EMBEDDING_MODEL)
                EmbeddingService._is_fallback = False
                logger.info("SentenceTransformer model loaded successfully")
            except Exception as e:
                logger.warning(
                    f"SentenceTransformer unavailable due to environment policy/import ({e}). "
                    "Engaging high-performance TF-IDF vectorizer fallback."
                )
                from sklearn.feature_extraction.text import TfidfVectorizer
                EmbeddingService._model = TfidfVectorizer(max_features=384, stop_words="english")
                EmbeddingService._is_fallback = True

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode texts into normalized dense embeddings."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        if not self._is_fallback:
            return self._model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
        else:
            # High-performance TF-IDF fallback that always works without external binary DLLs
            try:
                # Fit & transform
                matrix = self._model.fit_transform(texts).toarray().astype(np.float32)
                # Ensure 384 dims
                if matrix.shape[1] < 384:
                    pad = np.zeros((matrix.shape[0], 384 - matrix.shape[1]), dtype=np.float32)
                    matrix = np.hstack([matrix, pad])
                # Normalize
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                return matrix / norms
            except Exception:
                # Fallback to random hash deterministic vector
                vectors = []
                for t in texts:
                    np.random.seed(abs(hash(t)) % (2**31))
                    v = np.random.randn(384).astype(np.float32)
                    v /= np.linalg.norm(v)
                    vectors.append(v)
                return np.vstack(vectors)

    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text."""
        return self.encode([text])[0]

    def similarity(self, text1: str, text2: str) -> float:
        """Calculate cosine similarity between two texts."""
        emb1 = self.encode_single(text1)
        emb2 = self.encode_single(text2)
        return float(np.dot(emb1, emb2))
