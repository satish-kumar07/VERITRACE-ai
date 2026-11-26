"""Evidence retrieval using FAISS vector similarity search with pure-numpy fallback."""
import re
from typing import List, Optional
import numpy as np

from app.core.logging import get_logger
from app.ml.embeddings import EmbeddingService
from app.schemas.models import EvidenceChunk, SourceArticle

logger = get_logger(__name__)


class EvidenceRetriever:
    """Retrieves relevant evidence for claims using FAISS or dense cosine similarity."""

    def __init__(self):
        self.embedding_service = EmbeddingService.get_instance()
        self.index = None
        self.chunks: List[EvidenceChunk] = []
        self.embeddings: Optional[np.ndarray] = None
        self._use_faiss = False

        try:
            import faiss
            self._faiss_module = faiss
            self._use_faiss = True
        except Exception as e:
            logger.info(f"FAISS module unavailable ({e}); using high-efficiency NumPy dense vector retrieval.")
            self._use_faiss = False

    def build_index(self, chunks: List[EvidenceChunk]):
        """Build vector index from evidence chunks."""
        if not chunks:
            logger.warning("No chunks to index")
            return

        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.embeddings = self.embedding_service.encode(texts)

        if self._use_faiss:
            try:
                dim = self.embeddings.shape[1]
                self.index = self._faiss_module.IndexFlatIP(dim)
                self.index.add(self.embeddings.astype(np.float32))
                logger.info(f"Built FAISS index with {len(chunks)} chunks, dim={dim}")
                return
            except Exception as e:
                logger.warning(f"FAISS indexing failed ({e}); falling back to NumPy matrix search.")
                self._use_faiss = False

        logger.info(f"Built NumPy dense index with {len(chunks)} chunks.")

    def retrieve(self, query: str, top_k: int = 10) -> List[EvidenceChunk]:
        """Retrieve top-K evidence chunks for a query."""
        if self.embeddings is None or not self.chunks:
            return []

        query_emb = self.embedding_service.encode_single(query).astype(np.float32)
        k = min(top_k, len(self.chunks))

        if self._use_faiss and self.index is not None:
            try:
                q_reshaped = query_emb.reshape(1, -1)
                scores, indices = self.index.search(q_reshaped, k)
                results = []
                for score, idx in zip(scores[0], indices[0]):
                    if 0 <= idx < len(self.chunks):
                        chunk = self.chunks[idx].model_copy()
                        chunk.similarity_score = float(score)
                        results.append(chunk)
                return results
            except Exception as e:
                logger.warning(f"FAISS search failed ({e}); using NumPy search.")

        # High-performance NumPy dot product (cosine similarity since vectors are unit normalized)
        dot_products = np.dot(self.embeddings, query_emb)
        top_indices = np.argsort(dot_products)[::-1][:k]

        results = []
        for idx in top_indices:
            chunk = self.chunks[idx].model_copy()
            chunk.similarity_score = float(dot_products[idx])
            results.append(chunk)

        return results

    def retrieve_for_claim(
        self, claim_text: str, claim_id: str, top_k: int = 10
    ) -> List[EvidenceChunk]:
        """Retrieve and tag evidence for a specific claim."""
        results = self.retrieve(claim_text, top_k)
        for chunk in results:
            chunk.claim_id = claim_id
        return results


def chunk_article(
    article: SourceArticle, chunk_size: int = 300, overlap: int = 50
) -> List[EvidenceChunk]:
    """Split an article into overlapping text chunks."""
    text = article.text.strip()
    if not text:
        return []

    # Sentence split using standard re
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: List[EvidenceChunk] = []
    current_chunk: List[str] = []
    current_len = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        words = sentence.split()

        if current_len + len(words) > chunk_size and current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append(
                EvidenceChunk(
                    source_url=article.url,
                    source_title=article.title,
                    text=chunk_text,
                )
            )
            overlap_words = (
                current_chunk[-overlap:]
                if len(current_chunk) > overlap
                else current_chunk
            )
            current_chunk = overlap_words + words
            current_len = len(current_chunk)
        else:
            current_chunk.extend(words)
            current_len += len(words)

    if current_chunk:
        chunk_text = " ".join(current_chunk)
        chunks.append(
            EvidenceChunk(
                source_url=article.url,
                source_title=article.title,
                text=chunk_text,
            )
        )

    return chunks
