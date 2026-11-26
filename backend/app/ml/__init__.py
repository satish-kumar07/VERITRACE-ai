"""ML module — embedding, NLI classification, evidence retrieval, and credibility."""

from app.ml.embeddings import EmbeddingService
from app.ml.nli_classifier import NLIClassifier
from app.ml.evidence_retrieval import EvidenceRetriever, chunk_article
from app.ml.credibility import assess_source, assess_all_sources

__all__ = [
    "EmbeddingService",
    "NLIClassifier",
    "EvidenceRetriever",
    "chunk_article",
    "assess_source",
    "assess_all_sources",
]
