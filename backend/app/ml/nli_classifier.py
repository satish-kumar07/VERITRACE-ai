"""Natural Language Inference classifier using DeBERTa cross-encoder with rule/overlap fallback."""
from typing import List, Tuple
import numpy as np

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.models import EvidenceRelation

logger = get_logger(__name__)

LABEL_MAP = {
    "contradiction": EvidenceRelation.CONTRADICTS,
    "entailment": EvidenceRelation.SUPPORTS,
    "neutral": EvidenceRelation.NEUTRAL,
}
LABELS = ["contradiction", "entailment", "neutral"]


class NLIClassifier:
    _instance = None
    _model = None
    _is_fallback: bool = False

    @classmethod
    def get_instance(cls) -> "NLIClassifier":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        if NLIClassifier._model is None:
            logger.info(f"Attempting to load NLI model: {settings.NLI_MODEL}")
            try:
                from sentence_transformers import CrossEncoder
                try:
                    NLIClassifier._model = CrossEncoder(settings.NLI_MODEL, local_files_only=True)
                except Exception:
                    NLIClassifier._model = CrossEncoder(settings.NLI_MODEL)
                NLIClassifier._is_fallback = False
                logger.info("NLI CrossEncoder loaded successfully")
            except Exception as e:
                logger.warning(
                    f"NLI model unavailable due to environment policy/import ({e}). "
                    "Engaging semantic & lexical inference heuristic fallback."
                )
                NLIClassifier._model = None
                NLIClassifier._is_fallback = True

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x))
        return e / e.sum()

    def classify(
        self, premise: str, hypothesis: str
    ) -> Tuple[EvidenceRelation, float]:
        """Classify relationship between premise (evidence) and hypothesis (claim)."""
        if not self._is_fallback and self._model is not None:
            try:
                scores = self._model.predict([(premise, hypothesis)])
                score_array = scores[0] if len(scores.shape) > 1 else scores
                max_idx = int(score_array.argmax())
                softmax = self._softmax(score_array)
                confidence = float(softmax[max_idx])
                return LABEL_MAP[LABELS[max_idx]], confidence
            except Exception as e:
                logger.error(f"NLI inference error: {e}")

        # Lexical and negation heuristic fallback
        return self._heuristic_nli(premise, hypothesis)

    def classify_batch(
        self, pairs: List[Tuple[str, str]]
    ) -> List[Tuple[EvidenceRelation, float]]:
        """Classify multiple premise-hypothesis pairs."""
        if not pairs:
            return []

        if not self._is_fallback and self._model is not None:
            try:
                scores = self._model.predict(pairs)
                results = []
                for score_row in scores:
                    max_idx = int(score_row.argmax())
                    softmax = self._softmax(score_row)
                    confidence = float(softmax[max_idx])
                    results.append((LABEL_MAP[LABELS[max_idx]], confidence))
                return results
            except Exception as e:
                logger.error(f"Batch NLI error: {e}")

        return [self._heuristic_nli(p, h) for p, h in pairs]

    @staticmethod
    def _heuristic_nli(premise: str, hypothesis: str) -> Tuple[EvidenceRelation, float]:
        """Heuristic NLI determining contradiction vs entailment based on negation and overlap."""
        prem_words = set(premise.lower().split())
        hyp_words = set(hypothesis.lower().split())

        intersection = prem_words.intersection(hyp_words)
        overlap_ratio = len(intersection) / max(len(hyp_words), 1)

        contradiction_markers = [
            "false", "fake", "debunked", "hoax", "incorrect", "denied",
            "never", "no evidence", "untrue", "disproven", "not true"
        ]

        has_negation = any(m in premise.lower() for m in contradiction_markers)

        if has_negation and overlap_ratio > 0.25:
            return EvidenceRelation.CONTRADICTS, 0.82
        elif overlap_ratio > 0.45:
            return EvidenceRelation.SUPPORTS, min(0.60 + overlap_ratio * 0.35, 0.95)
        elif overlap_ratio > 0.20:
            return EvidenceRelation.NEUTRAL, 0.55
        else:
            return EvidenceRelation.NEUTRAL, 0.40
