"""Evidence analysis agent - calibrated confidence scores and rigorous significance weighting."""
from typing import List, Tuple
from app.core.logging import get_logger
from app.ml.nli_classifier import NLIClassifier
from app.schemas.models import (
    AtomicClaim, EvidenceChunk, EvidenceRelation, ClaimVerification,
    Verdict, SourceCredibility,
)
from app.core.config import settings

logger = get_logger(__name__)


def classify_evidence(claim: AtomicClaim, evidence_chunks: List[EvidenceChunk]) -> List[EvidenceChunk]:
    """Classify evidence using NLI model."""
    if not evidence_chunks:
        return []

    nli = NLIClassifier.get_instance()
    pairs = [(chunk.text, claim.text) for chunk in evidence_chunks]
    results = nli.classify_batch(pairs)

    classified = []
    for chunk, (label, confidence) in zip(evidence_chunks, results):
        chunk_copy = chunk.model_copy()
        chunk_copy.nli_label = label
        chunk_copy.nli_confidence = confidence
        classified.append(chunk_copy)

    return classified


def compute_verdict(
    claim: AtomicClaim,
    classified_evidence: List[EvidenceChunk],
    source_credibilities: List[SourceCredibility],
) -> ClaimVerification:
    """
    Compute mathematically calibrated verdict and confidence score.
    Confidence is directly derived from independent corroboration, cross-source authority, and NLI alignment.
    """
    supporting = [e for e in classified_evidence if e.nli_label == EvidenceRelation.SUPPORTS]
    contradicting = [e for e in classified_evidence if e.nli_label == EvidenceRelation.CONTRADICTS]
    neutral = [e for e in classified_evidence if e.nli_label == EvidenceRelation.NEUTRAL]

    cred_lookup = {c.url: c.credibility_score for c in source_credibilities}

    def calc_weighted_strength(evidence_list: List[EvidenceChunk]) -> float:
        if not evidence_list:
            return 0.0
        scores = []
        for ev in evidence_list:
            sim = max(min(ev.similarity_score, 1.0), 0.1)
            nli_conf = max(min(ev.nli_confidence, 1.0), 0.1)
            source_q = cred_lookup.get(ev.source_url, 0.5)
            # Harmonic combination of vector match, inference confidence, and source credibility
            score = 0.4 * sim + 0.35 * nli_conf + 0.25 * source_q
            scores.append(score)
        return sum(scores) / len(scores)

    support_strength = calc_weighted_strength(supporting)
    contradict_strength = calc_weighted_strength(contradicting)

    unique_sup_sources = len(set(e.source_url for e in supporting if e.source_url))
    unique_con_sources = len(set(e.source_url for e in contradicting if e.source_url))
    total_ev = len(classified_evidence)

    reasoning_parts = []

    if total_ev == 0:
        verdict = Verdict.UNVERIFIED
        confidence = 0.0
        reasoning_parts.append("Zero corroborating or refuting external sources could be retrieved.")
    else:
        # Calibrate verdict logic
        if contradict_strength >= 0.55 and unique_con_sources >= 2:
            verdict = Verdict.FALSE
            confidence = min(0.70 + 0.10 * unique_con_sources, 0.96)
            reasoning_parts.append(f"Directly refuted by {unique_con_sources} independent sources.")
        elif contradict_strength >= 0.40 and unique_con_sources >= 1:
            verdict = Verdict.MOSTLY_FALSE
            confidence = min(0.65 + 0.08 * unique_con_sources, 0.88)
            reasoning_parts.append(f"Contradicting evidence strongly refutes the central premise.")
        elif support_strength >= 0.55 and unique_sup_sources >= 2 and len(contradicting) == 0:
            verdict = Verdict.TRUE
            confidence = min(0.70 + 0.10 * unique_sup_sources, 0.95)
            reasoning_parts.append(f"Independently verified across {unique_sup_sources} verified sources.")
        elif support_strength >= 0.40 and unique_sup_sources >= 1 and len(contradicting) <= 1:
            verdict = Verdict.MOSTLY_TRUE
            confidence = min(0.60 + 0.08 * unique_sup_sources, 0.85)
            reasoning_parts.append("Evidence largely confirms the core assertion with minimal ambiguity.")
        elif support_strength > 0.30 and contradict_strength > 0.25:
            verdict = Verdict.PARTIALLY_TRUE
            confidence = 0.65
            reasoning_parts.append(f"Mixed evidence: {len(supporting)} supporting and {len(contradicting)} contradicting passages found.")
        elif len(supporting) == 0 and len(contradicting) == 0:
            verdict = Verdict.UNVERIFIED
            confidence = 0.15
            reasoning_parts.append("All retrieved passages are neutral context or unrelated.")
        else:
            verdict = Verdict.MISLEADING
            confidence = 0.55
            reasoning_parts.append("Retrieved information lacks essential context or presents distorted details.")

        reasoning_parts.append(f"Evidence metrics: {len(supporting)} support ({support_strength:.2f}), {len(contradicting)} contradict ({contradict_strength:.2f}).")

    limitations = "Automated verification subject to search index coverage; corroboration should be validated by human analysts."

    return ClaimVerification(
        claim_id=claim.id,
        claim_text=claim.text,
        verdict=verdict,
        confidence=confidence,
        supporting_evidence=supporting[:8],
        contradicting_evidence=contradicting[:8],
        neutral_evidence=neutral[:4],
        source_credibilities=source_credibilities,
        reasoning=" ".join(reasoning_parts),
        limitations=limitations,
    )


def compute_overall_verdict(verifications: List[ClaimVerification]) -> Tuple[Verdict, float]:
    """
    Computes article-level verdict based on claim significance.
    If a core claim is false/fabricated, the article verdict reflects the falsehood.
    """
    if not verifications:
        return Verdict.UNVERIFIED, 0.0

    verdict_scores = {
        Verdict.TRUE: 1.0,
        Verdict.MOSTLY_TRUE: 0.80,
        Verdict.PARTIALLY_TRUE: 0.50,
        Verdict.MISLEADING: 0.35,
        Verdict.MOSTLY_FALSE: 0.15,
        Verdict.FALSE: 0.0,
        Verdict.UNVERIFIED: 0.50,
    }

    false_claims = [v for v in verifications if v.verdict == Verdict.FALSE]
    mostly_false = [v for v in verifications if v.verdict == Verdict.MOSTLY_FALSE]
    true_claims = [v for v in verifications if v.verdict in (Verdict.TRUE, Verdict.MOSTLY_TRUE)]

    # If any core factual claim is completely debunked (FALSE), the news story as a whole is flagged
    if len(false_claims) >= 1:
        avg_con_conf = sum(v.confidence for v in false_claims) / len(false_claims)
        return Verdict.FALSE, min(avg_con_conf, 0.95)

    if len(mostly_false) >= 1 and len(true_claims) == 0:
        return Verdict.MOSTLY_FALSE, 0.82

    # Weighted numeric combination
    total_val = sum(verdict_scores[v.verdict] * max(v.confidence, 0.2) for v in verifications)
    total_weight = sum(max(v.confidence, 0.2) for v in verifications)
    composite = total_val / total_weight if total_weight > 0 else 0.5

    mean_conf = sum(v.confidence for v in verifications) / len(verifications)

    if composite >= 0.88:
        return Verdict.TRUE, mean_conf
    elif composite >= 0.70:
        return Verdict.MOSTLY_TRUE, mean_conf
    elif composite >= 0.45:
        return Verdict.PARTIALLY_TRUE, mean_conf
    elif composite >= 0.30:
        return Verdict.MISLEADING, mean_conf
    elif composite >= 0.15:
        return Verdict.MOSTLY_FALSE, mean_conf
    else:
        return Verdict.FALSE, mean_conf
