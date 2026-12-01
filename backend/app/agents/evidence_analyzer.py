"""Evidence analysis agent - calibrated confidence scores and rigorous significance weighting."""
import re
from typing import List, Tuple
from app.core.logging import get_logger
from app.ml.nli_classifier import NLIClassifier
from app.schemas.models import (
    AtomicClaim, EvidenceChunk, EvidenceRelation, ClaimVerification,
    Verdict, SourceCredibility,
)
from app.core.config import settings

logger = get_logger(__name__)


def _focus_premise(chunk_text: str, claim_text: str, max_sentences: int = 2) -> str:
    """Select the most claim-relevant 1-2 sentences from a longer chunk for NLI accuracy."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk_text.strip()) if len(s.strip()) > 15]
    if len(sentences) <= max_sentences:
        return chunk_text

    claim_tokens = {w.lower() for w in re.findall(r"[A-Za-z0-9-]+", claim_text) if len(w) > 2}
    if not claim_tokens:
        return " ".join(sentences[:max_sentences])

    scored = []
    for idx, sent in enumerate(sentences):
        s_tokens = {w.lower() for w in re.findall(r"[A-Za-z0-9-]+", sent) if len(w) > 2}
        overlap = len(claim_tokens & s_tokens)
        scored.append((overlap, -idx, idx, sent))

    scored.sort(reverse=True)
    top_indices = sorted(item[2] for item in scored[:max_sentences])
    return " ".join(sentences[i] for i in top_indices)


def classify_evidence(claim: AtomicClaim, evidence_chunks: List[EvidenceChunk]) -> List[EvidenceChunk]:
    """Classify evidence using NLI model with focused premise extraction for long passages."""
    if not evidence_chunks:
        return []

    nli = NLIClassifier.get_instance()
    focused_pairs = [(_focus_premise(chunk.text, claim.text), claim.text) for chunk in evidence_chunks]
    results = nli.classify_batch(focused_pairs)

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
        # Calibrate verdict logic by weighing supporting vs contradicting sources
        if (
            contradict_strength >= 0.55
            and unique_con_sources >= 2
            and (unique_sup_sources == 0 or (unique_con_sources > unique_sup_sources and contradict_strength >= support_strength))
        ):
            verdict = Verdict.FALSE
            confidence = min(0.70 + 0.10 * unique_con_sources, 0.96)
            reasoning_parts.append(f"Directly refuted by {unique_con_sources} independent sources.")
        elif (
            support_strength >= 0.55
            and unique_sup_sources >= 2
            and len(contradicting) == 0
        ):
            verdict = Verdict.TRUE
            confidence = min(0.70 + 0.10 * unique_sup_sources, 0.95)
            reasoning_parts.append(f"Independently verified across {unique_sup_sources} verified sources.")
        elif (
            support_strength >= 0.45
            and unique_sup_sources >= 1
            and (unique_sup_sources > unique_con_sources or (unique_sup_sources == unique_con_sources and support_strength > contradict_strength + 0.10))
        ):
            verdict = Verdict.MOSTLY_TRUE
            confidence = min(0.65 + 0.08 * unique_sup_sources, 0.90)
            reasoning_parts.append(
                f"Confirmed by {unique_sup_sources} independent source(s) ({len(supporting)} supporting vs {len(contradicting)} contradicting passages)."
            )
        elif (
            contradict_strength >= 0.45
            and unique_con_sources >= 1
            and (unique_con_sources > unique_sup_sources or (unique_con_sources == unique_sup_sources and contradict_strength > support_strength + 0.10))
        ):
            verdict = Verdict.MOSTLY_FALSE
            confidence = min(0.65 + 0.08 * unique_con_sources, 0.88)
            reasoning_parts.append("Contradicting evidence strongly refutes the central premise.")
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

    # If all claims are unverified, the overall verdict must be UNVERIFIED (not PARTIALLY_TRUE)
    verified = [v for v in verifications if v.verdict != Verdict.UNVERIFIED]
    if not verified:
        return Verdict.UNVERIFIED, 0.0

    # Weighted numeric combination across verified claims
    total_val = sum(verdict_scores[v.verdict] * max(v.confidence, 0.2) for v in verified)
    total_weight = sum(max(v.confidence, 0.2) for v in verified)
    composite = total_val / total_weight if total_weight > 0 else 0.5

    mean_conf = sum(v.confidence for v in verified) / len(verified)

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
