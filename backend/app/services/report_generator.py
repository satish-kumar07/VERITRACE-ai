"""Investigation report generation."""
import json
from datetime import datetime
from app.core.logging import get_logger
from app.schemas.models import PipelineState

logger = get_logger(__name__)


async def generate_report(state: PipelineState) -> str:
    """Generate structured markdown investigation report instantly without Ollama blocking."""
    parts = []
    parts.append(f"# VERITRACE AI Investigation Report")
    parts.append(f"**Investigation ID:** {state.investigation_id}")
    parts.append(f"**Timestamp:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}")
    parts.append("")

    parts.append("## Executive Summary")
    verdict_str = state.overall_verdict.value if state.overall_verdict else "UNVERIFIED"
    parts.append(
        f"The investigation into the provided {state.input_type} evaluated {len(state.claims)} core factual assertions. "
        f"Based on multi-source evidence retrieval and Natural Language Inference (NLI) cross-examination, "
        f"the final synthesized assessment is **{verdict_str}** with a confidence score of **{state.overall_confidence*100:.1f}%**."
    )
    parts.append("")

    parts.append("## Claims & Evidence Analysis")
    for idx, v in enumerate(state.verifications, 1):
        parts.append(f"### Claim {idx}: {v.claim_text}")
        parts.append(f"- **Verdict:** `{v.verdict.value}` (Confidence: {v.confidence*100:.0f}%)")
        parts.append(f"- **Reasoning:** {v.reasoning}")

        if v.supporting_evidence:
            parts.append(f"- **Corroborating Evidence ({len(v.supporting_evidence)}):**")
            for ev in v.supporting_evidence[:3]:
                parts.append(f"  - [{ev.source_title}]({ev.source_url}): *\"{ev.text[:180]}...\"*")

        if v.contradicting_evidence:
            parts.append(f"- **Contradicting Evidence ({len(v.contradicting_evidence)}):**")
            for ev in v.contradicting_evidence[:3]:
                parts.append(f"  - [{ev.source_title}]({ev.source_url}): *\"{ev.text[:180]}...\"*")

        parts.append("")

    parts.append("## Primary & Secondary Citations")
    seen_urls = set()
    for u in state.source_urls:
        if u and u not in seen_urls and u != "user-input":
            seen_urls.add(u)
            parts.append(f"- {u}")

    return "\n".join(parts)


def generate_report_json(state: PipelineState) -> dict:
    """Generate a clean JSON-serializable report."""
    return {
        "investigation_id": state.investigation_id,
        "timestamp": datetime.utcnow().isoformat(),
        "input_type": state.input_type,
        "overall_verdict": state.overall_verdict.value if state.overall_verdict else None,
        "overall_confidence": state.overall_confidence,
        "claims_count": len(state.claims),
        "claims": [c.model_dump(mode="json") for c in state.claims],
        "verifications": [v.model_dump(mode="json") for v in state.verifications],
        "sources": state.source_urls,
    }
