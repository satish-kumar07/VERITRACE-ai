"""Pydantic models for the VERITRACE AI pipeline."""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any

from pydantic import BaseModel, Field, model_validator


# ── Enums ────────────────────────────────────────────────────────────────────
class ClaimType(str, Enum):
    FACTUAL = "FACTUAL"
    OPINION = "OPINION"
    PREDICTION = "PREDICTION"
    VAGUE = "VAGUE"


class Verdict(str, Enum):
    TRUE = "TRUE"
    MOSTLY_TRUE = "MOSTLY_TRUE"
    PARTIALLY_TRUE = "PARTIALLY_TRUE"
    MISLEADING = "MISLEADING"
    MOSTLY_FALSE = "MOSTLY_FALSE"
    FALSE = "FALSE"
    UNVERIFIED = "UNVERIFIED"


class EvidenceRelation(str, Enum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    NEUTRAL = "NEUTRAL"


class InvestigationStatus(str, Enum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    SCRAPING = "SCRAPING"
    EXTRACTING_CLAIMS = "EXTRACTING_CLAIMS"
    RESEARCHING = "RESEARCHING"
    ANALYZING = "ANALYZING"
    GENERATING_REPORT = "GENERATING_REPORT"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


# ── Data Models ──────────────────────────────────────────────────────────────
class AtomicClaim(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    text: str
    original_claim: str = ""
    claim_type: ClaimType = ClaimType.FACTUAL
    category: str = "general"
    entities: List[str] = Field(default_factory=list)
    dates: List[str] = Field(default_factory=list)
    locations: List[str] = Field(default_factory=list)
    organizations: List[str] = Field(default_factory=list)
    search_queries: List[str] = Field(default_factory=list)


class SearchQuery(BaseModel):
    claim_id: str
    query_text: str
    query_type: str = "general"  # supporting, contradicting, general


class SourceArticle(BaseModel):
    url: str
    title: str = ""
    publisher: str = ""
    author: str = ""
    publish_date: str = ""
    text: str = ""
    fetch_timestamp: datetime = Field(default_factory=datetime.utcnow)


class EvidenceChunk(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    claim_id: str = ""
    source_url: str = ""
    source_title: str = ""
    text: str = ""
    similarity_score: float = 0.0
    nli_label: EvidenceRelation = EvidenceRelation.NEUTRAL
    nli_confidence: float = 0.0
    retrieval_timestamp: datetime = Field(default_factory=datetime.utcnow)


class SourceCredibility(BaseModel):
    url: str = ""
    domain: str = ""
    source_type: str = "unknown"
    is_primary: bool = False
    recency_score: float = 0.0
    corroboration_count: int = 0
    credibility_score: float = 0.5
    explanation: str = ""


class ClaimVerification(BaseModel):
    claim_id: str = ""
    claim_text: str = ""
    verdict: Verdict = Verdict.UNVERIFIED
    confidence: float = 0.0
    supporting_evidence: List[EvidenceChunk] = Field(default_factory=list)
    contradicting_evidence: List[EvidenceChunk] = Field(default_factory=list)
    neutral_evidence: List[EvidenceChunk] = Field(default_factory=list)
    source_credibilities: List[SourceCredibility] = Field(default_factory=list)
    reasoning: str = ""
    limitations: str = ""


# ── API Models ───────────────────────────────────────────────────────────────
class ScrapeRequest(BaseModel):
    url: str


class ScrapeResponse(BaseModel):
    url: str
    title: str = ""
    publisher: str = ""
    author: str = ""
    publish_date: str = ""
    text_preview: str = ""
    character_count: int = 0
    success: bool = True
    error: Optional[str] = None


class VerifyUrlRequest(BaseModel):
    url: str


class VerifyTextRequest(BaseModel):
    text: str


class InvestigationRequest(BaseModel):
    url: Optional[str] = None
    text: Optional[str] = None
    claim: Optional[str] = None

    @model_validator(mode="after")
    def at_least_one_input(self):
        if not self.url and not self.text and not self.claim:
            raise ValueError("At least one of url, text, or claim must be provided")
        return self


class InvestigationResponse(BaseModel):
    investigation_id: str
    status: InvestigationStatus = InvestigationStatus.PENDING
    message: str = "Investigation started"


class InvestigationResult(BaseModel):
    investigation_id: str
    status: InvestigationStatus = InvestigationStatus.PENDING
    original_input: str = ""
    input_type: str = ""
    claims: List[AtomicClaim] = Field(default_factory=list)
    verifications: List[ClaimVerification] = Field(default_factory=list)
    overall_verdict: Optional[Verdict] = None
    overall_confidence: float = 0.0
    report_text: str = ""
    source_urls: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None
    progress: float = 0.0
    progress_message: str = ""


class HealthResponse(BaseModel):
    status: str = "ok"
    ollama_available: bool = False
    model_loaded: bool = False
    database_connected: bool = True
    version: str = "1.0.0"


# ── Pipeline State ───────────────────────────────────────────────────────────
class PipelineState(BaseModel):
    """State object passed through the investigation pipeline."""
    investigation_id: str = ""
    original_input: str = ""
    input_type: str = ""  # url, text, claim
    article_text: str = ""
    article_title: str = ""
    claims: List[AtomicClaim] = Field(default_factory=list)
    search_queries: List[SearchQuery] = Field(default_factory=list)
    source_articles: List[SourceArticle] = Field(default_factory=list)
    evidence_chunks: List[EvidenceChunk] = Field(default_factory=list)
    source_credibilities: List[SourceCredibility] = Field(default_factory=list)
    verifications: List[ClaimVerification] = Field(default_factory=list)
    overall_verdict: Optional[Verdict] = None
    overall_confidence: float = 0.0
    report_text: str = ""
    source_urls: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    status: InvestigationStatus = InvestigationStatus.PENDING
    progress: float = 0.0
    progress_message: str = ""
