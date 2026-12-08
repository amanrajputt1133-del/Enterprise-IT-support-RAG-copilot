"""Pydantic data models for ingestion, RAG queries, citations, and human escalation."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class EscalationStatus(str, Enum):
    PENDING_REVIEW = "pending_review"
    IN_REVIEW = "in_review"
    RESOLVED = "resolved"
    CLOSED_NO_ACTION = "closed_no_action"


class MetadataFilter(BaseModel):
    """Optional metadata filters applied during semantic retrieval."""

    category: Optional[str] = Field(
        default=None,
        description="Issue category such as network, identity, hardware, software, security, cloud_access",
    )
    os: Optional[str] = Field(
        default=None,
        description="Target operating system such as windows, macos, linux, all",
    )
    department: Optional[str] = Field(
        default=None,
        description="Owning IT team or department (e.g., network_ops, iam, secops, endpoint)",
    )
    severity: Optional[str] = Field(
        default=None,
        description="Severity level (low, medium, high, critical)",
    )


class DocumentIngestRequest(BaseModel):
    """JSON payload for ingesting an SOP or troubleshooting guide directly."""

    doc_id: Optional[str] = Field(default=None, description="Unique document identifier")
    title: str = Field(..., min_length=2, description="Document title")
    content: str = Field(..., min_length=10, description="Markdown or plain-text document body")
    category: str = Field(default="general", description="Support category")
    os: str = Field(default="all", description="Applicable operating system")
    department: str = Field(default="it_support", description="Owning department")
    severity: str = Field(default="medium", description="Default issue severity")
    source_path: Optional[str] = Field(default=None, description="Original filename or URI")


class DocumentIngestResponse(BaseModel):
    """Result returned after preprocessing, chunking, and indexing documents."""

    doc_id: str
    title: str
    chunks_indexed: int
    metadata: Dict[str, Any]


class DirectoryIngestResponse(BaseModel):
    """Summary of batch directory ingestion."""

    documents_processed: int
    total_chunks_indexed: int
    documents: List[DocumentIngestResponse]


class StoredDocumentSummary(BaseModel):
    """Metadata summary for an indexed knowledge base document."""

    doc_id: str
    title: str
    category: str
    os: str
    department: str
    severity: str
    chunk_count: int
    source_path: str


class Citation(BaseModel):
    """Source reference backing a troubleshooting step or escalation."""

    doc_id: str
    title: str
    section: str = "General"
    category: str = "general"
    os: str = "all"
    source_path: str = ""
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    excerpt: str


class QueryRequest(BaseModel):
    """User IT support request submitted to the LangGraph RAG workflow."""

    query: str = Field(..., min_length=3, description="User issue description or question")
    session_id: Optional[str] = Field(default=None, description="Conversation or ticket session ID")
    user_email: str = Field(default="employee@enterprise.local", description="Requester email")
    filters: Optional[MetadataFilter] = Field(
        default=None,
        description="Explicit metadata filters; omitted fields may be inferred automatically",
    )
    attempt_count: int = Field(
        default=1,
        ge=1,
        description="Number of troubleshooting attempts already tried in this session",
    )
    force_escalate: bool = Field(
        default=False,
        description="Set true when user explicitly requests escalation to a human engineer",
    )


class QueryAnalysis(BaseModel):
    """Structured triage metadata extracted by the LangGraph analysis node."""

    category: str = "general"
    os: str = "all"
    urgency: str = "medium"
    requires_immediate_escalation: bool = False
    escalation_hint: Optional[str] = None
    inferred_filters: Dict[str, str] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    """Final response returned by the LangGraph IT Support Copilot."""

    session_id: str
    status: str = Field(
        ...,
        description="resolved_with_kb | escalated_pending_review",
    )
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    analysis: QueryAnalysis
    applied_filters: Dict[str, str] = Field(default_factory=dict)
    fallback_to_unfiltered: bool = False
    retrieval_mode: str = "hybrid_rrf"
    escalated: bool = False
    escalation_ticket_id: Optional[str] = None
    escalation_reason: Optional[str] = None
    redactions_applied: List[str] = Field(default_factory=list)
    turn_number: int = 1
    latency_ms: float = 0.0
    workflow_trace: List[str] = Field(default_factory=list)


class SessionHistoryResponse(BaseModel):
    """Multi-turn conversation history for an IT support session."""

    session_id: str
    messages: List[Dict[str, str]]


class MetricsSummaryResponse(BaseModel):
    """Operational RAG & escalation telemetry KPIs."""

    total_queries: int
    resolved_queries: int
    escalated_queries: int
    deflection_rate_pct: float
    avg_latency_ms: float
    avg_top_relevance: float
    fallback_count: int
    indexed_chunks: int
    pending_escalations: int
    by_category: Dict[str, int] = Field(default_factory=dict)


class ManualEscalateRequest(BaseModel):
    """Escalate an unresolved support conversation to human review."""

    session_id: str
    query: str
    user_email: str = "employee@enterprise.local"
    reason: str = Field(
        default="Troubleshooting steps did not resolve the issue.",
        description="Why the user or frontline agent is escalating",
    )
    attempted_steps: Optional[str] = None


class EscalationTicket(BaseModel):
    """Persisted escalation record awaiting or completed by Tier-2/Tier-3 human review."""

    ticket_id: str
    session_id: str
    user_email: str
    query: str
    category: str
    urgency: str
    escalation_reason: str
    ai_draft_summary: str
    citations: List[Citation] = Field(default_factory=list)
    status: EscalationStatus = EscalationStatus.PENDING_REVIEW
    reviewer_name: Optional[str] = None
    human_resolution: Optional[str] = None
    added_to_kb: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class HumanReviewRequest(BaseModel):
    """Payload submitted by a human IT engineer reviewing an escalated ticket."""

    reviewer_name: str = Field(..., min_length=2)
    status: EscalationStatus = Field(
        default=EscalationStatus.RESOLVED,
        description="New ticket status after human review",
    )
    human_resolution: str = Field(..., min_length=5, description="Verified resolution notes for the user")
    add_resolution_to_kb: bool = Field(
        default=False,
        description="If true, ingest the verified human resolution into ChromaDB as a new KB entry",
    )


class HealthResponse(BaseModel):
    """Service readiness and configuration overview."""

    status: str
    app_name: str
    version: str
    llm_provider: str
    embedding_provider: str
    indexed_chunks: int
    pending_escalations: int
