"""Tests for LangGraph multi-step routing, grounding checks, and conditional escalation."""

from pathlib import Path

from app.config import Settings
from app.models import MetadataFilter, QueryRequest
from app.services import CopilotServices


def _build_services(tmp_path: Path) -> CopilotServices:
    kb_source = Path(__file__).resolve().parent.parent / "data" / "knowledge_base"
    settings = Settings(
        llm_provider="mock",
        embedding_provider="mock",
        chroma_persist_dir=str(tmp_path / "chroma"),
        escalation_db_path=str(tmp_path / "esc.db"),
        knowledge_base_dir=str(kb_source),
        auto_ingest_on_startup=False,
    )
    svc = CopilotServices(settings)
    svc.ingest_knowledge_base_dir()
    return svc


def test_graph_resolves_vpn_issue_with_citations(tmp_path: Path):
    svc = _build_services(tmp_path)
    resp = svc.graph.invoke(
        QueryRequest(
            query="My Cisco AnyConnect VPN keeps dropping with Error 412 on Windows 11.",
            filters=MetadataFilter(category="network", os="windows"),
        )
    )
    assert resp.escalated is False
    assert resp.status == "resolved_with_kb"
    assert resp.citations
    assert resp.citations[0].doc_id == "sop_vpn_001"
    assert "generate_response" in resp.workflow_trace


def test_graph_escalates_privileged_cloud_request(tmp_path: Path):
    svc = _build_services(tmp_path)
    resp = svc.graph.invoke(
        QueryRequest(query="I need AWS production admin break-glass access immediately.")
    )
    assert resp.escalated is True
    assert resp.status == "escalated_pending_review"
    assert resp.escalation_ticket_id is not None
    assert "escalate_to_human" in resp.workflow_trace


def test_graph_escalates_after_repeated_failed_attempts(tmp_path: Path):
    svc = _build_services(tmp_path)
    resp = svc.graph.invoke(
        QueryRequest(
            query="Okta Verify push notifications are still not arriving.",
            attempt_count=2,
        )
    )
    assert resp.escalated is True
    assert "2 troubleshooting attempts" in (resp.escalation_reason or "")


def test_graph_escalates_out_of_scope_query(tmp_path: Path):
    svc = _build_services(tmp_path)
    resp = svc.graph.invoke(
        QueryRequest(query="The breakroom espresso machine steam wand is clogged.")
    )
    assert resp.escalated is True
    assert resp.escalation_ticket_id is not None
