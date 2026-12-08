"""End-to-end FastAPI integration tests covering ingestion, querying, and human review."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_client(tmp_path: Path) -> TestClient:
    kb_source = Path(__file__).resolve().parent.parent / "data" / "knowledge_base"
    settings = Settings(
        llm_provider="mock",
        embedding_provider="mock",
        chroma_persist_dir=str(tmp_path / "chroma"),
        escalation_db_path=str(tmp_path / "esc.db"),
        knowledge_base_dir=str(kb_source),
        auto_ingest_on_startup=True,
    )
    app = create_app(custom_settings=settings)
    return TestClient(app)


def test_end_to_end_rag_escalation_and_human_review_loop(tmp_path: Path):
    with _make_client(tmp_path) as client:
        # 1. Health check shows startup ingestion succeeded
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["indexed_chunks"] > 0

        # 2. Ingest a new custom SOP via JSON endpoint
        ingest = client.post(
            "/api/documents",
            json={
                "doc_id": "sop_zoom_099",
                "title": "Zoom Audio Echo Fix SOP",
                "category": "software",
                "os": "macos",
                "content": "# Zoom Audio\n## Fix Echo\nEnable Original Sound cancellation and select MacBook Pro Microphone.",
            },
        )
        assert ingest.status_code == 200
        assert ingest.json()["doc_id"] == "sop_zoom_099"

        # 3. Query resolved via KB
        q_ok = client.post(
            "/api/query",
            json={"query": "How do I retrieve a 48-digit BitLocker recovery key on Windows?"},
        )
        assert q_ok.status_code == 200
        body_ok = q_ok.json()
        assert body_ok["escalated"] is False
        assert any(c["doc_id"] == "sop_hw_003" for c in body_ok["citations"])

        # 4. Out-of-scope query triggers escalation
        q_esc = client.post(
            "/api/query",
            json={"query": "Badge printer Zebra ZC300 ribbon jam error 504"},
        )
        assert q_esc.status_code == 200
        esc_body = q_esc.json()
        assert esc_body["escalated"] is True
        ticket_id = esc_body["escalation_ticket_id"]
        assert ticket_id.startswith("INC-")

        # 5. Human engineer reviews ticket and indexes resolution back into ChromaDB
        review = client.post(
            f"/api/escalations/{ticket_id}/review",
            json={
                "reviewer_name": "Jordan Lee",
                "status": "resolved",
                "human_resolution": "Open Zebra ZC300 top cover, clear jammed ribbon cartridge, and press Calibrate for 3 seconds.",
                "add_resolution_to_kb": True,
            },
        )
        assert review.status_code == 200
        rev_data = review.json()
        assert rev_data["status"] == "resolved"
        assert rev_data["added_to_kb"] is True

        # 6. Follow-up query now resolves automatically from the newly indexed resolution!
        q_learned = client.post(
            "/api/query",
            json={"query": "Zebra ZC300 ribbon jam error 504"},
        )
        assert q_learned.status_code == 200
        learned_body = q_learned.json()
        assert learned_body["escalated"] is False
        assert "Zebra ZC300" in learned_body["answer"]
