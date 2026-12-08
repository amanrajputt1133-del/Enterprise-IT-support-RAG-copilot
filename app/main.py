"""FastAPI application exposing document ingestion, RAG query, and human escalation APIs."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.ingestion import load_bytes_as_text, slugify_doc_id
from app.models import (
    DirectoryIngestResponse,
    DocumentIngestRequest,
    DocumentIngestResponse,
    EscalationStatus,
    EscalationTicket,
    HealthResponse,
    HumanReviewRequest,
    ManualEscalateRequest,
    MetricsSummaryResponse,
    QueryRequest,
    QueryResponse,
    SessionHistoryResponse,
    StoredDocumentSummary,
)
from app.services import CopilotServices

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = custom_settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        services = CopilotServices(settings)
        if settings.auto_ingest_on_startup and services.kb.count_chunks() == 0:
            services.ingest_knowledge_base_dir()
        app_instance.state.services = services
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Knowledge-grounded Enterprise IT Support Copilot powered by "
            "LangChain, LangGraph, ChromaDB, and FastAPI."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _get_services(request: Request) -> CopilotServices:
        return request.app.state.services

    def _require_admin(
        request: Request,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> None:
        svc = _get_services(request)
        configured_key = svc.settings.admin_api_key.strip()
        if configured_key and x_api_key != configured_key:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing X-API-Key header for admin/reviewer operation.",
            )

    @app.get("/", include_in_schema=False)
    def serve_ui():
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            return {"message": "IT Support RAG Copilot API is running. Visit /docs for Swagger UI."}
        return FileResponse(index_path)

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health(request: Request) -> HealthResponse:
        svc = _get_services(request)
        return HealthResponse(
            status="ok",
            app_name=svc.settings.app_name,
            version=svc.settings.app_version,
            llm_provider=svc.settings.llm_provider,
            embedding_provider=svc.settings.embedding_provider,
            indexed_chunks=svc.kb.count_chunks(),
            pending_escalations=svc.escalation_store.count_pending(),
        )

    @app.post("/api/documents", response_model=DocumentIngestResponse, tags=["Knowledge Base"])
    def ingest_document(payload: DocumentIngestRequest, request: Request) -> DocumentIngestResponse:
        svc = _get_services(request)
        overrides = {
            "doc_id": payload.doc_id or slugify_doc_id(payload.title),
            "title": payload.title,
            "category": payload.category,
            "os": payload.os,
            "department": payload.department,
            "severity": payload.severity,
            "source_path": payload.source_path or "api_json_ingest",
        }
        try:
            meta, chunks = svc.ingestion.build_chunks(
                raw_content=payload.content,
                metadata_overrides=overrides,
                fallback_title=payload.title,
                source_path=overrides["source_path"],
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        count = svc.kb.upsert_document(meta["doc_id"], chunks)
        return DocumentIngestResponse(
            doc_id=meta["doc_id"],
            title=meta["title"],
            chunks_indexed=count,
            metadata=meta,
        )

    @app.post("/api/documents/upload", response_model=DocumentIngestResponse, tags=["Knowledge Base"])
    async def upload_document(
        request: Request,
        file: UploadFile = File(...),
        title: Optional[str] = Form(default=None),
        category: Optional[str] = Form(default=None),
        os: Optional[str] = Form(default=None),
        department: Optional[str] = Form(default=None),
        severity: Optional[str] = Form(default=None),
    ) -> DocumentIngestResponse:
        svc = _get_services(request)
        filename = file.filename or "uploaded_sop.md"
        raw_bytes = await file.read()

        try:
            parsed_meta, raw_body = load_bytes_as_text(filename, raw_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        overrides = dict(parsed_meta)
        if title:
            overrides["title"] = title
        if category:
            overrides["category"] = category
        if os:
            overrides["os"] = os
        if department:
            overrides["department"] = department
        if severity:
            overrides["severity"] = severity
        overrides.setdefault("source_path", filename)

        try:
            meta, chunks = svc.ingestion.build_chunks(
                raw_content=raw_body,
                metadata_overrides=overrides,
                fallback_title=Path(filename).stem.replace("_", " ").title(),
                source_path=filename,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        count = svc.kb.upsert_document(meta["doc_id"], chunks)
        return DocumentIngestResponse(
            doc_id=meta["doc_id"],
            title=meta["title"],
            chunks_indexed=count,
            metadata=meta,
        )

    @app.post(
        "/api/documents/ingest-directory",
        response_model=DirectoryIngestResponse,
        tags=["Knowledge Base"],
    )
    def ingest_directory(request: Request) -> DirectoryIngestResponse:
        svc = _get_services(request)
        return svc.ingest_knowledge_base_dir()

    @app.get("/api/documents", response_model=List[StoredDocumentSummary], tags=["Knowledge Base"])
    def list_documents(request: Request) -> List[StoredDocumentSummary]:
        svc = _get_services(request)
        return svc.kb.list_documents()

    @app.delete("/api/documents/{doc_id}", tags=["Knowledge Base"], dependencies=[Depends(_require_admin)])
    def delete_document(doc_id: str, request: Request) -> dict:
        svc = _get_services(request)
        removed = svc.kb.delete_document(doc_id)
        if removed == 0:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return {"deleted_doc_id": doc_id, "chunks_removed": removed}

    @app.post("/api/query", response_model=QueryResponse, tags=["Copilot"])
    def query_copilot(payload: QueryRequest, request: Request) -> QueryResponse:
        svc = _get_services(request)
        return svc.graph.invoke(payload)

    @app.post("/api/escalations", response_model=EscalationTicket, tags=["Escalations & Human Review"])
    def manual_escalate(payload: ManualEscalateRequest, request: Request) -> EscalationTicket:
        svc = _get_services(request)
        results = svc.kb.search(query=payload.query, top_k=svc.settings.retrieval_top_k)
        citations = svc.kb.to_citations(results)
        summary = (
            f"User-initiated escalation for session '{payload.session_id}'. "
            f"Reason: {payload.reason}"
        )
        if payload.attempted_steps:
            summary += f" Attempted steps: {payload.attempted_steps[:300]}"

        return svc.escalation_store.create_ticket(
            session_id=payload.session_id,
            user_email=payload.user_email,
            query=payload.query,
            category="general",
            urgency="high",
            escalation_reason=payload.reason,
            ai_draft_summary=summary,
            citations=citations,
        )

    @app.get(
        "/api/escalations",
        response_model=List[EscalationTicket],
        tags=["Escalations & Human Review"],
    )
    def list_escalations(
        request: Request,
        status: Optional[EscalationStatus] = Query(default=None),
    ) -> List[EscalationTicket]:
        svc = _get_services(request)
        return svc.escalation_store.list_tickets(status=status)

    @app.get(
        "/api/escalations/{ticket_id}",
        response_model=EscalationTicket,
        tags=["Escalations & Human Review"],
    )
    def get_escalation(ticket_id: str, request: Request) -> EscalationTicket:
        svc = _get_services(request)
        ticket = svc.escalation_store.get_ticket(ticket_id)
        if not ticket:
            raise HTTPException(status_code=404, detail=f"Escalation ticket '{ticket_id}' not found.")
        return ticket

    @app.post(
        "/api/escalations/{ticket_id}/review",
        response_model=EscalationTicket,
        tags=["Escalations & Human Review"],
        dependencies=[Depends(_require_admin)],
    )
    def review_escalation(
        ticket_id: str,
        payload: HumanReviewRequest,
        request: Request,
    ) -> EscalationTicket:
        svc = _get_services(request)
        existing = svc.escalation_store.get_ticket(ticket_id)
        if not existing:
            raise HTTPException(status_code=404, detail=f"Escalation ticket '{ticket_id}' not found.")

        added_to_kb = False
        if payload.add_resolution_to_kb:
            kb_content = (
                f"# Verified Resolution: {existing.query}\n\n"
                f"## Issue Summary\n{existing.query}\n\n"
                f"## Engineer-Verified Resolution ({payload.reviewer_name})\n"
                f"{payload.human_resolution}\n"
            )
            doc_id = f"kb_ticket_{existing.ticket_id.lower().replace('-', '_')}"
            meta, chunks = svc.ingestion.build_chunks(
                raw_content=kb_content,
                metadata_overrides={
                    "doc_id": doc_id,
                    "title": f"Resolved Ticket {existing.ticket_id}: {existing.query[:60]}",
                    "category": existing.category,
                    "os": "all",
                    "department": "tier2_escalation",
                    "severity": existing.urgency,
                    "source_path": f"escalation://{existing.ticket_id}",
                },
            )
            svc.kb.upsert_document(meta["doc_id"], chunks)
            added_to_kb = True

        updated = svc.escalation_store.review_ticket(
            ticket_id=ticket_id,
            review=payload,
            added_to_kb=added_to_kb,
        )
        assert updated is not None
        return updated

    @app.get(
        "/api/sessions/{session_id}",
        response_model=SessionHistoryResponse,
        tags=["Copilot"],
    )
    def get_session_history(session_id: str, request: Request) -> SessionHistoryResponse:
        svc = _get_services(request)
        return SessionHistoryResponse(
            session_id=session_id,
            messages=svc.session_store.get_history(session_id, limit=30),
        )

    @app.get(
        "/api/metrics",
        response_model=MetricsSummaryResponse,
        tags=["Observability"],
    )
    def get_metrics(request: Request) -> MetricsSummaryResponse:
        svc = _get_services(request)
        summary = svc.session_store.get_metrics_summary()
        return MetricsSummaryResponse(
            **summary,
            indexed_chunks=svc.kb.count_chunks(),
            pending_escalations=svc.escalation_store.count_pending(),
        )

    return app


app = create_app()
