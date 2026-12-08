"""Service container wiring settings, ingestion, ChromaDB, LangGraph, and persistence stores."""

from __future__ import annotations

from pathlib import Path
from typing import List

from app.config import Settings
from app.escalation_store import EscalationStore
from app.graph import SupportCopilotGraph
from app.ingestion import SUPPORTED_EXTENSIONS, DocumentIngestionPipeline
from app.models import DirectoryIngestResponse, DocumentIngestResponse
from app.providers import get_chat_model, get_embeddings
from app.session_store import SessionAndMetricsStore
from app.vectorstore import ChromaKnowledgeBase


class CopilotServices:
    """Holds initialized singletons for the FastAPI app and test suites."""

    def __init__(self, settings: Settings) -> None:
        settings.ensure_storage_dirs()
        self.settings = settings
        self.embeddings = get_embeddings(settings)
        self.llm = get_chat_model(settings)
        self.ingestion = DocumentIngestionPipeline(settings)
        self.kb = ChromaKnowledgeBase(settings, self.embeddings)
        self.escalation_store = EscalationStore(settings.escalation_db_path)
        self.session_store = SessionAndMetricsStore(settings.escalation_db_path)
        self.graph = SupportCopilotGraph(
            settings=settings,
            llm=self.llm,
            knowledge_base=self.kb,
            escalation_store=self.escalation_store,
            session_store=self.session_store,
        )

    def ingest_knowledge_base_dir(self, directory: Path | None = None) -> DirectoryIngestResponse:
        """Ingest all supported SOP/guide files from the configured knowledge base folder."""
        target_dir = directory or Path(self.settings.knowledge_base_dir)
        if not target_dir.exists():
            return DirectoryIngestResponse(
                documents_processed=0,
                total_chunks_indexed=0,
                documents=[],
            )

        results: List[DocumentIngestResponse] = []
        total_chunks = 0
        for file_path in sorted(target_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            meta, chunks = self.ingestion.load_file(file_path)
            count = self.kb.upsert_document(meta["doc_id"], chunks)
            total_chunks += count
            results.append(
                DocumentIngestResponse(
                    doc_id=meta["doc_id"],
                    title=meta["title"],
                    chunks_indexed=count,
                    metadata=meta,
                )
            )

        return DirectoryIngestResponse(
            documents_processed=len(results),
            total_chunks_indexed=total_chunks,
            documents=results,
        )
