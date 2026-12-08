"""Tests for ChromaDB indexing, metadata filtering, and idempotent upserts."""

from pathlib import Path

from app.config import Settings
from app.ingestion import DocumentIngestionPipeline
from app.providers import MockHashEmbeddings
from app.vectorstore import ChromaKnowledgeBase


def _make_kb(tmp_path: Path) -> tuple[DocumentIngestionPipeline, ChromaKnowledgeBase]:
    settings = Settings(
        chroma_persist_dir=str(tmp_path / "chroma"),
        escalation_db_path=str(tmp_path / "esc.db"),
        knowledge_base_dir=str(tmp_path / "kb"),
    )
    pipeline = DocumentIngestionPipeline(settings)
    kb = ChromaKnowledgeBase(settings, MockHashEmbeddings())
    return pipeline, kb


def test_upsert_idempotency_and_metadata_filtering(tmp_path: Path):
    pipeline, kb = _make_kb(tmp_path)

    vpn_doc = """---
doc_id: sop_vpn
title: VPN SOP
category: network
os: all
---
# VPN
## Error 412
Flush DNS and restart Cisco AnyConnect VPN client.
"""
    bitlocker_doc = """---
doc_id: sop_bitlocker
title: BitLocker SOP
category: hardware
os: windows
---
# BitLocker
## Recovery Key
Retrieve 48-digit BitLocker recovery key from Intune.
"""

    for raw in (vpn_doc, bitlocker_doc):
        meta, chunks = pipeline.build_chunks(raw)
        kb.upsert_document(meta["doc_id"], chunks)

    # Re-upserting should not duplicate chunks
    meta, chunks = pipeline.build_chunks(vpn_doc)
    kb.upsert_document(meta["doc_id"], chunks)
    docs = kb.list_documents()
    assert len(docs) == 2

    # Filter os=windows should include both windows and os=all docs, while category=network narrows to VPN
    net_results = kb.search("VPN error 412", top_k=3, filters={"category": "network", "os": "windows"})
    assert len(net_results) == 1
    assert net_results[0][0].metadata["doc_id"] == "sop_vpn"

    # Delete document
    removed = kb.delete_document("sop_vpn")
    assert removed >= 1
    assert len(kb.list_documents()) == 1
