"""Tests for document preprocessing, frontmatter parsing, and chunking."""

from pathlib import Path

import pytest

from app.config import Settings
from app.ingestion import DocumentIngestionPipeline, extract_frontmatter, load_bytes_as_text, preprocess_text


def test_preprocess_text_normalizes_whitespace_and_quotes():
    raw = "Line 1\r\n\r\n\r\n\u201cSmart quotes\u201d\x07\nLine 2   "
    cleaned = preprocess_text(raw)
    assert "\r" not in cleaned
    assert "\x07" not in cleaned
    assert '"Smart quotes"' in cleaned
    assert "\n\n\n" not in cleaned


def test_extract_frontmatter_and_chunking(tmp_path: Path):
    settings = Settings(
        chroma_persist_dir=str(tmp_path / "chroma"),
        escalation_db_path=str(tmp_path / "esc.db"),
        knowledge_base_dir=str(tmp_path / "kb"),
        chunk_size=220,
        chunk_overlap=30,
    )
    pipeline = DocumentIngestionPipeline(settings)

    md_doc = """---
doc_id: sop_test_01
title: Test VPN Guide
category: network
os: windows
department: netops
severity: high
---

# VPN Guide

## Step 1: Flush DNS
Run `ipconfig /flushdns` in PowerShell.

## Step 2: Restart Service
Restart Cisco AnyConnect and reconnect via Okta SSO.
"""
    fm, body = extract_frontmatter(md_doc)
    assert fm["doc_id"] == "sop_test_01"
    assert body.startswith("# VPN Guide")

    meta, chunks = pipeline.build_chunks(md_doc)
    assert meta["category"] == "network"
    assert meta["os"] == "windows"
    assert len(chunks) >= 2
    assert any("Step 1: Flush DNS" in c.metadata["section"] for c in chunks)


def test_load_json_bytes():
    raw = b'{"doc_id": "json_sop", "title": "JSON SOP", "category": "software", "content": "# Fix\\nRestart app."}'
    meta, body = load_bytes_as_text("guide.json", raw)
    assert meta["doc_id"] == "json_sop"
    assert "Restart app." in body


def test_empty_document_raises(tmp_path: Path):
    settings = Settings(
        chroma_persist_dir=str(tmp_path / "chroma"),
        escalation_db_path=str(tmp_path / "esc.db"),
        knowledge_base_dir=str(tmp_path / "kb"),
    )
    pipeline = DocumentIngestionPipeline(settings)
    with pytest.raises(ValueError):
        pipeline.build_chunks("---\ntitle: Empty\n---\n   \n")
