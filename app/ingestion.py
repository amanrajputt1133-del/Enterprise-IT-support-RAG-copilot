"""Document preprocessing, metadata extraction, and hierarchical chunking pipeline."""

from __future__ import annotations

import json
import re
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.config import Settings
from app.guardrails import sanitize_text

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".json", ".pdf"}

_HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]


def preprocess_text(raw_text: str) -> str:
    """Normalize line endings, remove control artifacts, and collapse excessive whitespace."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    # Collapse 3+ consecutive newlines to 2 while keeping paragraph breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.rstrip() for line in text.split("\n")]
    normalized = "\n".join(lines).strip()
    return sanitize_text(normalized).text


def extract_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    """Parse optional YAML frontmatter block and return (metadata, body)."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.DOTALL)
    if not match:
        return {}, text

    frontmatter_raw, body = match.group(1), match.group(2)
    try:
        parsed = yaml.safe_load(frontmatter_raw) or {}
        if not isinstance(parsed, dict):
            return {}, text
        return parsed, body.strip()
    except yaml.YAMLError:
        return {}, text


def slugify_doc_id(name: str) -> str:
    """Create a deterministic, URL-safe document identifier."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return slug or f"doc_{uuid.uuid4().hex[:8]}"


def _normalize_metadata(raw: Dict[str, Any], fallback_title: str, source_path: str) -> Dict[str, str]:
    doc_id = str(raw.get("doc_id") or slugify_doc_id(Path(source_path).stem or fallback_title))
    title = str(raw.get("title") or fallback_title)
    return {
        "doc_id": doc_id,
        "title": title,
        "category": str(raw.get("category") or "general").strip().lower(),
        "os": str(raw.get("os") or "all").strip().lower(),
        "department": str(raw.get("department") or "it_support").strip().lower(),
        "severity": str(raw.get("severity") or "medium").strip().lower(),
        "source_path": str(raw.get("source_path") or source_path),
    }


def load_bytes_as_text(filename: str, content_bytes: bytes) -> Tuple[Dict[str, Any], str]:
    """Extract raw metadata and text from uploaded bytes (.md, .txt, .json, .pdf)."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(content_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return {}, "\n\n".join(pages)

    decoded = content_bytes.decode("utf-8", errors="replace")
    if ext == ".json":
        payload = json.loads(decoded)
        if isinstance(payload, dict):
            meta = {k: v for k, v in payload.items() if k != "content"}
            body = str(payload.get("content") or json.dumps(payload, indent=2))
            return meta, body
        return {}, json.dumps(payload, indent=2)

    return extract_frontmatter(decoded)


class DocumentIngestionPipeline:
    """Preprocesses, chunks, and prepares LangChain Documents for ChromaDB indexing."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=_HEADERS_TO_SPLIT_ON,
            strip_headers=False,
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def build_chunks(
        self,
        raw_content: str,
        metadata_overrides: Dict[str, Any] | None = None,
        fallback_title: str = "Untitled SOP",
        source_path: str = "manual_upload",
    ) -> Tuple[Dict[str, str], List[Document]]:
        """Preprocess content, merge metadata, and produce chunked LangChain Documents."""
        frontmatter, body = extract_frontmatter(raw_content)
        merged = {**frontmatter, **(metadata_overrides or {})}
        base_meta = _normalize_metadata(merged, fallback_title=fallback_title, source_path=source_path)

        cleaned_body = preprocess_text(body)
        if not cleaned_body:
            raise ValueError(f"Document '{base_meta['title']}' has no indexable text after preprocessing.")

        header_docs = self.markdown_splitter.split_text(cleaned_body)
        if not header_docs:
            header_docs = [Document(page_content=cleaned_body, metadata={})]

        final_chunks: List[Document] = []
        chunk_idx = 0
        for h_doc in header_docs:
            section_parts = [
                h_doc.metadata[k]
                for k in ("h1", "h2", "h3")
                if k in h_doc.metadata and h_doc.metadata[k]
            ]
            section_label = " > ".join(section_parts) if section_parts else "Overview"

            sub_docs = self.text_splitter.split_documents([h_doc])
            for sub in sub_docs:
                text = sub.page_content.strip()
                if not text:
                    continue
                chunk_meta = {
                    **base_meta,
                    "section": section_label,
                    "chunk_index": chunk_idx,
                }
                final_chunks.append(Document(page_content=text, metadata=chunk_meta))
                chunk_idx += 1

        return base_meta, final_chunks

    def load_file(self, file_path: Path) -> Tuple[Dict[str, str], List[Document]]:
        """Read a local file from disk and convert it into chunked Documents."""
        raw_bytes = file_path.read_bytes()
        parsed_meta, raw_body = load_bytes_as_text(file_path.name, raw_bytes)
        return self.build_chunks(
            raw_content=raw_body,
            metadata_overrides=parsed_meta,
            fallback_title=file_path.stem.replace("_", " ").title(),
            source_path=str(file_path),
        )
