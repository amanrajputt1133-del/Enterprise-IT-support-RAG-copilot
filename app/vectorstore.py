"""ChromaDB vector store with hybrid dense + BM25 RRF retrieval and metadata filtering."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.models import Citation, StoredDocumentSummary


_STOPWORDS = {
    "the", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "can", "may", "might",
    "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "as", "into", "about", "after", "before", "this", "that", "these",
    "those", "my", "our", "your", "his", "her", "their", "it", "its", "not", "no",
    "a", "an", "how", "what", "why", "when", "where", "who", "which", "need", "help",
}


def _tokenize_keywords(text: str) -> List[str]:
    return [
        tok
        for tok in re.findall(r"[a-z0-9][a-z0-9._-]{1,}", text.lower())
        if tok not in _STOPWORDS
    ]


def build_chroma_where_clause(filters: Optional[Dict[str, str]]) -> Optional[Dict[str, Any]]:
    """Convert flat filter dictionary into a ChromaDB `where` expression.

    When filtering by `os` (e.g. 'windows'), documents marked `os='all'` are also included.
    """
    if not filters:
        return None

    clauses: List[Dict[str, Any]] = []
    for key, value in filters.items():
        if not value:
            continue
        val = value.strip().lower()
        if not val:
            continue
        if key == "os" and val != "all":
            clauses.append({"os": {"$in": [val, "all"]}})
        else:
            clauses.append({key: val})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _bm25_scores(
    query: str,
    docs: List[Tuple[str, Document]],
    k1: float = 1.5,
    b: float = 0.75,
) -> Dict[str, Tuple[float, float]]:
    """Compute BM25 Okapi score and query-term coverage ratio for each filtered chunk."""
    query_tokens = list(dict.fromkeys(_tokenize_keywords(query)))
    if not query_tokens or not docs:
        return {}

    tokenized_docs: List[Tuple[str, Counter[str], int]] = []
    df: Counter[str] = Counter()
    total_len = 0

    for chunk_id, doc in docs:
        tokens = _tokenize_keywords(doc.page_content)
        tf = Counter(tokens)
        doc_len = len(tokens)
        total_len += doc_len
        tokenized_docs.append((chunk_id, tf, doc_len))
        for term in set(tokens):
            df[term] += 1

    n_docs = len(docs)
    avgdl = (total_len / n_docs) if n_docs > 0 else 1.0
    scores: Dict[str, Tuple[float, float]] = {}

    for chunk_id, tf, doc_len in tokenized_docs:
        score = 0.0
        matched_terms = 0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            matched_terms += 1
            doc_freq = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1.0 - b + b * (doc_len / max(avgdl, 1.0)))
            score += idf * (freq * (k1 + 1.0) / denom)
        if score > 0.0:
            coverage = matched_terms / len(query_tokens)
            scores[chunk_id] = (score, coverage)

    return scores


class ChromaKnowledgeBase:
    """Manages embeddings indexing, hybrid RRF retrieval, and KB inventory in ChromaDB."""

    def __init__(self, settings: Settings, embeddings: Embeddings) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self.vectorstore = Chroma(
            client=self.client,
            collection_name=settings.chroma_collection_name,
            embedding_function=embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )

    @property
    def collection(self):
        return self.client.get_or_create_collection(
            name=self.settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_document(self, doc_id: str, chunks: List[Document]) -> int:
        """Replace any existing chunks for `doc_id` and index the new chunks idempotently."""
        self.delete_document(doc_id)
        if not chunks:
            return 0

        ids = [f"{doc_id}::chunk_{i}" for i in range(len(chunks))]
        self.vectorstore.add_documents(documents=chunks, ids=ids)
        return len(chunks)

    def delete_document(self, doc_id: str) -> int:
        """Delete all chunks belonging to `doc_id` from ChromaDB."""
        existing = self.collection.get(where={"doc_id": doc_id}, include=[])
        existing_ids = existing.get("ids") or []
        if existing_ids:
            self.collection.delete(ids=existing_ids)
        return len(existing_ids)

    @staticmethod
    def _chunk_key(doc: Document) -> str:
        meta = doc.metadata or {}
        return f"{meta.get('doc_id', 'unknown')}::{meta.get('chunk_index', 0)}"

    def search(
        self,
        query: str,
        top_k: int = 4,
        filters: Optional[Dict[str, str]] = None,
    ) -> List[Tuple[Document, float]]:
        """Perform hybrid dense + BM25 RRF search (or dense-only if hybrid disabled) with metadata filtering."""
        total = self.count_chunks()
        if total == 0:
            return []

        where_clause = build_chroma_where_clause(filters)
        candidate_k = min(max(top_k * 2, top_k), total)

        raw_dense = self.vectorstore.similarity_search_with_score(
            query=query,
            k=candidate_k,
            filter=where_clause,
        )

        dense_by_key: Dict[str, Tuple[Document, float]] = {}
        dense_rank: Dict[str, int] = {}
        for rank, (doc, distance) in enumerate(raw_dense, start=1):
            relevance = max(0.0, min(1.0, 1.0 - float(distance)))
            key = self._chunk_key(doc)
            dense_by_key[key] = (doc, relevance)
            dense_rank[key] = rank

        if not self.settings.hybrid_search_enabled:
            ordered = sorted(dense_by_key.values(), key=lambda p: p[1], reverse=True)
            return [(doc, round(score, 4)) for doc, score in ordered[:top_k]]

        # Fetch filtered corpus subset for sparse BM25 exact-term matching (error codes, hostnames, flags)
        corpus_data = self.collection.get(
            where=where_clause,
            include=["documents", "metadatas"],
        )
        corpus_docs: List[Tuple[str, Document]] = []
        doc_by_key: Dict[str, Document] = {k: v[0] for k, v in dense_by_key.items()}
        for text, meta in zip(
            corpus_data.get("documents") or [],
            corpus_data.get("metadatas") or [],
        ):
            doc = Document(page_content=text or "", metadata=dict(meta or {}))
            key = self._chunk_key(doc)
            doc_by_key.setdefault(key, doc)
            corpus_docs.append((key, doc))

        bm25_raw = _bm25_scores(query, corpus_docs)
        bm25_sorted = sorted(bm25_raw.items(), key=lambda item: item[1][0], reverse=True)
        bm25_rank = {key: rank for rank, (key, _) in enumerate(bm25_sorted, start=1)}

        all_keys = set(dense_by_key.keys()) | set(bm25_rank.keys())
        fused: List[Tuple[Document, float, float]] = []
        rrf_k = 60.0

        for key in all_keys:
            rrf = 0.0
            if key in dense_rank:
                rrf += 1.0 / (rrf_k + dense_rank[key])
            if key in bm25_rank:
                rrf += 1.0 / (rrf_k + bm25_rank[key])

            dense_score = dense_by_key[key][1] if key in dense_by_key else 0.0
            raw_kw, coverage = bm25_raw.get(key, (0.0, 0.0))
            bm25_norm = ((raw_kw / (raw_kw + 2.5)) * coverage) if raw_kw > 0.0 else 0.0
            combined_relevance = max(0.0, min(1.0, 0.70 * dense_score + 0.30 * bm25_norm))
            fused.append((doc_by_key[key], combined_relevance, rrf))

        fused.sort(key=lambda item: (item[2], item[1]), reverse=True)
        return [(doc, round(score, 4)) for doc, score, _ in fused[:top_k]]

    def count_chunks(self) -> int:
        """Return total indexed chunk count in ChromaDB."""
        return self.collection.count()

    def list_documents(self) -> List[StoredDocumentSummary]:
        """Aggregate indexed chunks into unique knowledge base document summaries."""
        data = self.collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []

        grouped: Dict[str, Dict[str, Any]] = {}
        for meta in metadatas:
            if not meta:
                continue
            doc_id = str(meta.get("doc_id", "unknown"))
            if doc_id not in grouped:
                grouped[doc_id] = {
                    "doc_id": doc_id,
                    "title": str(meta.get("title", doc_id)),
                    "category": str(meta.get("category", "general")),
                    "os": str(meta.get("os", "all")),
                    "department": str(meta.get("department", "it_support")),
                    "severity": str(meta.get("severity", "medium")),
                    "source_path": str(meta.get("source_path", "")),
                    "chunk_count": 0,
                }
            grouped[doc_id]["chunk_count"] += 1

        summaries = [StoredDocumentSummary(**entry) for entry in grouped.values()]
        summaries.sort(key=lambda s: (s.category, s.title))
        return summaries

    @staticmethod
    def to_citations(results: List[Tuple[Document, float]]) -> List[Citation]:
        """Convert retrieved `(Document, score)` pairs into structured API Citation objects."""
        citations: List[Citation] = []
        for doc, score in results:
            meta = doc.metadata or {}
            excerpt = doc.page_content.strip()
            if len(excerpt) > 320:
                excerpt = excerpt[:317] + "..."
            citations.append(
                Citation(
                    doc_id=str(meta.get("doc_id", "unknown")),
                    title=str(meta.get("title", "IT Support SOP")),
                    section=str(meta.get("section", "Overview")),
                    category=str(meta.get("category", "general")),
                    os=str(meta.get("os", "all")),
                    source_path=str(meta.get("source_path", "")),
                    relevance_score=score,
                    excerpt=excerpt,
                )
            )
        return citations
