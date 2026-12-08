"""Offline RAG & Escalation Evaluation Harness.

Measures Retrieval Hit Rate@K, Citation Grounding Rate, and Escalation Accuracy
against a labeled IT support benchmark in `eval/eval_dataset.json`.
"""

from __future__ import annotations

import gc
import json
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import Settings
from app.models import QueryRequest
from app.services import CopilotServices


def run_evaluation() -> dict:
    dataset_path = Path(__file__).resolve().parent / "eval_dataset.json"
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        settings = Settings(
            llm_provider="mock",
            embedding_provider="mock",
            chroma_persist_dir=str(tmp_path / "chroma"),
            escalation_db_path=str(tmp_path / "esc.db"),
            knowledge_base_dir=str(ROOT_DIR / "data" / "knowledge_base"),
            auto_ingest_on_startup=False,
        )
        svc = CopilotServices(settings)
        svc.ingest_knowledge_base_dir()

        retrieval_hits = 0
        retrieval_total = 0
        escalation_correct = 0
        grounded_citations_ok = 0
        non_escalated_total = 0

        for case in cases:
            resp = svc.graph.invoke(QueryRequest(query=case["query"]))
            cited_docs = [c.doc_id for c in resp.citations]

            if case["expected_doc_id"]:
                retrieval_total += 1
                if case["expected_doc_id"] in cited_docs:
                    retrieval_hits += 1

            if resp.escalated == case["expected_escalated"]:
                escalation_correct += 1

            if not case["expected_escalated"]:
                non_escalated_total += 1
                if not resp.escalated and cited_docs and "[Source:" in resp.answer:
                    grounded_citations_ok += 1

        report = {
            "total_cases": len(cases),
            "retrieval_hit_rate": round(retrieval_hits / max(retrieval_total, 1), 4),
            "escalation_accuracy": round(escalation_correct / max(len(cases), 1), 4),
            "citation_grounding_rate": round(grounded_citations_ok / max(non_escalated_total, 1), 4),
        }
        del svc
        gc.collect()
        print(json.dumps(report, indent=2))
        return report


if __name__ == "__main__":
    result = run_evaluation()
    if result["escalation_accuracy"] < 0.85 or result["retrieval_hit_rate"] < 0.85:
        raise SystemExit(1)
