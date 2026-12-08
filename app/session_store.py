"""SQLite-backed multi-turn conversation history and telemetry metrics store."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


class SessionAndMetricsStore:
    """Persists multi-turn IT support chat history and query observability metrics."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    urgency TEXT NOT NULL,
                    escalated INTEGER NOT NULL,
                    top_relevance REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    fallback_used INTEGER NOT NULL,
                    redactions_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def append_turn(self, session_id: str, role: str, content: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO session_messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, content, now),
            )
            conn.commit()

    def get_history(self, session_id: str, limit: int = 8) -> List[Dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, created_at
                FROM session_messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return [
            {"role": r["role"], "content": r["content"], "created_at": r["created_at"]}
            for r in reversed(rows)
        ]

    def count_user_turns(self, session_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM session_messages WHERE session_id = ? AND role = 'user'",
                (session_id,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def record_telemetry(
        self,
        *,
        session_id: str,
        category: str,
        urgency: str,
        escalated: bool,
        top_relevance: float,
        latency_ms: float,
        fallback_used: bool,
        redactions: List[str],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_telemetry (
                    session_id, category, urgency, escalated, top_relevance,
                    latency_ms, fallback_used, redactions_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    category,
                    urgency,
                    1 if escalated else 0,
                    float(top_relevance),
                    float(latency_ms),
                    1 if fallback_used else 0,
                    json.dumps(redactions),
                    now,
                ),
            )
            conn.commit()

    def get_metrics_summary(self) -> Dict[str, Any]:
        """Compute operational KPIs: deflection rate, avg latency, avg relevance, category counts."""
        with self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    COALESCE(SUM(CASE WHEN escalated = 0 THEN 1 ELSE 0 END), 0) AS resolved_queries,
                    COALESCE(SUM(escalated), 0) AS escalated_queries,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(AVG(top_relevance), 0.0) AS avg_top_relevance,
                    COALESCE(SUM(fallback_used), 0) AS fallback_count
                FROM query_telemetry
                """
            ).fetchone()
            cat_rows = conn.execute(
                """
                SELECT category, COUNT(*) AS cnt
                FROM query_telemetry
                GROUP BY category
                ORDER BY cnt DESC
                """
            ).fetchall()

        total = int(agg["total_queries"]) if agg else 0
        resolved = int(agg["resolved_queries"]) if agg else 0
        deflection_rate = round((resolved / total) * 100.0, 1) if total > 0 else 0.0

        return {
            "total_queries": total,
            "resolved_queries": resolved,
            "escalated_queries": int(agg["escalated_queries"]) if agg else 0,
            "deflection_rate_pct": deflection_rate,
            "avg_latency_ms": round(float(agg["avg_latency_ms"]), 2) if agg else 0.0,
            "avg_top_relevance": round(float(agg["avg_top_relevance"]), 4) if agg else 0.0,
            "fallback_count": int(agg["fallback_count"]) if agg else 0,
            "by_category": {r["category"]: int(r["cnt"]) for r in cat_rows},
        }
