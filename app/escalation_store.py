"""SQLite persistence for escalated IT support tickets and human review decisions."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from app.models import Citation, EscalationStatus, EscalationTicket, HumanReviewRequest


class EscalationStore:
    """Thread-safe SQLite repository for unresolved support tickets awaiting human review."""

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
                CREATE TABLE IF NOT EXISTS escalation_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    user_email TEXT NOT NULL,
                    query TEXT NOT NULL,
                    category TEXT NOT NULL,
                    urgency TEXT NOT NULL,
                    escalation_reason TEXT NOT NULL,
                    ai_draft_summary TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reviewer_name TEXT,
                    human_resolution TEXT,
                    added_to_kb INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def create_ticket(
        self,
        *,
        session_id: str,
        user_email: str,
        query: str,
        category: str,
        urgency: str,
        escalation_reason: str,
        ai_draft_summary: str,
        citations: List[Citation],
    ) -> EscalationTicket:
        """Create and persist a new escalation ticket for Tier-2/Tier-3 human review."""
        now = datetime.now(timezone.utc)
        ticket_id = f"INC-{uuid.uuid4().hex[:8].upper()}"
        citations_json = json.dumps([c.model_dump() for c in citations])

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO escalation_tickets (
                    ticket_id, session_id, user_email, query, category, urgency,
                    escalation_reason, ai_draft_summary, citations_json, status,
                    reviewer_name, human_resolution, added_to_kb, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, ?, ?)
                """,
                (
                    ticket_id,
                    session_id,
                    user_email,
                    query,
                    category,
                    urgency,
                    escalation_reason,
                    ai_draft_summary,
                    citations_json,
                    EscalationStatus.PENDING_REVIEW.value,
                    now.isoformat(),
                    now.isoformat(),
                ),
            )
            conn.commit()

        return EscalationTicket(
            ticket_id=ticket_id,
            session_id=session_id,
            user_email=user_email,
            query=query,
            category=category,
            urgency=urgency,
            escalation_reason=escalation_reason,
            ai_draft_summary=ai_draft_summary,
            citations=citations,
            status=EscalationStatus.PENDING_REVIEW,
            created_at=now,
            updated_at=now,
        )

    def list_tickets(self, status: Optional[EscalationStatus] = None) -> List[EscalationTicket]:
        """List escalation tickets ordered by most recent first."""
        with self._connect() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM escalation_tickets WHERE status = ? ORDER BY created_at DESC",
                    (status.value,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM escalation_tickets ORDER BY created_at DESC"
                ).fetchall()
        return [self._row_to_ticket(row) for row in rows]

    def get_ticket(self, ticket_id: str) -> Optional[EscalationTicket]:
        """Retrieve a single escalation ticket by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM escalation_tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
        return self._row_to_ticket(row) if row else None

    def review_ticket(
        self,
        ticket_id: str,
        review: HumanReviewRequest,
        added_to_kb: bool = False,
    ) -> Optional[EscalationTicket]:
        """Record a human engineer's review decision and resolution notes."""
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE escalation_tickets
                SET status = ?,
                    reviewer_name = ?,
                    human_resolution = ?,
                    added_to_kb = CASE WHEN ? = 1 THEN 1 ELSE added_to_kb END,
                    updated_at = ?
                WHERE ticket_id = ?
                """,
                (
                    review.status.value,
                    review.reviewer_name,
                    review.human_resolution,
                    1 if added_to_kb else 0,
                    now.isoformat(),
                    ticket_id,
                ),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_ticket(ticket_id)

    def count_pending(self) -> int:
        """Return count of tickets awaiting or in human review."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM escalation_tickets WHERE status IN (?, ?)",
                (EscalationStatus.PENDING_REVIEW.value, EscalationStatus.IN_REVIEW.value),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    @staticmethod
    def _row_to_ticket(row: sqlite3.Row) -> EscalationTicket:
        citations_data = json.loads(row["citations_json"] or "[]")
        citations = [Citation(**item) for item in citations_data]
        return EscalationTicket(
            ticket_id=row["ticket_id"],
            session_id=row["session_id"],
            user_email=row["user_email"],
            query=row["query"],
            category=row["category"],
            urgency=row["urgency"],
            escalation_reason=row["escalation_reason"],
            ai_draft_summary=row["ai_draft_summary"],
            citations=citations,
            status=EscalationStatus(row["status"]),
            reviewer_name=row["reviewer_name"],
            human_resolution=row["human_resolution"],
            added_to_kb=bool(row["added_to_kb"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
