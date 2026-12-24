from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

from .rag_sop import HybridSOPRetriever

TOOL_SCHEMAS: List[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_sop",
            "description": "Retrieve relevant security emergency SOP clauses and notification targets using hybrid BM25+vector RAG.",
            "parameters": {
                "type": "object",
                "properties": {
                    "event_type": {
                        "type": "string",
                        "description": "Canonical event type, e.g. unauthorized_intrusion, blacklist_hit, loitering, mask_or_occlusion, poster_or_screen.",
                    },
                    "risk_level": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                        "description": "Assessed risk level from the VLM verifier.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional scene description to refine SOP retrieval.",
                    },
                },
                "required": ["event_type", "risk_level"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_recent_alerts",
            "description": "Query recent alerts in SQLite for the same zone to detect alert storms and support deduplication/escalation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "zone_id": {"type": "string", "description": "Camera/zone identifier, e.g. exhibition_hall, server_corridor."},
                    "minutes": {"type": "integer", "minimum": 1, "maximum": 1440, "default": 30},
                },
                "required": ["zone_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dispatch_work_order",
            "description": "Create or merge a structured security work order in SQLite according to the matched SOP clause.",
            "parameters": {
                "type": "object",
                "properties": {
                    "level": {"type": "string", "enum": ["P0", "P1", "P2", "INFO"]},
                    "zone_id": {"type": "string"},
                    "event_type": {"type": "string"},
                    "summary": {"type": "string"},
                    "sop_clause": {"type": "string", "description": "Matched SOP clause ID, e.g. SOP-04."},
                    "actions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Concrete step-by-step actions to take.",
                    },
                },
                "required": ["level", "zone_id", "event_type", "summary", "sop_clause", "actions"],
            },
        },
    },
]


class GuardToolbox:
    """Local SQLite-backed tools invoked by the Agent via Function Calling."""

    def __init__(self, db_path: str | Path, retriever: HybridSOPRetriever, dedup_window_minutes: int = 30) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.retriever = retriever
        self.dedup_window_minutes = dedup_window_minutes
        self._lock = threading.RLock()
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=15.0)
            conn.row_factory = sqlite3.Row
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    zone_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    is_valid_alert INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS work_orders (
                    ticket_id TEXT PRIMARY KEY,
                    level TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    sop_clause TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    actions_json TEXT NOT NULL,
                    alert_count INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def record_alert(
        self,
        zone_id: str,
        event_type: str,
        risk_level: str,
        is_valid_alert: bool,
        summary: str,
        timestamp: datetime | None = None,
    ) -> None:
        ts = (timestamp or datetime.now(timezone.utc)).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alerts (zone_id, event_type, risk_level, is_valid_alert, summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (zone_id, event_type, risk_level, 1 if is_valid_alert else 0, summary, ts),
            )

    def search_sop(self, event_type: str, risk_level: str, query: str = "") -> Dict[str, Any]:
        combined_query = f"{event_type} {risk_level} {query}".strip()
        hits = self.retriever.retrieve(combined_query, top_k=2)
        return {"query": combined_query, "matches": hits}

    def query_recent_alerts(self, zone_id: str, minutes: int | None = None) -> Dict[str, Any]:
        window = int(minutes or self.dedup_window_minutes)
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=window)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, zone_id, event_type, risk_level, summary, created_at
                FROM alerts
                WHERE zone_id = ? AND is_valid_alert = 1 AND created_at >= ?
                ORDER BY created_at DESC
                """,
                (zone_id, cutoff),
            ).fetchall()

        alerts = [dict(r) for r in rows]
        return {
            "zone_id": zone_id,
            "window_minutes": window,
            "recent_valid_alert_count": len(alerts),
            "alert_storm_detected": len(alerts) >= 3,
            "recent_alerts": alerts[:5],
        }

    def dispatch_work_order(
        self,
        level: str,
        zone_id: str,
        event_type: str,
        summary: str,
        sop_clause: str,
        actions: List[str],
    ) -> Dict[str, Any]:
        # Deterministic 1-to-1 SOP guardrail: P0->SOP-04, P1->SOP-03, P2->SOP-02 (never SOP-01 on a ticket)
        canonical_clause = {"P0": "SOP-04", "P1": "SOP-03", "P2": "SOP-02"}
        if level in canonical_clause:
            sop_clause = canonical_clause[level]

        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        cutoff = (now - timedelta(minutes=self.dedup_window_minutes)).isoformat()

        with self._connect() as conn:
            # SOP-06: Alert-storm merging when an open ticket exists for the same zone & event in the window
            existing = conn.execute(
                """
                SELECT ticket_id, level, alert_count
                FROM work_orders
                WHERE zone_id = ? AND event_type = ? AND status = 'OPEN' AND updated_at >= ?
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (zone_id, event_type, cutoff),
            ).fetchone()

            if existing is not None:
                new_count = int(existing["alert_count"]) + 1
                new_level = existing["level"]
                # Escalate one tier once merged count hits 5
                if new_count >= 5 and new_level == "P2":
                    new_level = "P1"
                elif new_count >= 5 and new_level == "P1":
                    new_level = "P0"

                conn.execute(
                    """
                    UPDATE work_orders
                    SET alert_count = ?, level = ?, summary = ?, updated_at = ?
                    WHERE ticket_id = ?
                    """,
                    (new_count, new_level, summary, now_iso, existing["ticket_id"]),
                )
                return {
                    "ticket_id": existing["ticket_id"],
                    "merged": True,
                    "alert_storm": new_count >= 3,
                    "alert_count": new_count,
                    "level": new_level,
                    "sop_clause": canonical_clause.get(new_level, sop_clause),
                    "status": "OPEN",
                    "updated_at": now_iso,
                }

            ticket_id = f"WO-{now.strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
            conn.execute(
                """
                INSERT INTO work_orders
                (ticket_id, level, zone_id, event_type, sop_clause, summary, actions_json, alert_count, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, 'OPEN', ?, ?)
                """,
                (
                    ticket_id,
                    level,
                    zone_id,
                    event_type,
                    sop_clause,
                    summary,
                    json.dumps(actions, ensure_ascii=False),
                    now_iso,
                    now_iso,
                ),
            )
            return {
                "ticket_id": ticket_id,
                "merged": False,
                "alert_count": 1,
                "level": level,
                "sop_clause": sop_clause,
                "status": "OPEN",
                "created_at": now_iso,
            }

    def list_work_orders(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT ticket_id, level, zone_id, event_type, sop_clause, summary, actions_json, alert_count, status, created_at, updated_at
                FROM work_orders
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["actions"] = json.loads(item.pop("actions_json"))
            out.append(item)
        return out

    def list_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, zone_id, event_type, risk_level, is_valid_alert, summary, created_at
                FROM alerts
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            total_alerts = int(conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0])
            valid_alerts = int(conn.execute("SELECT COUNT(*) FROM alerts WHERE is_valid_alert = 1").fetchone()[0])
            suppressed_alerts = total_alerts - valid_alerts
            total_tickets = int(conn.execute("SELECT COUNT(*) FROM work_orders").fetchone()[0])
            open_tickets = int(conn.execute("SELECT COUNT(*) FROM work_orders WHERE status = 'OPEN'").fetchone()[0])
        return {
            "total_alerts": total_alerts,
            "valid_alerts": valid_alerts,
            "suppressed_false_positives": suppressed_alerts,
            "suppression_rate_pct": round((suppressed_alerts / total_alerts * 100.0), 1) if total_alerts else 0.0,
            "total_tickets": total_tickets,
            "open_tickets": open_tickets,
        }

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name == "search_sop":
            return self.search_sop(
                event_type=str(arguments["event_type"]),
                risk_level=str(arguments["risk_level"]),
                query=str(arguments.get("query", "")),
            )
        if tool_name == "query_recent_alerts":
            return self.query_recent_alerts(
                zone_id=str(arguments["zone_id"]),
                minutes=int(arguments.get("minutes", self.dedup_window_minutes)),
            )
        if tool_name == "dispatch_work_order":
            actions = arguments.get("actions", [])
            if not isinstance(actions, list):
                raise ValueError("Field 'actions' must be a list of strings")
            return self.dispatch_work_order(
                level=str(arguments["level"]),
                zone_id=str(arguments["zone_id"]),
                event_type=str(arguments["event_type"]),
                summary=str(arguments["summary"]),
                sop_clause=str(arguments["sop_clause"]),
                actions=[str(a) for a in actions],
            )
        raise ValueError(f"Unknown tool: {tool_name}")
