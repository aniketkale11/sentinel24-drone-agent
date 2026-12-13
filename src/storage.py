"""SQLite + FTS5 frame-by-frame index, logs, alerts, and entity history store."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

from src.models import AgentStepResult, DetectedEntity, DroneTelemetry, LogEntry, SecurityAlert


class FrameIndexDB:
    """Persistent SQLite database for frame-by-frame indexing and temporal/object queries."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.fts_enabled = False
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS frames (
                frame_id INTEGER PRIMARY KEY,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                altitude_m REAL NOT NULL,
                battery_pct INTEGER NOT NULL,
                dock_status TEXT NOT NULL,
                raw_text TEXT,
                description TEXT NOT NULL,
                entities_json TEXT NOT NULL,
                entities_text TEXT NOT NULL,
                engine_used TEXT NOT NULL,
                reasoning_trace TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                message TEXT NOT NULL,
                entities_json TEXT NOT NULL,
                engine TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS alerts (
                alert_id TEXT PRIMARY KEY,
                frame_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                severity TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                rule_triggered TEXT NOT NULL,
                recommended_action TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS entity_sightings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                normalized_key TEXT NOT NULL,
                label TEXT NOT NULL,
                category TEXT NOT NULL,
                frame_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                activity TEXT NOT NULL
            );
            """
        )
        try:
            cur.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
                    frame_id UNINDEXED,
                    timestamp,
                    zone,
                    description,
                    entities_text
                );
                """
            )
            self.fts_enabled = True
        except sqlite3.OperationalError:
            self.fts_enabled = False
        self.conn.commit()

    def reset(self) -> None:
        """Clear all indexed data for a fresh patrol session."""
        cur = self.conn.cursor()
        cur.execute("DELETE FROM frames;")
        cur.execute("DELETE FROM logs;")
        cur.execute("DELETE FROM alerts;")
        cur.execute("DELETE FROM entity_sightings;")
        if self.fts_enabled:
            cur.execute("DELETE FROM frames_fts;")
        self.conn.commit()

    def index_step(
        self,
        telemetry: DroneTelemetry,
        raw_text: Optional[str],
        step: AgentStepResult,
    ) -> None:
        """Persist a processed frame, its log, alerts, and entity sightings."""
        cur = self.conn.cursor()
        entities_json = json.dumps([e.model_dump() for e in step.entities])
        entities_text = " ".join(f"{e.label} {e.category} {e.activity}" for e in step.entities)

        cur.execute(
            """
            INSERT OR REPLACE INTO frames (
                frame_id, timestamp, zone, altitude_m, battery_pct, dock_status,
                raw_text, description, entities_json, entities_text, engine_used, reasoning_trace
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                telemetry.frame_id,
                telemetry.timestamp,
                telemetry.zone,
                telemetry.altitude_m,
                telemetry.battery_pct,
                telemetry.dock_status,
                raw_text or "",
                step.description,
                entities_json,
                entities_text,
                step.engine_used,
                step.reasoning_trace,
            ),
        )

        if self.fts_enabled:
            cur.execute("DELETE FROM frames_fts WHERE frame_id = ?", (telemetry.frame_id,))
            cur.execute(
                """
                INSERT INTO frames_fts (frame_id, timestamp, zone, description, entities_text)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    telemetry.frame_id,
                    telemetry.timestamp,
                    telemetry.zone,
                    step.description,
                    entities_text,
                ),
            )

        cur.execute(
            """
            INSERT INTO logs (frame_id, timestamp, zone, message, entities_json, engine)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                step.log.frame_id,
                step.log.timestamp,
                step.log.zone,
                step.log.message,
                json.dumps(step.log.entities),
                step.log.engine,
            ),
        )

        for alert in step.alerts:
            cur.execute(
                """
                INSERT OR REPLACE INTO alerts (
                    alert_id, frame_id, timestamp, zone, severity,
                    title, message, rule_triggered, recommended_action
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    alert.frame_id,
                    alert.timestamp,
                    alert.zone,
                    alert.severity,
                    alert.title,
                    alert.message,
                    alert.rule_triggered,
                    alert.recommended_action,
                ),
            )

        for ent in step.entities:
            cur.execute(
                """
                INSERT INTO entity_sightings (
                    normalized_key, label, category, frame_id, timestamp, zone, activity
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ent.normalized_key,
                    ent.label,
                    ent.category,
                    telemetry.frame_id,
                    telemetry.timestamp,
                    telemetry.zone,
                    ent.activity,
                ),
            )

        self.conn.commit()

    def query_frames(
        self,
        object_query: Optional[str] = None,
        zone: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ) -> list[dict]:
        """Query indexed frames by object/keyword, zone, and/or time window."""
        clauses: list[str] = []
        params: list[str | int] = []

        if object_query and object_query.strip():
            q = object_query.strip()
            if self.fts_enabled and all(ch.isalnum() or ch.isspace() for ch in q):
                tokens = [f"{tok}*" for tok in q.split() if tok]
                fts_expr = " AND ".join(tokens)
                clauses.append(
                    "frame_id IN (SELECT frame_id FROM frames_fts WHERE frames_fts MATCH ?)"
                )
                params.append(fts_expr)
            else:
                like = f"%{q}%"
                clauses.append("(description LIKE ? OR entities_text LIKE ? OR raw_text LIKE ?)")
                params.extend([like, like, like])

        if zone and zone.strip() and zone.strip().lower() != "all":
            clauses.append("LOWER(zone) = LOWER(?)")
            params.append(zone.strip())

        if start_time and start_time.strip():
            clauses.append("timestamp >= ?")
            params.append(start_time.strip())

        if end_time and end_time.strip():
            clauses.append("timestamp <= ?")
            params.append(end_time.strip())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM frames {where_sql} ORDER BY frame_id ASC"
        rows = self.conn.execute(sql, params).fetchall()
        return [self._row_to_frame_dict(r) for r in rows]

    def get_entity_sightings(self, normalized_key: str) -> list[dict]:
        """Return chronological sightings of a normalized entity key."""
        rows = self.conn.execute(
            """
            SELECT * FROM entity_sightings
            WHERE normalized_key = ?
            ORDER BY frame_id ASC
            """,
            (normalized_key,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_all_frames(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM frames ORDER BY frame_id ASC").fetchall()
        return [self._row_to_frame_dict(r) for r in rows]

    def get_all_logs(self) -> list[LogEntry]:
        rows = self.conn.execute("SELECT * FROM logs ORDER BY frame_id ASC, id ASC").fetchall()
        return [
            LogEntry(
                frame_id=r["frame_id"],
                timestamp=r["timestamp"],
                zone=r["zone"],
                message=r["message"],
                entities=json.loads(r["entities_json"]),
                engine=r["engine"],
            )
            for r in rows
        ]

    def get_all_alerts(self) -> list[SecurityAlert]:
        rows = self.conn.execute("SELECT * FROM alerts ORDER BY frame_id ASC").fetchall()
        return [SecurityAlert(**dict(r)) for r in rows]

    def _row_to_frame_dict(self, row: sqlite3.Row) -> dict:
        d = dict(row)
        d["entities"] = [DetectedEntity(**e) for e in json.loads(d.pop("entities_json"))]
        return d

    def close(self) -> None:
        self.conn.close()

