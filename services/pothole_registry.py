"""Persistent pothole identity and time-based follow-up reporting.

Reporting policy (Option A):
- Initial confirmed observation: issue INITIAL alert and store first_confirmed_at.
- At/after day 7 from first confirmation: on a new confirmed observation,
  issue one DAY_7_FOLLOWUP alert.
- At/after day 28 from first confirmation: on a later confirmed observation,
  issue one DAY_28_FOLLOWUP alert.
- Each follow-up is issued at most once per pothole.
- A follow-up is never sent by the clock alone; the pothole must be reconfirmed.

Identity is approximated from a fixed camera/source identifier and bounding-box
IoU. This is suitable as an initial fixed-camera implementation, not a
cross-camera geospatial identity solution.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence

logger = logging.getLogger("CitySense.PotholeRegistry")


class PotholeRegistry:
    """SQLite-backed registry for persistent pothole follow-up reminders."""

    def __init__(
        self,
        database_path: str = "logs/pothole_registry.sqlite3",
        matching_iou: float = 0.30,
    ):
        if not 0.0 <= matching_iou <= 1.0:
            raise ValueError("matching_iou must be between 0 and 1")
        self.database_path = os.path.abspath(database_path)
        self.matching_iou = float(matching_iou)
        os.makedirs(os.path.dirname(self.database_path), exist_ok=True)
        self._initialize_database()

    def _connect(self):
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_database(self):
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS potholes (
                    pothole_id TEXT PRIMARY KEY,
                    camera_id TEXT NOT NULL,
                    bbox_json TEXT NOT NULL,
                    first_confirmed_at TEXT NOT NULL,
                    last_confirmed_at TEXT NOT NULL,
                    day7_alert_sent INTEGER NOT NULL DEFAULT 0,
                    day28_alert_sent INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    last_confidence REAL
                )
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS idx_potholes_camera_status
                ON potholes(camera_id, status)
            """)
            db.commit()

    @staticmethod
    def _as_utc(value: Optional[datetime]) -> datetime:
        if value is None:
            return datetime.now(timezone.utc)
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @staticmethod
    def _parse_timestamp(value: str) -> datetime:
        parsed = datetime.fromisoformat(value)
        return PotholeRegistry._as_utc(parsed)

    @staticmethod
    def _iou(a: Sequence[float], b: Sequence[float]) -> float:
        if len(a) != 4 or len(b) != 4:
            return 0.0
        ax1, ay1, ax2, ay2 = map(float, a)
        bx1, by1, bx2, by2 = map(float, b)
        iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        ih = max(0.0, min(ay2, by2) - max(ay1, by1))
        intersection = iw * ih
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    def _find_existing(self, db, camera_id: str, bbox):
        rows = db.execute(
            "SELECT * FROM potholes WHERE camera_id=? AND status='ACTIVE'",
            (camera_id,),
        ).fetchall()
        best_row, best_score = None, self.matching_iou
        for row in rows:
            previous_bbox = json.loads(row["bbox_json"])
            score = self._iou(previous_bbox, bbox)
            if score > best_score:
                best_row, best_score = row, score
        return best_row

    def confirm_observation(
        self,
        camera_id: str,
        bbox: Sequence[float],
        confidence: Optional[float] = None,
        observed_at: Optional[datetime] = None,
    ) -> dict:
        """Register one temporally confirmed observation.

        Returns a dict containing action, pothole_id, alert_due, and schedule
        metadata. Call this only after the frame-level temporal validator has
        confirmed the pothole.
        """
        if not camera_id or not str(camera_id).strip():
            raise ValueError("camera_id must be a non-empty stable camera/source identifier")
        if bbox is None or len(bbox) != 4:
            raise ValueError("bbox must contain [x1, y1, x2, y2]")
        bbox = [float(v) for v in bbox]
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError("bbox coordinates must define a positive-area box")

        now = self._as_utc(observed_at)
        timestamp = now.isoformat(timespec="seconds")
        camera_id = str(camera_id).strip()

        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = self._find_existing(db, camera_id, bbox)

            if existing is None:
                pothole_id = str(uuid.uuid4())
                db.execute("""
                    INSERT INTO potholes (
                        pothole_id, camera_id, bbox_json, first_confirmed_at,
                        last_confirmed_at, last_confidence
                    ) VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    pothole_id, camera_id, json.dumps(bbox),
                    timestamp, timestamp, confidence,
                ))
                db.commit()
                return {
                    "action": "INITIAL_CONFIRMATION",
                    "pothole_id": pothole_id,
                    "alert_due": True,
                    "report_stage": "INITIAL",
                    "first_confirmed_at": timestamp,
                    "next_followup_due": (now + timedelta(days=7)).isoformat(timespec="seconds"),
                }

            pothole_id = existing["pothole_id"]
            first_seen = self._parse_timestamp(existing["first_confirmed_at"])
            elapsed = now - first_seen

            # Refresh the most recent observed bounding box/time even when no
            # follow-up is due. Preserve first_confirmed_at as the schedule anchor.
            db.execute("""
                UPDATE potholes
                SET bbox_json=?, last_confirmed_at=?, last_confidence=?
                WHERE pothole_id=?
            """, (json.dumps(bbox), timestamp, confidence, pothole_id))

            stage = None
            if elapsed >= timedelta(days=28) and not existing["day28_alert_sent"]:
                stage = "DAY_28_FOLLOWUP"
                db.execute(
                    "UPDATE potholes SET day28_alert_sent=1 WHERE pothole_id=?",
                    (pothole_id,),
                )
            elif elapsed >= timedelta(days=7) and not existing["day7_alert_sent"]:
                stage = "DAY_7_FOLLOWUP"
                db.execute(
                    "UPDATE potholes SET day7_alert_sent=1 WHERE pothole_id=?",
                    (pothole_id,),
                )

            db.commit()
            next_due = None
            if not existing["day7_alert_sent"] and stage != "DAY_7_FOLLOWUP":
                next_due = first_seen + timedelta(days=7)
            elif not existing["day28_alert_sent"] and stage != "DAY_28_FOLLOWUP":
                next_due = first_seen + timedelta(days=28)

            return {
                "action": stage or "RECONFIRMED_NO_ALERT_DUE",
                "pothole_id": pothole_id,
                "alert_due": stage is not None,
                "report_stage": stage,
                "first_confirmed_at": existing["first_confirmed_at"],
                "last_confirmed_at": timestamp,
                "elapsed_days": elapsed.total_seconds() / 86400.0,
                "next_followup_due": next_due.isoformat(timespec="seconds") if next_due else None,
            }

    def mark_repaired(self, pothole_id: str, repaired_at: Optional[datetime] = None) -> bool:
        """Mark a pothole record repaired so it no longer matches active defects."""
        timestamp = self._as_utc(repaired_at).isoformat(timespec="seconds")
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE potholes SET status='REPAIRED', last_confirmed_at=? WHERE pothole_id=?",
                (timestamp, pothole_id),
            )
            db.commit()
            return cursor.rowcount > 0

    def get_record(self, pothole_id: str):
        """Return one record as a dictionary, or None if it does not exist."""
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM potholes WHERE pothole_id=?", (pothole_id,)
            ).fetchone()
            return dict(row) if row else None
