from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class SessionSummary:
    session_id: int
    model_path: str
    source_type: str
    source_path: str
    total_frames: int
    avg_inference_ms: float
    avg_fps: float


class AppRepository:
    def __init__(self, root_dir: Path | None = None) -> None:
        base = root_dir or Path.home() / ".yolo_detect"
        self.root_dir = base
        self.root_dir.mkdir(parents=True, exist_ok=True)

        self.config_path = self.root_dir / "config.json"
        self.db_path = self.root_dir / "runtime.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    model_path TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    total_frames INTEGER DEFAULT 0,
                    avg_inference_ms REAL DEFAULT 0,
                    avg_fps REAL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS frame_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    frame_id INTEGER NOT NULL,
                    inference_ms REAL NOT NULL,
                    detection_count INTEGER NOT NULL,
                    exported_image_path TEXT,
                    exported_csv_path TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES run_sessions(id)
                )
                """
            )

    def load_config(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return {}
        with self.config_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def save_config(self, payload: dict[str, Any]) -> None:
        with self.config_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

    def create_session(self, started_at: str, model_path: str, source_type: str, source_path: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO run_sessions (started_at, model_path, source_type, source_path)
                VALUES (?, ?, ?, ?)
                """,
                (started_at, model_path, source_type, source_path),
            )
            return int(cursor.lastrowid)

    def finish_session(
        self,
        session_id: int,
        ended_at: str,
        total_frames: int,
        avg_inference_ms: float,
        avg_fps: float,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE run_sessions
                SET ended_at = ?, total_frames = ?, avg_inference_ms = ?, avg_fps = ?
                WHERE id = ?
                """,
                (ended_at, total_frames, avg_inference_ms, avg_fps, session_id),
            )

    def record_frame(
        self,
        session_id: int,
        frame_id: int,
        inference_ms: float,
        detection_count: int,
        created_at: str,
        exported_image_path: str | None = None,
        exported_csv_path: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO frame_records (
                    session_id, frame_id, inference_ms, detection_count,
                    exported_image_path, exported_csv_path, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    frame_id,
                    inference_ms,
                    detection_count,
                    exported_image_path,
                    exported_csv_path,
                    created_at,
                ),
            )

    def get_latest_session(self) -> SessionSummary | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, model_path, source_type, source_path, total_frames, avg_inference_ms, avg_fps
                FROM run_sessions
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()

        if row is None:
            return None

        return SessionSummary(
            session_id=int(row[0]),
            model_path=str(row[1]),
            source_type=str(row[2]),
            source_path=str(row[3]),
            total_frames=int(row[4]),
            avg_inference_ms=float(row[5]),
            avg_fps=float(row[6]),
        )

    def session_to_dict(self, summary: SessionSummary | None) -> dict[str, Any]:
        if summary is None:
            return {}
        return asdict(summary)
