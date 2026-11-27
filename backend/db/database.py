"""Database layer for saved ORIENT 3D sessions."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


class SessionDatabase:
    def __init__(self, path: str | Path = "orient3d_history.db"):
        self.path = str(path)
        self._memory_connection: sqlite3.Connection | None = None
        self.initialize()

    def connect(self):
        if self.path == ":memory:":
            if self._memory_connection is None:
                self._memory_connection = sqlite3.connect(self.path, check_same_thread=False)
            return self._memory_connection
        parent = Path(self.path).expanduser().parent
        parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.path)

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
                created_at TEXT NOT NULL, readings INTEGER NOT NULL,
                orientation TEXT NOT NULL, determinant REAL NOT NULL,
                orthogonality_error REAL NOT NULL, corrected INTEGER NOT NULL DEFAULT 0)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS sensor_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL,
                position INTEGER NOT NULL, dx_deg REAL, dy_deg REAL, dz_deg REAL,
                FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE)""")

    def save_session(self, name: str, readings: list[dict[str, float]], orientation: np.ndarray,
                     det: float, error: float, corrected: bool = False) -> int:
        with self.connect() as conn:
            cursor = conn.execute("INSERT INTO sessions(name, created_at, readings, orientation, determinant, orthogonality_error, corrected) VALUES (?, ?, ?, ?, ?, ?, ?)",
                                  (name, datetime.now(timezone.utc).isoformat(), len(readings), json.dumps(np.asarray(orientation).tolist()), det, error, int(corrected)))
            session_id = int(cursor.lastrowid)
            conn.executemany("INSERT INTO sensor_readings(session_id, position, dx_deg, dy_deg, dz_deg) VALUES (?, ?, ?, ?, ?)",
                             [(session_id, i, r["dx_deg"], r["dy_deg"], r["dz_deg"]) for i, r in enumerate(readings)])
        return session_id

    def list_sessions(self) -> list[tuple]:
        with self.connect() as conn:
            return conn.execute("SELECT id, name, created_at, readings, determinant, orthogonality_error, corrected FROM sessions ORDER BY id DESC").fetchall()

    def get_session(self, session_id: int) -> dict:
        with self.connect() as conn:
            session = conn.execute("SELECT id, name, created_at, readings, orientation, determinant, orthogonality_error, corrected FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if session is None:
                raise ValueError("session not found")
            readings = conn.execute("SELECT position, dx_deg, dy_deg, dz_deg FROM sensor_readings WHERE session_id = ? ORDER BY position", (session_id,)).fetchall()
        return {"id": session[0], "name": session[1], "created_at": session[2], "readings": session[3], "orientation": np.array(json.loads(session[4])), "determinant": session[5], "orthogonality_error": session[6], "corrected": bool(session[7]), "sensor_readings": readings}

    def delete_session(self, session_id: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM sensor_readings WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
