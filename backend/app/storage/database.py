"""Thread-safe SQLite storage and Parquet dataset exporter for ML training."""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd

from app.schemas import BehavioralFeatureWindow, SessionLabel, SessionRecord


FEATURE_COLUMNS: tuple[str, ...] = tuple(
    field_name
    for field_name in BehavioralFeatureWindow.model_fields
    if field_name not in {"session_id", "user_id", "window_start", "window_end", "window_duration_s"}
)


class TelemetryStorage:
    """Manages local SQLite persistence and labeled ML dataset export."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        feature_defs = ",\n                ".join(
            f"{col} {'INTEGER' if BehavioralFeatureWindow.model_fields[col].annotation is int else 'REAL'} NOT NULL"
            for col in FEATURE_COLUMNS
        )
        with self._connect() as conn:
            conn.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    task_type TEXT NOT NULL DEFAULT 'other',
                    is_active INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS feature_windows (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    window_start REAL NOT NULL,
                    window_end REAL NOT NULL,
                    window_duration_s REAL NOT NULL,
                    {feature_defs},
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_fw_session_time
                    ON feature_windows(session_id, window_start, window_end);

                CREATE TABLE IF NOT EXISTS session_labels (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    task_type TEXT NOT NULL,
                    stress_level REAL NOT NULL,
                    burnout_risk REAL NOT NULL,
                    mental_fatigue REAL NOT NULL,
                    productivity_score REAL NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_labels_session_time
                    ON session_labels(session_id, timestamp);
                """
            )

    def create_session(
        self,
        user_id: str = "default",
        task_type: str = "other",
        session_id: str | None = None,
        started_at: float | None = None,
    ) -> SessionRecord:
        sid = session_id or uuid.uuid4().hex
        start_ts = started_at if started_at is not None else time.time()
        record = SessionRecord(
            session_id=sid,
            user_id=user_id,
            started_at=start_ts,
            ended_at=None,
            task_type=task_type,
            is_active=True,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, user_id, started_at, ended_at, task_type, is_active)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (record.session_id, record.user_id, record.started_at, None, record.task_type, 1),
            )
        return record

    def end_session(self, session_id: str, ended_at: float | None = None) -> None:
        end_ts = ended_at if ended_at is not None else time.time()
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET ended_at = ?, is_active = 0 WHERE session_id = ?",
                (end_ts, session_id),
            )

    def get_session(self, session_id: str) -> SessionRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return SessionRecord(
            session_id=row["session_id"],
            user_id=row["user_id"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            task_type=row["task_type"],
            is_active=bool(row["is_active"]),
        )

    def insert_feature_window(self, window: BehavioralFeatureWindow) -> int:
        cols = [
            "session_id",
            "user_id",
            "window_start",
            "window_end",
            "window_duration_s",
            *FEATURE_COLUMNS,
        ]
        placeholders = ", ".join(["?"] * len(cols))
        values = [getattr(window, col) for col in cols]
        with self._connect() as conn:
            cur = conn.execute(
                f"INSERT INTO feature_windows ({', '.join(cols)}) VALUES ({placeholders})",
                values,
            )
            return int(cur.lastrowid)

    def insert_feature_windows_batch(self, windows: list[BehavioralFeatureWindow]) -> int:
        if not windows:
            return 0
        cols = [
            "session_id",
            "user_id",
            "window_start",
            "window_end",
            "window_duration_s",
            *FEATURE_COLUMNS,
        ]
        placeholders = ", ".join(["?"] * len(cols))
        rows = [[getattr(w, col) for col in cols] for w in windows]
        with self._connect() as conn:
            conn.executemany(
                f"INSERT INTO feature_windows ({', '.join(cols)}) VALUES ({placeholders})",
                rows,
            )
        return len(rows)

    def get_feature_windows(
        self,
        session_id: str | None = None,
        limit: int = 500,
    ) -> list[BehavioralFeatureWindow]:
        query = "SELECT * FROM feature_windows"
        params: list[object] = []
        if session_id is not None:
            query += " WHERE session_id = ?"
            params.append(session_id)
        query += " ORDER BY window_start DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        result: list[BehavioralFeatureWindow] = []
        for row in rows:
            data = {key: row[key] for key in BehavioralFeatureWindow.model_fields}
            result.append(BehavioralFeatureWindow(**data))
        return result

    def insert_label(self, label: SessionLabel) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO session_labels (
                    session_id, user_id, timestamp, task_type,
                    stress_level, burnout_risk, mental_fatigue, productivity_score, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    label.session_id,
                    label.user_id,
                    label.timestamp,
                    label.task_type,
                    label.stress_level,
                    label.burnout_risk,
                    label.mental_fatigue,
                    label.productivity_score,
                    label.notes,
                ),
            )
            return int(cur.lastrowid)

    def export_labeled_dataset(
        self,
        output_path: Path,
        label_horizon_seconds: float = 300.0,
    ) -> pd.DataFrame:
        """Join feature windows to the nearest subsequent/nearby session label and write Parquet."""
        with self._connect() as conn:
            fw_df = pd.read_sql_query("SELECT * FROM feature_windows ORDER BY window_start ASC", conn)
            lbl_df = pd.read_sql_query("SELECT * FROM session_labels ORDER BY timestamp ASC", conn)

        if fw_df.empty or lbl_df.empty:
            empty_df = pd.DataFrame()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            empty_df.to_parquet(output_path, index=False)
            return empty_df

        # Match each feature window to the nearest label within the same session inside tolerance
        fw_df = fw_df.sort_values("window_end").reset_index(drop=True)
        lbl_df = lbl_df.sort_values("timestamp").reset_index(drop=True)

        merged = pd.merge_asof(
            fw_df,
            lbl_df[
                [
                    "session_id",
                    "timestamp",
                    "task_type",
                    "stress_level",
                    "burnout_risk",
                    "mental_fatigue",
                    "productivity_score",
                ]
            ].rename(columns={"timestamp": "label_timestamp"}),
            left_on="window_end",
            right_on="label_timestamp",
            by="session_id",
            direction="nearest",
            tolerance=label_horizon_seconds,
        )
        merged = merged.dropna(subset=["stress_level"]).reset_index(drop=True)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(output_path, index=False)
        return merged

    def get_dataset_stats(self) -> dict[str, int]:
        """Return summary counts of stored sessions, windows, and labels."""
        with self._connect() as conn:
            sessions = int(conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])
            windows = int(conn.execute("SELECT COUNT(*) FROM feature_windows").fetchone()[0])
            labels = int(conn.execute("SELECT COUNT(*) FROM session_labels").fetchone()[0])
            labeled_sessions = int(
                conn.execute("SELECT COUNT(DISTINCT session_id) FROM session_labels").fetchone()[0]
            )
        return {
            "total_sessions": sessions,
            "total_windows": windows,
            "total_labels": labels,
            "labeled_sessions": labeled_sessions,
        }

