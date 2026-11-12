from __future__ import annotations

import logging
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Iterator
from typing import Literal

from backend.app.models.prediction import (
    HistoryListResponse,
    HistoryRecord,
    PredictionResponse,
)

logger = logging.getLogger(__name__)
_EXPLANATION_NAME = re.compile(r"^[0-9a-f]{32}_gradcam\.jpg$")
_PREDICTIONS_SUBDIR = "predictions"


class HistoryRecordNotFoundError(Exception):
    pass


class HistoryService:
    def __init__(self, database_path: Path, predictions_dir: Path) -> None:
        self.database_path = database_path.resolve()
        self.predictions_dir = predictions_dir.resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.predictions_dir.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    prediction TEXT NOT NULL CHECK (prediction IN ('REAL', 'FAKE')),
                    real_probability REAL NOT NULL CHECK (real_probability BETWEEN 0 AND 1),
                    fake_probability REAL NOT NULL CHECK (fake_probability BETWEEN 0 AND 1),
                    model_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    decision_threshold REAL NOT NULL CHECK (decision_threshold BETWEEN 0 AND 1),
                    processing_time_ms REAL NOT NULL CHECK (processing_time_ms >= 0),
                    analyzed_at TEXT NOT NULL,
                    explanation_ref TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_prediction_history_date "
                "ON prediction_history(analyzed_at)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_prediction_history_model "
                "ON prediction_history(model_id)"
            )

    def create(
        self,
        response: PredictionResponse,
        original_filename: str | None,
    ) -> HistoryRecord:
        filename = self._safe_original_filename(original_filename)
        analyzed_at = datetime.now(timezone.utc).isoformat()
        explanation_ref = self._explanation_ref(response.explanation_url)
        record_id = str(uuid.uuid4())
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO prediction_history (
                    id, filename, prediction, real_probability, fake_probability,
                    model_id, model_name, decision_threshold, processing_time_ms,
                    analyzed_at, explanation_ref
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    filename,
                    response.prediction,
                    response.probabilities.real,
                    response.probabilities.fake,
                    response.model_id,
                    response.model_name,
                    response.decision_threshold,
                    response.processing_time_ms,
                    analyzed_at,
                    explanation_ref,
                ),
            )
            row = connection.execute(
                "SELECT * FROM prediction_history WHERE id = ?", (record_id,)
            ).fetchone()
        if row is None:
            raise RuntimeError("The prediction history record was not persisted.")
        return self._to_record(row)

    def list(
        self,
        *,
        search: str | None = None,
        prediction: Literal["REAL", "FAKE"] | None = None,
        model_id: Literal["model_a", "model_b"] | None = None,
        sort: Literal["newest", "oldest"] = "newest",
        limit: int = 20,
        offset: int = 0,
    ) -> HistoryListResponse:
        conditions: list[str] = []
        parameters: list[object] = []
        if search:
            escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            conditions.append("filename LIKE ? ESCAPE '\\'")
            parameters.append(f"%{escaped}%")
        if prediction is not None:
            conditions.append("prediction = ?")
            parameters.append(prediction)
        if model_id is not None:
            conditions.append("model_id = ?")
            parameters.append(model_id)
        where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        order = "ASC" if sort == "oldest" else "DESC"
        with self._connection() as connection:
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) FROM prediction_history{where}", parameters
                ).fetchone()[0]
            )
            rows = connection.execute(
                f"""
                SELECT * FROM prediction_history{where}
                ORDER BY analyzed_at {order}, id {order}
                LIMIT ? OFFSET ?
                """,
                [*parameters, limit, offset],
            ).fetchall()
        return HistoryListResponse(
            items=[self._to_record(row) for row in rows],
            total=total,
            limit=limit,
            offset=offset,
        )

    def get(self, record_id: str) -> HistoryRecord:
        normalized_id = self._validate_id(record_id)
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM prediction_history WHERE id = ?", (normalized_id,)
            ).fetchone()
        if row is None:
            raise HistoryRecordNotFoundError(record_id)
        return self._to_record(row)

    def delete(self, record_id: str) -> None:
        normalized_id = self._validate_id(record_id)
        with self._connection() as connection:
            row = connection.execute(
                "SELECT explanation_ref FROM prediction_history WHERE id = ?",
                (normalized_id,),
            ).fetchone()
            if row is None:
                raise HistoryRecordNotFoundError(record_id)
            connection.execute(
                "DELETE FROM prediction_history WHERE id = ?", (normalized_id,)
            )
        self._remove_explanation(row["explanation_ref"])

    def clear(self) -> int:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT explanation_ref FROM prediction_history"
            ).fetchall()
            connection.execute("DELETE FROM prediction_history")
        for row in rows:
            self._remove_explanation(row["explanation_ref"])
        return len(rows)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _validate_id(record_id: str) -> str:
        try:
            return str(uuid.UUID(record_id))
        except (ValueError, AttributeError) as exc:
            raise HistoryRecordNotFoundError(record_id) from exc

    @staticmethod
    def _safe_original_filename(filename: str | None) -> str:
        if not filename:
            return "uploaded-image"
        normalized = filename.replace("\\", "/").split("/")[-1]
        normalized = "".join(
            character
            for character in normalized
            if character >= " " and character not in '<>:"|?*'
        ).strip()
        return normalized[:255] or "uploaded-image"

    @staticmethod
    def _explanation_ref(explanation_url: str | None) -> str | None:
        if not explanation_url:
            return None
        prefix = f"/results/{_PREDICTIONS_SUBDIR}/"
        if not explanation_url.startswith(prefix):
            return None
        filename = explanation_url[len(prefix) :]
        if not _EXPLANATION_NAME.fullmatch(filename):
            return None
        return f"{_PREDICTIONS_SUBDIR}/{filename}"

    def _explanation_path(self, explanation_ref: str | None) -> Path | None:
        if not explanation_ref or not explanation_ref.startswith(
            f"{_PREDICTIONS_SUBDIR}/"
        ):
            return None
        filename = explanation_ref[len(_PREDICTIONS_SUBDIR) + 1 :]
        if not _EXPLANATION_NAME.fullmatch(filename):
            return None
        path = (self.predictions_dir / filename).resolve()
        if path.parent != self.predictions_dir:
            return None
        return path

    def _remove_explanation(self, explanation_ref: str | None) -> None:
        path = self._explanation_path(explanation_ref)
        if path is None:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not remove prediction explanation file %s", path)

    def _to_record(self, row: sqlite3.Row) -> HistoryRecord:
        path = self._explanation_path(row["explanation_ref"])
        available = path is not None and path.is_file()
        return HistoryRecord(
            id=row["id"],
            filename=row["filename"],
            prediction=row["prediction"],
            confidence=max(row["real_probability"], row["fake_probability"]),
            probabilities={
                "real": row["real_probability"],
                "fake": row["fake_probability"],
            },
            model_id=row["model_id"],
            model_name=row["model_name"],
            decision_threshold=row["decision_threshold"],
            processing_time_ms=row["processing_time_ms"],
            analyzed_at=row["analyzed_at"],
            explanation_url=(
                f"/results/{row['explanation_ref']}" if available else None
            ),
            explanation_available=available,
        )
