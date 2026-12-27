from __future__ import annotations

import logging
import json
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
    VideoPredictionResponse,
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
            existing_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(prediction_history)"
                ).fetchall()
            }
            for column_sql in (
                "ALTER TABLE prediction_history ADD COLUMN media_type TEXT NOT NULL DEFAULT 'image'",
                "ALTER TABLE prediction_history ADD COLUMN frames_analyzed INTEGER",
                "ALTER TABLE prediction_history ADD COLUMN duration_seconds REAL",
                "ALTER TABLE prediction_history ADD COLUMN frame_interval_seconds REAL",
                "ALTER TABLE prediction_history ADD COLUMN aggregation_method TEXT",
                "ALTER TABLE prediction_history ADD COLUMN explanation_refs TEXT",
            ):
                column_name = column_sql.split(" ADD COLUMN ", 1)[1].split(" ", 1)[0]
                if column_name not in existing_columns:
                    connection.execute(column_sql)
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
        response: PredictionResponse | VideoPredictionResponse,
        original_filename: str | None,
        *,
        media_type: Literal["image", "video"] = "image",
        frames_analyzed: int | None = None,
        duration_seconds: float | None = None,
        frame_interval_seconds: float | None = None,
        aggregation_method: str | None = None,
    ) -> HistoryRecord:
        filename = self._safe_original_filename(original_filename)
        analyzed_at = datetime.now(timezone.utc).isoformat()
        explanation_ref = self._explanation_ref(response.explanation_url)
        record_id = str(uuid.uuid4())
        explanation_refs = self._response_explanation_refs(response)
        explanation_refs_json = json.dumps(explanation_refs) if explanation_refs else None
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO prediction_history (
                    id, filename, prediction, real_probability, fake_probability,
                    model_id, model_name, decision_threshold, processing_time_ms,
                    analyzed_at, explanation_ref, media_type, frames_analyzed,
                    duration_seconds, frame_interval_seconds, aggregation_method,
                    explanation_refs
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    media_type,
                    frames_analyzed,
                    duration_seconds,
                    frame_interval_seconds,
                    aggregation_method,
                    explanation_refs_json,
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
                "SELECT explanation_ref, explanation_refs "
                "FROM prediction_history WHERE id = ?",
                (normalized_id,),
            ).fetchone()
            if row is None:
                raise HistoryRecordNotFoundError(record_id)
            connection.execute(
                "DELETE FROM prediction_history WHERE id = ?", (normalized_id,)
            )
        self._remove_explanations(row)

    def clear(self) -> int:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT explanation_ref, explanation_refs "
                "FROM prediction_history"
            ).fetchall()
            connection.execute("DELETE FROM prediction_history")
        for row in rows:
            self._remove_explanations(row)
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

    def _response_explanation_refs(
        self,
        response: PredictionResponse | VideoPredictionResponse,
    ) -> list[str]:
        urls = [response.explanation_url]
        gradcam_frames = getattr(response, "gradcam_frames", None)
        if isinstance(gradcam_frames, list):
            urls.extend(
                frame.explanation_url
                for frame in gradcam_frames
                if hasattr(frame, "explanation_url")
            )
        refs: list[str] = []
        for url in urls:
            ref = self._explanation_ref(url)
            if ref is not None and ref not in refs:
                refs.append(ref)
        return refs

    def _remove_explanations(self, row: sqlite3.Row) -> None:
        refs: list[str] = []
        stored_refs = row["explanation_refs"] if "explanation_refs" in row.keys() else None
        if stored_refs:
            try:
                parsed = json.loads(stored_refs)
                if isinstance(parsed, list):
                    refs.extend(
                        ref for ref in parsed if isinstance(ref, str)
                    )
            except (json.JSONDecodeError, TypeError):
                logger.exception("Could not parse stored prediction explanation references.")
        primary_ref = row["explanation_ref"]
        if primary_ref is not None and primary_ref not in refs:
            refs.append(primary_ref)
        for ref in refs:
            self._remove_explanation(ref)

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
            media_type=row["media_type"] if "media_type" in row.keys() else "image",
            frames_analyzed=row["frames_analyzed"] if "frames_analyzed" in row.keys() else None,
            duration_seconds=row["duration_seconds"] if "duration_seconds" in row.keys() else None,
            frame_interval_seconds=(
                row["frame_interval_seconds"]
                if "frame_interval_seconds" in row.keys()
                else None
            ),
            aggregation_method=(
                row["aggregation_method"]
                if "aggregation_method" in row.keys()
                else None
            ),
        )
