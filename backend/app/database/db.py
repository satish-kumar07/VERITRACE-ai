"""SQLite database layer using aiosqlite."""
import json
import os
from datetime import datetime
from typing import List, Optional

import aiosqlite

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.models import (
    AtomicClaim,
    ClaimVerification,
    InvestigationResult,
    InvestigationStatus,
    Verdict,
)

logger = get_logger(__name__)

_db_path: str = ""


def _get_db_path() -> str:
    global _db_path
    if not _db_path:
        _db_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            settings.DATABASE_PATH,
        )
    return _db_path


async def init_db():
    """Create the investigations table if it doesn't exist."""
    db_path = _get_db_path()
    logger.info(f"Initializing database at {db_path}")
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS investigations (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'PENDING',
                input_type TEXT NOT NULL DEFAULT '',
                original_input TEXT NOT NULL DEFAULT '',
                claims_json TEXT DEFAULT '[]',
                verifications_json TEXT DEFAULT '[]',
                overall_verdict TEXT,
                overall_confidence REAL DEFAULT 0.0,
                report_text TEXT DEFAULT '',
                source_urls_json TEXT DEFAULT '[]',
                created_at TEXT NOT NULL,
                completed_at TEXT,
                error_message TEXT,
                progress REAL DEFAULT 0.0,
                progress_message TEXT DEFAULT ''
            )
            """
        )
        await db.commit()
    logger.info("Database initialized")


async def save_investigation(result: InvestigationResult):
    """Save or update an investigation result."""
    db_path = _get_db_path()
    async with aiosqlite.connect(db_path) as db:
        claims_json = json.dumps([c.model_dump(mode="json") for c in result.claims])
        verifications_json = json.dumps(
            [v.model_dump(mode="json") for v in result.verifications]
        )
        source_urls_json = json.dumps(result.source_urls)

        await db.execute(
            """
            INSERT INTO investigations
                (id, status, input_type, original_input, claims_json,
                 verifications_json, overall_verdict, overall_confidence,
                 report_text, source_urls_json, created_at, completed_at,
                 error_message, progress, progress_message)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status=excluded.status,
                claims_json=excluded.claims_json,
                verifications_json=excluded.verifications_json,
                overall_verdict=excluded.overall_verdict,
                overall_confidence=excluded.overall_confidence,
                report_text=excluded.report_text,
                source_urls_json=excluded.source_urls_json,
                completed_at=excluded.completed_at,
                error_message=excluded.error_message,
                progress=excluded.progress,
                progress_message=excluded.progress_message
            """,
            (
                result.investigation_id,
                result.status.value,
                result.input_type,
                result.original_input,
                claims_json,
                verifications_json,
                result.overall_verdict.value if result.overall_verdict else None,
                result.overall_confidence,
                result.report_text,
                source_urls_json,
                result.created_at.isoformat(),
                result.completed_at.isoformat() if result.completed_at else None,
                result.error_message,
                result.progress,
                result.progress_message,
            ),
        )
        await db.commit()


async def get_investigation(investigation_id: str) -> Optional[InvestigationResult]:
    """Retrieve an investigation by ID."""
    db_path = _get_db_path()
    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM investigations WHERE id = ?", (investigation_id,)
        ) as cursor:
            row = await cursor.fetchone()
            if not row:
                return None
            return _row_to_result(row)


async def list_investigations(limit: int = 50, offset: int = 0) -> List[InvestigationResult]:
    """List investigations, most recent first."""
    db_path = _get_db_path()
    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM investigations ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ) as cursor:
            rows = await cursor.fetchall()
            return [_row_to_result(r) for r in rows]


async def update_investigation_status(
    investigation_id: str,
    status: str,
    progress: float = 0.0,
    progress_message: str = "",
    error: Optional[str] = None,
):
    """Update just the status/progress fields."""
    db_path = _get_db_path()
    async with aiosqlite.connect(db_path) as db:
        # Ensure row exists first
        async with db.execute(
            "SELECT id FROM investigations WHERE id = ?", (investigation_id,)
        ) as cursor:
            if not await cursor.fetchone():
                # Create a placeholder row
                await db.execute(
                    """
                    INSERT INTO investigations (id, status, created_at, progress, progress_message, error_message)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        investigation_id,
                        status,
                        datetime.utcnow().isoformat(),
                        progress,
                        progress_message,
                        error,
                    ),
                )
            else:
                params = [status, progress, progress_message]
                sql = "UPDATE investigations SET status=?, progress=?, progress_message=?"
                if error is not None:
                    sql += ", error_message=?"
                    params.append(error)
                sql += " WHERE id=?"
                params.append(investigation_id)
                await db.execute(sql, params)
        await db.commit()


def _row_to_result(row) -> InvestigationResult:
    """Convert a database row to an InvestigationResult."""
    try:
        claims = [AtomicClaim(**c) for c in json.loads(row["claims_json"] or "[]")]
    except Exception:
        claims = []

    try:
        verifications = [
            ClaimVerification(**v) for v in json.loads(row["verifications_json"] or "[]")
        ]
    except Exception:
        verifications = []

    try:
        source_urls = json.loads(row["source_urls_json"] or "[]")
    except Exception:
        source_urls = []

    overall_verdict = None
    if row["overall_verdict"]:
        try:
            overall_verdict = Verdict(row["overall_verdict"])
        except ValueError:
            pass

    return InvestigationResult(
        investigation_id=row["id"],
        status=InvestigationStatus(row["status"]),
        original_input=row["original_input"] or "",
        input_type=row["input_type"] or "",
        claims=claims,
        verifications=verifications,
        overall_verdict=overall_verdict,
        overall_confidence=row["overall_confidence"] or 0.0,
        report_text=row["report_text"] or "",
        source_urls=source_urls,
        created_at=datetime.fromisoformat(row["created_at"]) if row["created_at"] else datetime.utcnow(),
        completed_at=datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None,
        error_message=row["error_message"],
        progress=row["progress"] or 0.0,
        progress_message=row["progress_message"] or "",
    )
