"""End-to-end integration test verifying the full investigation pipeline."""
import asyncio
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.database.db import init_db, get_investigation
from app.orchestration.pipeline import run_investigation
from app.schemas.models import InvestigationStatus, Verdict


def test_full_pipeline_claim():
    async def _runner():
        # 1. Initialize SQLite database
        await init_db()

        # 2. Run investigation with a test claim
        inv_id = "test_inv_01"
        claim = "The Moon is Earth's only natural satellite."

        state = await run_investigation(
            investigation_id=inv_id,
            input_claim=claim,
        )

        # 3. Assert pipeline completion and data integrity
        assert state.status == InvestigationStatus.COMPLETED
        assert len(state.claims) >= 1
        assert state.claims[0].text is not None
        assert len(state.verifications) >= 1
        assert state.overall_verdict is not None
        assert state.progress == 1.0

        # 4. Check persistence in SQLite
        saved = await get_investigation(inv_id)
        assert saved is not None
        assert saved.investigation_id == inv_id
        assert saved.status == InvestigationStatus.COMPLETED
        assert len(saved.claims) >= 1
        assert saved.report_text != ""

    asyncio.run(_runner())
