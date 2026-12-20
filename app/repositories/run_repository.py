"""Runs, kept in memory (lost when the server restarts)."""

from datetime import UTC, datetime
from typing import Any

from app.models import RunRecord, RunStatus


class RunRepository:
    def __init__(self) -> None:
        self._runs: dict[str, RunRecord] = {}
        # (api key, Idempotency-Key header) -> (request fingerprint, run id)
        self._idempotency: dict[tuple[str, str], tuple[str, str]] = {}

    def find_idempotent(self, scope: tuple[str, str]) -> tuple[str, str] | None:
        return self._idempotency.get(scope)

    def remember_idempotent(self, scope: tuple[str, str], fingerprint: str, run_id: str) -> None:
        self._idempotency[scope] = (fingerprint, run_id)

    async def create(self, resume_id: str) -> RunRecord:
        run = RunRecord(resume_id=resume_id)
        self._runs[run.id] = run
        return run

    async def get(self, run_id: str) -> RunRecord | None:
        return self._runs.get(run_id)

    async def update(self, run_id: str, **fields: Any) -> None:
        run = self._runs[run_id]
        self._runs[run_id] = run.model_copy(update={**fields, "updated_at": datetime.now(UTC)})

    async def claim_for_answers(self, run_id: str) -> bool:
        """Move awaiting_input -> running. Only the first caller wins, so a double answer can be
        rejected. Safe because there is no `await` between the check and the write."""
        run = self._runs.get(run_id)
        if run is None or run.status != RunStatus.awaiting_input:
            return False
        self._runs[run_id] = run.model_copy(
            update={"status": RunStatus.running, "updated_at": datetime.now(UTC)}
        )
        return True

    async def claim_for_retry(self, run_id: str) -> bool:
        """Move failed -> running (first caller wins, as in claim_for_answers)."""
        run = self._runs.get(run_id)
        if run is None or run.status != RunStatus.failed:
            return False
        self._runs[run_id] = run.model_copy(
            update={"status": RunStatus.running, "error": None, "updated_at": datetime.now(UTC)}
        )
        return True
