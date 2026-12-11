"""Human-in-the-loop (HITL) approval policy and async resolution broker."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable

from pydantic import BaseModel

from forge_agent.core.models import ApprovalDecision, ApprovalRequest
from forge_agent.sandbox.guardrails import PatchAssessment


class ApprovalPolicy(BaseModel):
    """Policy determining when an agent patch requires human sign-off."""

    require_hitl: bool = False
    line_threshold: int = 40
    risk_threshold: float = 0.65

    def requires_approval(self, assessment: PatchAssessment) -> tuple[bool, str]:
        """Return whether approval is required and why."""
        if not self.require_hitl:
            return False, ""
        if assessment.lines_changed >= self.line_threshold:
            return (
                True,
                f"Patch modifies {assessment.lines_changed} lines (>= {self.line_threshold})",
            )
        if assessment.risk_score >= self.risk_threshold:
            return (
                True,
                f"Patch risk score {assessment.risk_score:.2f} >= {self.risk_threshold:.2f} "
                f"({', '.join(assessment.risk_reasons) or 'heuristic'})",
            )
        return False, ""


class ApprovalBroker:
    """Coordinates async HITL approvals across API, CLI, and automated tests."""

    def __init__(
        self,
        policy: ApprovalPolicy | None = None,
        on_request: Callable[[ApprovalRequest], Awaitable[None]] | None = None,
        auto_handler: Callable[[ApprovalRequest], Awaitable[ApprovalDecision]] | None = None,
    ) -> None:
        self.policy = policy or ApprovalPolicy()
        self.on_request = on_request
        self.auto_handler = auto_handler
        self._pending: dict[str, ApprovalRequest] = {}
        self._waiters: dict[str, asyncio.Future[ApprovalDecision]] = {}

    def list_pending(self) -> list[ApprovalRequest]:
        """Return currently waiting HITL approval requests."""
        return list(self._pending.values())

    async def request_approval(
        self,
        run_id: str,
        assessment: PatchAssessment,
        reason: str,
        timeout_sec: float = 300.0,
    ) -> ApprovalDecision:
        """Pause execution until an operator (or configured handler) approves or rejects."""
        req = ApprovalRequest(
            request_id=f"apr_{uuid.uuid4().hex[:10]}",
            run_id=run_id,
            action_type="apply_patch",
            summary=f"Apply patch to {assessment.path} ({assessment.lines_changed} lines)",
            reason=reason,
            diff_preview=assessment.unified_diff[:3000],
            risk_score=assessment.risk_score,
        )
        if self.auto_handler is not None:
            return await self.auto_handler(req)

        loop = asyncio.get_running_loop()
        future: asyncio.Future[ApprovalDecision] = loop.create_future()
        self._pending[req.request_id] = req
        self._waiters[req.request_id] = future

        if self.on_request is not None:
            await self.on_request(req)

        try:
            return await asyncio.wait_for(future, timeout=timeout_sec)
        except TimeoutError:
            return ApprovalDecision(
                request_id=req.request_id,
                approved=False,
                reviewer="timeout",
                comment=f"HITL approval timed out after {timeout_sec}s",
            )
        finally:
            self._pending.pop(req.request_id, None)
            self._waiters.pop(req.request_id, None)

    def submit_decision(
        self,
        request_id: str,
        approved: bool,
        reviewer: str = "operator",
        comment: str = "",
    ) -> ApprovalDecision:
        """Resolve a pending HITL request from the API or UI."""
        waiter = self._waiters.get(request_id)
        if waiter is None or waiter.done():
            raise KeyError(f"No pending approval request with id {request_id!r}")
        decision = ApprovalDecision(
            request_id=request_id,
            approved=approved,
            reviewer=reviewer,
            comment=comment,
        )
        waiter.set_result(decision)
        return decision
