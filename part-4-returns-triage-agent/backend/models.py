"""
Shared data models for the MVP.
"""

from dataclasses import dataclass, field
from typing import Any
from pydantic import BaseModel, Field


@dataclass
class ClaimState:
    claim_id: str
    customer_id: str
    claim_text: str

    item_value_usd: float
    days_since_delivery: int
    prior_claims_90d: int

    retrieved_policies: list[dict[str, Any]] = field(default_factory=list)

    llm_decision: str | None = None
    llm_reason: str | None = None
    llm_confidence: float | None = None

    guardrail_flags: list[str] = field(default_factory=list)

    final_decision: str | None = None
    backend_action: str | None = None

    status: str = "received"
    reasoning_trace: list[str] = field(default_factory=list)

    def trace(self, message: str) -> None:
        self.reasoning_trace.append(message)


class Decision(BaseModel):
    decision: str = Field(description="Exactly one of: approve, deny, escalate")
    reason: str = Field(description="Short policy-grounded explanation")
    confidence: float = Field(ge=0.0, le=1.0, description="Model confidence from 0 to 1")