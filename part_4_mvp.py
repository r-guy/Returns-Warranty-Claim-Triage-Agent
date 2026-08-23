"""
Part 4 — MVP: Returns & Warranty Claim Triage

This takes the Part 3 POC loop further using the masterclass-style
loop-engineering pattern.

MVP additions are explicitly marked throughout with:
    "Only applicable for MVP, not POC"

MVP requirements implemented:
- shared ClaimState
- deterministic hard guardrails
- visible reasoning trace
- all 8 sample claims processed end-to-end

Core flow:
    Claim
      -> Policy Retrieval
      -> Decision Agent (via OpenRouter)
      -> Deterministic Guardrails
      -> Final Decision
          -> APPROVE -> backend action
          -> DENY    -> record
          -> ESCALATE -> human review

Run:
    pip install -r part_4_requirements.txt
    export OPENROUTER_API_KEY="..."
    python part_4_mvp.py

Optional:
    export OPENROUTER_MODEL="openrouter/free"
"""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
POLICY_FILE = BASE_DIR / "return_policy_kb.json"
CLAIMS_FILE = BASE_DIR / "sample_claims.json"

HIGH_VALUE_THRESHOLD_USD = 150
REPEAT_CLAIM_THRESHOLD = 3
LOW_CONFIDENCE_THRESHOLD = 0.70


# ===========================================================================
# Only applicable for MVP, not POC
# Shared state object
# ===========================================================================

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

    # Only applicable for MVP, not POC
    reasoning_trace: list[str] = field(default_factory=list)

    def trace(self, message: str) -> None:
        self.reasoning_trace.append(message)


class Decision(BaseModel):
    decision: str = Field(
        description="Exactly one of: approve, deny, escalate"
    )
    reason: str = Field(
        description="Short policy-grounded explanation"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model confidence from 0 to 1"
    )


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def retrieve_policies(
    claim: ClaimState,
    policies: list[dict[str, Any]],
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Simple lexical retrieval; same core idea as the Part 3 POC."""

    query = " ".join(
        [
            claim.claim_text,
            f"value {claim.item_value_usd} dollars",
            f"{claim.days_since_delivery} days delivery",
            f"{claim.prior_claims_90d} prior claims",
        ]
    )

    query_tokens = tokenize(query)
    scored: list[tuple[float, dict[str, Any]]] = []

    for policy in policies:
        title_tokens = tokenize(policy["title"])
        category_tokens = tokenize(policy["category"])
        policy_tokens = tokenize(policy["policy_text"])

        score = (
            3 * len(query_tokens & title_tokens)
            + 1.5 * len(query_tokens & category_tokens)
            + len(query_tokens & policy_tokens)
        )

        scored.append((score, policy))

    scored.sort(key=lambda item: item[0], reverse=True)

    return [
        policy
        for score, policy in scored[:top_k]
        if score > 0
    ]


SYSTEM_PROMPT = """
You are a returns and warranty claim decision agent for Northwind Outdoor Gear.

Classify the claim as exactly one of:
- approve
- deny
- escalate

Use ONLY:
1. The structured claim fields.
2. The claim text.
3. The retrieved policy articles.

Do not use general knowledge or invent company policy.

If the policy clearly establishes eligibility, choose approve.
If the policy clearly establishes ineligibility, choose deny.
If the policy requires human review, choose escalate.
If the information is insufficient or genuinely ambiguous, choose escalate.

Return ONLY valid JSON:
{
  "decision": "approve" | "deny" | "escalate",
  "reason": "short policy-grounded explanation",
  "confidence": 0.0
}

Confidence must be a number between 0.0 and 1.0.
Do not use 0.0 unless confidence is genuinely extremely low.
Do not use confidence to override an explicit policy requirement.
Do not return markdown or text outside the JSON.
"""


def run_decision_agent(
    client: OpenAI,
    state: ClaimState,
) -> Decision:

    policy_context = "\n\n".join(
        [
            (
                f"POLICY ID: {policy['id']}\n"
                f"TITLE: {policy['title']}\n"
                f"CATEGORY: {policy['category']}\n"
                f"POLICY TEXT: {policy['policy_text']}\n"
                f"CONFIDENCE TAG: {policy['confidence_tag']}"
            )
            for policy in state.retrieved_policies
        ]
    )

    claim_context = (
        f"CLAIM ID: {state.claim_id}\n"
        f"ITEM VALUE: ${state.item_value_usd}\n"
        f"DAYS SINCE DELIVERY: {state.days_since_delivery}\n"
        f"PRIOR CLAIMS IN 90 DAYS: {state.prior_claims_90d}\n"
        f"CLAIM TEXT: {state.claim_text}"
    )

    response = client.chat.completions.create(
        model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    "CUSTOMER CLAIM\n"
                    f"{claim_context}\n\n"
                    "RETRIEVED POLICY ARTICLES\n"
                    f"{policy_context}"
                ),
            },
        ],
    )

    if not response.choices:
        raise RuntimeError(
            f"No choices returned by model for {state.claim_id}.\n"
            f"Response: {response}"
        )

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError(
            f"Empty model response for {state.claim_id}.\n"
            f"Response: {response}"
        )

    content = content.strip()

    if content.startswith("```"):
        content = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            content,
            flags=re.IGNORECASE,
        ).strip()

    try:
        return Decision.model_validate(json.loads(content))
    except Exception as exc:
        raise RuntimeError(
            f"Could not parse model response for {state.claim_id}.\n"
            f"Raw response:\n{content}"
        ) from exc


# ===========================================================================
# Only applicable for MVP, not POC
# Deterministic guardrails
# ===========================================================================

def apply_guardrails(state: ClaimState) -> None:
    """
    Hard business rules live in code.

    The LLM cannot override these conditions.
    """

    state.guardrail_flags.clear()

    # High-value policy: $150 or more requires manual review.
    if state.item_value_usd >= HIGH_VALUE_THRESHOLD_USD:
        state.guardrail_flags.append(
            f"high_value_claim: "
            f"${state.item_value_usd:.2f} >= "
            f"${HIGH_VALUE_THRESHOLD_USD}"
        )

    # Repeat-claim policy: more than 3 claims in 90 days.
    if state.prior_claims_90d > REPEAT_CLAIM_THRESHOLD:
        state.guardrail_flags.append(
            f"repeat_claim_pattern: "
            f"{state.prior_claims_90d} prior claims > "
            f"{REPEAT_CLAIM_THRESHOLD} in 90 days"
        )

    # Low-confidence recommendation requires human review.
    if (
        state.llm_confidence is not None
        and state.llm_confidence < LOW_CONFIDENCE_THRESHOLD
    ):
        state.guardrail_flags.append(
            f"low_llm_confidence: "
            f"{state.llm_confidence:.2f} < "
            f"{LOW_CONFIDENCE_THRESHOLD:.2f}"
        )

    # IMPORTANT:
    # We intentionally do NOT escalate merely because a retrieved policy has
    # confidence_tag == "escalate_required".
    #
    # The tag is policy metadata. The actual policy condition must apply.
    # For pol-004, that condition is item value >= $150.
    #
    # The supplied claims JSON also has no explicit photo/evidence field, so
    # we do not invent a missing-evidence guardrail.


# ===========================================================================
# Only applicable for MVP, not POC
# Final decision enforcement
# ===========================================================================

def resolve_final_decision(state: ClaimState) -> None:

    if state.llm_decision not in {
        "approve",
        "deny",
        "escalate",
    }:
        raise ValueError(
            f"Invalid LLM decision: {state.llm_decision}"
        )

    # Hard guardrails always override an approval.
    if state.guardrail_flags:
        state.final_decision = "escalate"
    else:
        state.final_decision = state.llm_decision


# ===========================================================================
# Only applicable for MVP, not POC
# Backend action
# ===========================================================================

def execute_backend_action(state: ClaimState) -> None:
    """
    Simulated backend action.

    The assignment does not provide a real Northwind API, so this records the
    backend operation that would be executed.
    """

    if state.final_decision != "approve":
        state.backend_action = "not_executed"
        return

    state.backend_action = "return_resolution_created"

    state.trace(
        "Backend action: return/warranty resolution created."
    )


# ===========================================================================
# Only applicable for MVP, not POC
# Human escalation
# ===========================================================================

def escalate_to_human(state: ClaimState) -> None:

    if state.final_decision != "escalate":
        return

    state.backend_action = "not_executed"

    state.trace(
        "Human review required. Reviewer receives claim, retrieved "
        "policies, LLM decision, confidence, guardrail flags, and trace."
    )


# ===========================================================================
# Only applicable for MVP, not POC
# Orchestration + trace
# ===========================================================================

def process_claim(
    client: OpenAI,
    claim_data: dict[str, Any],
    policies: list[dict[str, Any]],
) -> ClaimState:

    state = ClaimState(
        claim_id=claim_data["id"],
        customer_id=claim_data["customer_id"],
        claim_text=claim_data["claim_text"],
        item_value_usd=claim_data["item_value_usd"],
        days_since_delivery=claim_data["days_since_delivery"],
        prior_claims_90d=claim_data["prior_claims_90d"],
    )

    state.trace("Claim received.")

    # RAG
    state.status = "retrieving_policy"

    state.retrieved_policies = retrieve_policies(
        state,
        policies,
        top_k=4,
    )

    if state.retrieved_policies:
        names = ", ".join(
            f"{p['id']} ({p['title']})"
            for p in state.retrieved_policies
        )
        state.trace(f"Retrieved policies: {names}.")
    else:
        state.trace("No relevant policy retrieved.")

        # Only applicable for MVP, not POC
        state.guardrail_flags.append("no_relevant_policy")
        state.llm_decision = "escalate"
        state.llm_reason = "No relevant policy was retrieved."
        state.llm_confidence = 0.0
        state.final_decision = "escalate"
        state.status = "escalated"
        escalate_to_human(state)
        return state

    # Decision Agent
    state.status = "decision"

    decision = run_decision_agent(client, state)

    state.llm_decision = decision.decision.lower().strip()
    state.llm_reason = decision.reason
    state.llm_confidence = decision.confidence

    state.trace(
        f"LLM recommendation: "
        f"{state.llm_decision.upper()} "
        f"(confidence={state.llm_confidence:.2f})."
    )
    state.trace(f"LLM reason: {state.llm_reason}")

    # Only applicable for MVP, not POC
    # Deterministic guardrails
    state.status = "guardrail_check"

    apply_guardrails(state)

    if state.guardrail_flags:
        for flag in state.guardrail_flags:
            state.trace(f"Guardrail triggered: {flag}.")
    else:
        state.trace("No hard guardrails triggered.")

    # Only applicable for MVP, not POC
    # Final decision
    resolve_final_decision(state)

    if state.final_decision != state.llm_decision:
        state.trace(
            f"Final decision overridden by guardrail: "
            f"{state.llm_decision.upper()} -> "
            f"{state.final_decision.upper()}."
        )
    else:
        state.trace(
            f"Final decision accepted: "
            f"{state.final_decision.upper()}."
        )

    # Only applicable for MVP, not POC
    if state.final_decision == "approve":
        state.status = "approved"
        execute_backend_action(state)

    elif state.final_decision == "deny":
        state.status = "denied"
        state.backend_action = "not_required"
        state.trace("No backend action required for denial.")

    else:
        state.status = "escalated"
        escalate_to_human(state)

    return state


# ===========================================================================
# Only applicable for MVP, not POC
# Visible output / trace
# ===========================================================================

def print_claim_result(state: ClaimState) -> None:

    print("\n" + "=" * 80)
    print(f"CLAIM: {state.claim_id}")
    print(f"CUSTOMER: {state.customer_id}")
    print(f"TEXT: {state.claim_text}")
    print(f"ITEM VALUE(USD): {state.item_value_usd}")
    print(f"DAYS SINCE DELIVERY: {state.days_since_delivery}")
    print(f"PRIOR CLAIMS IN 90 DAYS: {state.prior_claims_90d}")

    print("\nRETRIEVED POLICIES:")
    for policy in state.retrieved_policies:
        print(
            f"  - {policy['id']}: "
            f"{policy['title']}"
        )

    print("\nLLM DECISION:")
    print(f"  Decision:   {state.llm_decision.upper()}")
    print(f"  Confidence: {state.llm_confidence:.2f}")
    print(f"  Reason:     {state.llm_reason}")

    print("\nGUARDRAILS:")
    if state.guardrail_flags:
        for flag in state.guardrail_flags:
            print(f"  - {flag}")
    else:
        print("  - None")

    print("\nFINAL DECISION:")
    print(f"  {state.final_decision.upper()}")

    print("\nSTATUS:")
    print(f"  {state.status}")

    print("\nBACKEND ACTION:")
    print(f"  {state.backend_action}")

    print("\nREASONING TRACE:")
    for index, entry in enumerate(
        state.reasoning_trace,
        start=1,
    ):
        print(f"  {index}. {entry}")


def main() -> None:

    if not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set."
        )

    policies = load_json(POLICY_FILE)
    claims = load_json(CLAIMS_FILE)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )

    print("=" * 80)
    print("PART 4 — NORTHWIND RETURNS & WARRANTY TRIAGE MVP")
    print("=" * 80)
    print(f"Processing {len(claims)} claims...")

    results: list[ClaimState] = []

    for claim in claims:
        state = process_claim(
            client=client,
            claim_data=claim,
            policies=policies,
        )

        results.append(state)
        print_claim_result(state)

    # Only applicable for MVP, not POC
    print("\n" + "=" * 80)
    print("MVP SUMMARY")
    print("=" * 80)

    counts = {
        "approve": 0,
        "deny": 0,
        "escalate": 0,
    }

    for state in results:
        counts[state.final_decision] += 1

    print(f"  Auto-approved: {counts['approve']}")
    print(f"  Denied:        {counts['deny']}")
    print(f"  Escalated:     {counts['escalate']}")

    print("\nCLAIM OUTCOMES:")
    for state in results:
        print(
            f"  {state.claim_id}: "
            f"{state.final_decision.upper()} "
            f"(LLM={state.llm_decision.upper()}, "
            f"guardrails={len(state.guardrail_flags)})"
        )


if __name__ == "__main__":
    main()