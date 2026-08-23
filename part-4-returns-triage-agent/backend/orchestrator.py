"""
Orchestrator - wires together RAG, decision agent, guardrails, and actions.
"""

import os
from typing import Any

from openai import OpenAI

from .models import ClaimState
from .config import (
    HIGH_VALUE_THRESHOLD_USD,
    REPEAT_CLAIM_THRESHOLD,
    LOW_CONFIDENCE_THRESHOLD,
    OPENROUTER_BASE_URL,
)
from .agents.policy_rag_agent import retrieve_policies, load_policies
from .agents.decision_agent import run_decision_agent


def apply_guardrails(state: ClaimState) -> None:
    """
    Hard business rules live in code. The LLM cannot override these.
    """
    state.guardrail_flags.clear()

    if state.item_value_usd >= HIGH_VALUE_THRESHOLD_USD:
        state.guardrail_flags.append(
            f"high_value_claim: "
            f"${state.item_value_usd:.2f} >= "
            f"${HIGH_VALUE_THRESHOLD_USD}"
        )

    if state.prior_claims_90d > REPEAT_CLAIM_THRESHOLD:
        state.guardrail_flags.append(
            f"repeat_claim_pattern: "
            f"{state.prior_claims_90d} prior claims > "
            f"{REPEAT_CLAIM_THRESHOLD} in 90 days"
        )

    if (
        state.llm_confidence is not None
        and state.llm_confidence < LOW_CONFIDENCE_THRESHOLD
    ):
        state.guardrail_flags.append(
            f"low_llm_confidence: "
            f"{state.llm_confidence:.2f} < "
            f"{LOW_CONFIDENCE_THRESHOLD:.2f}"
        )


def resolve_final_decision(state: ClaimState) -> None:
    if state.llm_decision not in {"approve", "deny", "escalate"}:
        raise ValueError(f"Invalid LLM decision: {state.llm_decision}")

    if state.guardrail_flags:
        state.final_decision = "escalate"
    else:
        state.final_decision = state.llm_decision


def execute_backend_action(state: ClaimState) -> None:
    if state.final_decision != "approve":
        state.backend_action = "not_executed"
        return

    state.backend_action = "return_resolution_created"
    state.trace("Backend action: return/warranty resolution created.")


def escalate_to_human(state: ClaimState) -> None:
    if state.final_decision != "escalate":
        return

    state.backend_action = "not_executed"
    state.trace(
        "Human review required. Reviewer receives claim, retrieved "
        "policies, LLM decision, confidence, guardrail flags, and trace."
    )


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
        state.claim_text,
        state.item_value_usd,
        state.days_since_delivery,
        state.prior_claims_90d,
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

    try:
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
    except RuntimeError as e:
        state.trace(f"LLM error: {e}")
        state.guardrail_flags.append("llm_parsing_failed")
        state.llm_decision = "escalate"
        state.llm_reason = "Model response could not be parsed."
        state.llm_confidence = 0.0
        state.final_decision = "escalate"
        state.status = "escalated"
        escalate_to_human(state)
        return state

    # Deterministic guardrails
    state.status = "guardrail_check"

    apply_guardrails(state)

    if state.guardrail_flags:
        for flag in state.guardrail_flags:
            state.trace(f"Guardrail triggered: {flag}.")
    else:
        state.trace("No hard guardrails triggered.")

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
        print(f"  - {policy['id']}: {policy['title']}")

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
    for index, entry in enumerate(state.reasoning_trace, start=1):
        print(f"  {index}. {entry}")


def main() -> None:
    if not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is not set.")

    policies = load_policies()

    import json
    from pathlib import Path
    claims_file = Path(__file__).parent.parent / "data" / "sample_claims.json"
    with open(claims_file, "r", encoding="utf-8") as f:
        claims = json.load(f)

    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )

    print("=" * 80)
    print("RETURNS & WARRANTY TRIAGE — MVP")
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

    print("\n" + "=" * 80)
    print("MVP SUMMARY")
    print("=" * 80)

    counts = {"approve": 0, "deny": 0, "escalate": 0}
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