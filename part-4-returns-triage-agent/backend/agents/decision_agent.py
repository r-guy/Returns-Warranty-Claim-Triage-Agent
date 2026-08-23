"""
Decision agent - calls OpenRouter LLM for claim classification.
"""

import json
import re
import time
from typing import Any

from openai import OpenAI

from ..models import ClaimState, Decision
from ..config import DEFAULT_MODEL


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


MAX_RETRIES = 2
RETRY_DELAY_SECONDS = 1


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

    last_error = None

    for attempt in range(MAX_RETRIES + 1):
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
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
            last_error = f"No choices returned by model for {state.claim_id}.\nResponse: {response}"
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            raise RuntimeError(last_error)

        content = response.choices[0].message.content

        if not content:
            last_error = f"Empty model response for {state.claim_id}.\nResponse: {response}"
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            raise RuntimeError(last_error)

        content = content.strip()

        if content.startswith("```"):
            content = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                content,
                flags=re.IGNORECASE,
            ).strip()

        # Handle content filter / non-JSON responses
        if not content or not content.startswith("{"):
            last_error = f"Non-JSON model response for {state.claim_id}.\nRaw response:\n{content}"
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            raise RuntimeError(last_error)

        try:
            return Decision.model_validate(json.loads(content))
        except Exception as exc:
            last_error = f"Could not parse model response for {state.claim_id}.\nRaw response:\n{content}"
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            raise RuntimeError(last_error) from exc

    raise RuntimeError(last_error)