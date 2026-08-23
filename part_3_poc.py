"""
Part 3 — POC: Returns & Warranty Claim Triage

Assignment scope:
- Take a sample claim.
- Retrieve relevant policy article(s) from the supplied policy JSON.
- Make one LLM call grounded only in the retrieved policy text.
- Print decision + reason.
- Run against at least 3 sample claims.

IMPORTANT:
This file intentionally contains ONLY the POC loop.

The following are intentionally NOT implemented here:
- ClaimState
- deterministic guardrails
- reasoning traces
- human escalation workflow
- backend action
- MVP orchestration

Those are Part 4 MVP features.

Run:
    pip install -r part_3_requirements.txt
    export OPENROUTER_API_KEY="..."
    python part_3_poc.py

Optional:
    export OPENROUTER_MODEL="openrouter/free"
"""

import json
import os
import re
from pathlib import Path
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
POLICY_FILE = BASE_DIR / "return_policy_kb.json"
CLAIMS_FILE = BASE_DIR / "sample_claims.json"

# Three claims intentionally chosen to exercise different outcomes.
POC_CLAIM_IDS = ["claim-01", "claim-04", "claim-03"]


class Decision(BaseModel):
    decision: str = Field(
        description="Exactly one of: approve, deny, escalate"
    )
    reason: str = Field(
        description="Short explanation grounded only in supplied policy"
    )


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def retrieve_policies(
    claim: dict[str, Any],
    policies: list[dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """
    Simple keyword retrieval.

    No vector database is required for Part 3.
    """

    query = " ".join(
        [
            claim["claim_text"],
            f"value {claim['item_value_usd']} dollars",
            f"{claim['days_since_delivery']} days delivery",
        ]
    )

    query_tokens = tokenize(query)
    scored: list[tuple[float, dict[str, Any]]] = []

    for policy in policies:
        title_tokens = tokenize(policy["title"])
        category_tokens = tokenize(policy["category"])
        policy_tokens = tokenize(policy["policy_text"])

        title_hits = len(query_tokens & title_tokens)
        category_hits = len(query_tokens & category_tokens)
        text_hits = len(query_tokens & policy_tokens)

        score = (
            3 * title_hits
            + 1.5 * category_hits
            + text_hits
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

Classify the customer claim as exactly one of:
- approve
- deny
- escalate

Use ONLY:
1. The structured claim fields.
2. The customer claim text.
3. The retrieved policy articles supplied below.

Do not use general knowledge or invent company policy.

If the supplied policy clearly establishes eligibility, choose approve.
If the supplied policy clearly establishes ineligibility, choose deny.
If the supplied policy requires human review, choose escalate.
If the supplied information is insufficient or genuinely ambiguous, choose escalate.

Give a short reason grounded directly in the supplied policy.

Return ONLY valid JSON:
{
  "decision": "approve" | "deny" | "escalate",
  "reason": "short policy-grounded explanation"
}

Do not return markdown or any text outside the JSON.
"""


def call_decision_llm(
    client: OpenAI,
    claim: dict[str, Any],
    retrieved_policies: list[dict[str, Any]],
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
            for policy in retrieved_policies
        ]
    )

    claim_context = (
        f"CLAIM ID: {claim['id']}\n"
        f"ITEM VALUE: ${claim['item_value_usd']}\n"
        f"DAYS SINCE DELIVERY: {claim['days_since_delivery']}\n"
        f"PRIOR CLAIMS IN 90 DAYS: {claim['prior_claims_90d']}\n"
        f"CLAIM TEXT: {claim['claim_text']}"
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

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError(
            f"Empty model response for {claim['id']}"
        )

    content = content.strip()

    # Some free models wrap JSON in markdown fences.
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
            f"Could not parse model response for {claim['id']}.\n"
            f"Raw response:\n{content}"
        ) from exc


def main() -> None:
    if not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set."
        )

    policies = load_json(POLICY_FILE)
    claims = load_json(CLAIMS_FILE)
    claims_by_id = {claim["id"]: claim for claim in claims}

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )

    print("=" * 72)
    print("PART 3 — RETURNS & WARRANTY CLAIM TRIAGE POC")
    print("=" * 72)

    for claim_id in POC_CLAIM_IDS:
        claim = claims_by_id[claim_id]

        retrieved = retrieve_policies(
            claim,
            policies,
            top_k=3,
        )

        if not retrieved:
            print(f"\n{claim_id}: No relevant policy retrieved.")
            continue

        decision = call_decision_llm(
            client,
            claim,
            retrieved,
        )

        print("\n" + "-" * 72)
        print(f"CLAIM: {claim['id']}")
        print(f"TEXT: {claim['claim_text']}")
        print(f"ITEM VALUE(USD): {claim['item_value_usd']}")
        print(f"DAYS SINCE DELIVERY: {claim['days_since_delivery']}")
        print(f"PRIOR CLAIMS IN 90 DAYS: {claim['prior_claims_90d']}")

        print("\nRETRIEVED POLICIES:")
        for policy in retrieved:
            print(
                f"  - {policy['id']}: "
                f"{policy['title']}"
            )

        print("\nDECISION:")
        print(f"  {decision.decision.upper()}")

        print("\nREASON:")
        print(f"  {decision.reason}")

    print("\n" + "=" * 72)
    print("POC COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()