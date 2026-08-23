"""
Policy retrieval agent - simple lexical RAG.
"""

import json
import re
from pathlib import Path
from typing import Any

from ..config import POLICY_FILE


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def retrieve_policies(
    claim_text: str,
    item_value_usd: float,
    days_since_delivery: int,
    prior_claims_90d: int,
    policies: list[dict[str, Any]],
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Simple lexical retrieval scored by token overlap."""

    query = " ".join(
        [
            claim_text,
            f"value {item_value_usd} dollars",
            f"{days_since_delivery} days delivery",
            f"{prior_claims_90d} prior claims",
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


def load_policies() -> list[dict[str, Any]]:
    return load_json(POLICY_FILE)