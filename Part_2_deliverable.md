# Part 2 — Architecture

## 1. How many distinct agents / agent-like steps does this need?

**Three agent-like steps:**

1. **Policy Retrieval** — retrieves the relevant policy articles from `return_policy_kb.json`.
2. **Decision Agent** — uses the claim + retrieved policy to recommend **approve, deny, or escalate**, with a reason and confidence.
3. **Action Agent** — executes the appropriate return/refund/replacement action after a claim is approved.

There is also a **deterministic Guardrail Engine**, but I would **not classify it as an agent** because it is rule-based code rather than an LLM-driven component.

**Yes, this can legitimately be done with fewer than the reference build's five agents.** The provided claims already contain structured fields such as item value, days since delivery, and prior claims, so a separate intake/extraction agent is unnecessary. The problem also does not require a separate triage or response-generation agent; the core task is policy retrieval followed by a controlled decision.

---

## 2. Where does RAG happen, and what is it retrieving against?

RAG happens **before the Decision Agent**.

The **Policy Retrieval** step searches the provided `return_policy_kb.json`, which contains the 8 return/warranty policy articles. It retrieves the policy articles most relevant to the customer's claim, including their `policy_text` and `confidence_tag`.

The retrieved policy text is then provided to the Decision Agent so that its decision is grounded in Northwind's policies rather than general model knowledge.

---

## 3. Where are the guardrails enforced?

The guardrails are enforced **in deterministic application code, outside the LLM prompt**.

The LLM can recommend:

    APPROVE / DENY / ESCALATE

but it cannot override a hard business rule.

The Guardrail Engine checks conditions such as:

- **Item value ≥ $150** → mandatory human review.
- **More than 3 claims in 90 days** → mandatory human review.
- **Policy `confidence_tag = escalate_required`** → mandatory human review.
- **Required evidence missing** → cannot automatically approve.

For example, claim-03 is worth **$220**, so even if the LLM confidently recommends approval based on the standard return policy, the deterministic guardrail changes the final outcome to **ESCALATE**.

This ensures that the model cannot "talk its way around" a business safety rule.

---

## 4. What happens on a low-confidence or guardrail-flagged claim? Who sees it, and what do they see?

The claim is **escalated to the human returns team** instead of being automatically approved.

The human reviewer sees:

- **Original claim text**
- **Structured claim information**
  - Item value
  - Days since delivery
  - Prior claims in 90 days
- **Retrieved policy article(s)**
- **LLM's recommended decision**
- **LLM's confidence**
- **Reason given by the LLM**
- **Triggered guardrail(s)**
- **Final system decision**
- **Reasoning/processing trace**

For example, claim-07 would show that the customer has **4 prior claims in 90 days**, triggering the repeat-claim policy. The LLM's individual assessment of the current warranty claim cannot override that escalation requirement.

A **low-confidence decision** should also go to the human reviewer rather than being automatically approved.

---

## 5. What's the one real backend action once a claim is approved?

The backend action is:

**Execute the approved return/warranty resolution — such as creating the return/refund, exchange, or replacement.**

The exact operation depends on the applicable policy. For example:

- Standard returns → refund to the original payment method after inspection.
- Size exchanges → exchange for another size.
- Wrong item shipped → prepaid return label + replacement shipment.
- Shipping damage → carrier claim + replacement.
- Warranty → customer choice of refund or replacement.
