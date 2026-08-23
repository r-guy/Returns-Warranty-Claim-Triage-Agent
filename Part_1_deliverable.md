# Part 1 — Discovery Note

## 1. Stakeholders

* **Returns agents:** Need to remove straightforward claims from the manual queue and spend their time on cases requiring judgment.
* **Customers:** Need quick and consistent resolution of eligible claims.
* **Finance:** Needs protection against costly incorrect approvals, particularly for items valued at $150 or more.
* **Loss prevention:** Needs repeated claims surfaced for investigation.
* **Management:** Needs measurable productivity gains without introducing unacceptable refund leakage or customer-impacting errors.

## 2. The real problem

Northwind's current process does not distinguish between **low-risk policy matches and high-risk exceptions**. Every claim waits for a human even though the knowledge base contains explicit rules for many routine scenarios.

The result is unnecessary queue time for customers and inefficient use of the four-person returns team. At the same time, the claims that genuinely need judgment—high-value items, repeated claims, missing evidence, and ambiguous cases—do not receive differentiated treatment.

## 3. What success looks like

The first three months should establish whether the system can safely automate routine work:

* **50–60% of eligible routine claims automatically resolved.**
* At least **50% reduction in manual handling of clearly policy-compliant claims.**
* Routine decisions made in minutes rather than waiting for the human queue.
* **Zero automatic approvals that violate a mandatory escalation rule.**
* Automatic approval accuracy maintained at an agreed threshold based on historical human decisions.

Automation rate should be treated as a secondary metric to decision safety.

## 4. What must never be auto-approved

* **Purchase value ≥$150:** Requires team-lead review under `pol-004`.
* **More than 3 prior claims in 90 days:** Requires manual review under `pol-008`.
* **Defect claims ≥$75 without photographic evidence:** `pol-002` explicitly requires at least one photo before approval.
* **Shipping-damage claims without the required photo:** `pol-005` requires photographic evidence and reporting within 48 hours.
* **Claims where policy eligibility cannot be established from the available information:** These should be escalated rather than resolved using model assumptions.

### Discovery conclusion

The safest initial deployment is a **high-precision automation system**: auto-resolve only cases where policy eligibility is clear and no escalation condition is present. Everything else should remain visible to a human reviewer.
