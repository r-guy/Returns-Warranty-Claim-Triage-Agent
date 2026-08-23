# Northwind Returns & Warranty Claim Triage Agent

An automated claim triage system for Northwind Outdoor Gear that processes returns and warranty claims through policy retrieval, LLM-based decision making, and deterministic guardrails.

## Source Code available at: https://github.com/r-guy/Returns-Warranty-Claim-Triage-Agent

## Project Structure

| File | Description |
|------|-------------|
| `Part_1_deliverable.md` | Architecture & system design |
| `Part_2_deliverable.md` | Policy knowledge base & sample claims |
| `part_3_poc.py` | Part 3 Proof of Concept - basic RAG + LLM loop |
| `part_3_requirements.txt` | Dependencies for Part 3 |
| `part_4_mvp.py` | Part 4 MVP - full triage pipeline with guardrails |
| `part_4_requirements.txt` | Dependencies for Part 4 |
| `return_policy_kb.json` | Policy knowledge base (11 policies) |
| `sample_claims.json` | 8 sample claims for testing |

## Quick Start

### Prerequisites
- Python 3.12+
- OpenRouter API key (get one at https://openrouter.ai/keys)

### Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r part_4_requirements.txt
```

### Configuration
```bash
export OPENROUTER_API_KEY="your_key_here"
# Optional: override model
export OPENROUTER_MODEL="openrouter/free"
```

### Run Part 3 POC
```bash
python part_3_poc.py
```

### Run Part 4 MVP
```bash
python part_4_mvp.py
```

## Part 4 MVP Flow

```
Claim
  → Policy Retrieval (lexical RAG)
  → Decision Agent (OpenRouter LLM)
  → Deterministic Guardrails
  → Final Decision
      → APPROVE  → backend action (simulated)
      → DENY     → recorded
      → ESCALATE → human review queue
```

### Guardrails (hard-coded, not in prompt)
- **High-value**: Item value ≥ $150 → escalate
- **Repeat claims**: > 3 claims in 90 days → escalate
- **Policy requires escalation**: `confidence_tag: escalate_required` → escalate
- **Low confidence**: LLM confidence < 0.70 → escalate

## Sample Output

The MVP processes all 8 claims and prints:
- Retrieved policies
- LLM recommendation with confidence
- Triggered guardrails
- Final decision with reasoning trace
- Summary statistics