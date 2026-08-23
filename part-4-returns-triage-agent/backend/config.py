"""
Configuration and constants for the MVP.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
POLICY_FILE = BASE_DIR / "return_policy_kb.json"
CLAIMS_FILE = BASE_DIR / "sample_claims.json"

HIGH_VALUE_THRESHOLD_USD = 150
REPEAT_CLAIM_THRESHOLD = 3
LOW_CONFIDENCE_THRESHOLD = 0.70

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")