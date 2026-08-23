#!/usr/bin/env python3
"""
Entry point for the Returns & Warranty Claim Triage MVP.

Run from project root:
    export OPENROUTER_API_KEY="..."
    python part-4-returns-triage-agent/mvp.py
"""

import sys
from pathlib import Path

# Add part-4-returns-triage-agent to path
sys.path.insert(0, str(Path(__file__).parent))

from backend.orchestrator import main

if __name__ == "__main__":
    main()