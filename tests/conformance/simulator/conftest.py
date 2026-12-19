"""Simulator conformance sections added by C14 (the Isaac Lab simulator on its fake server). They use the conformance
harness one level up."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # harness.py, robot_checks.py
