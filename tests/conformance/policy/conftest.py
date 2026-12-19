"""Policy conformance sections added by B01 (remote, predicted futures stored with the episode). They use the
conformance harness one level up, and the fake vendor servers of B03 (``tests/adapters/fake_servers``)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # harness.py, policy_inputs.py, test_policy.py
sys.path.insert(0, str(HERE.parent.parent / "adapters"))  # fake_servers
