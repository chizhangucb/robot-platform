"""CI entry point: python tests/rules/commit_messages.py <base-ref> [head-ref]. Exit 1 on findings."""

import sys
from pathlib import Path

from rules_lib import commit_message_findings

if __name__ == "__main__":
    base = sys.argv[1]
    head = sys.argv[2] if len(sys.argv) > 2 else "HEAD"
    findings = commit_message_findings(Path.cwd(), base, head)
    print("\n".join(findings))
    sys.exit(1 if findings else 0)
