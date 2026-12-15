"""Compatibility entry point for the v0.13 report."""
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from operator_agent.decide.workloads.ranking import group, summarize


if __name__ == '__main__':
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_bytes())), indent=2))
