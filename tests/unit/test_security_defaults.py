"""Wave 0 security-default guards.

The test suite enables process-local harness controls in conftest so it can keep
its fixtures hermetic.  These tests temporarily remove that control and prove
that ordinary environment values cannot disable production safeguards.
"""

from pathlib import Path

import pytest

from operator_agent.core import _harness_controls
from operator_agent.core.kernel_db import FailureDatabase, KernelDatabase


def test_kernel_db_off_env_cannot_disable_persistence(monkeypatch):
    monkeypatch.setattr(_harness_controls, "_ENABLED", False)
    monkeypatch.setenv("OPERATOR_AGENT_KERNEL_DB", "off")
    path = KernelDatabase._resolve_jsonl(None)
    assert path is not None
    assert path.name == "kernel_db.jsonl"


def test_failure_db_off_env_cannot_disable_persistence(monkeypatch):
    monkeypatch.setattr(_harness_controls, "_ENABLED", False)
    monkeypatch.setenv("OPERATOR_AGENT_FAILURE_DB", "off")
    path = FailureDatabase._resolve_jsonl(None)
    assert path is not None
    assert path.name == "failure_db.jsonl"


def test_failure_gate_env_cannot_lower_recurrence_threshold(monkeypatch):
    monkeypatch.setattr(_harness_controls, "_ENABLED", False)
    monkeypatch.setenv("OPERATOR_AGENT_FAILURE_GATE", "0")
    assert FailureDatabase._resolve_gate(None) == 3




