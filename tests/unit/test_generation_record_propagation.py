"""Generation receipts survive real adapters; all models/devices are local fakes."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from operator_agent import KernelDatabase, MockGPU
from operator_agent.generate.generation_context import records_cursor, records_since, validate_candidate_record
from operator_agent.core.run_contract import code_hash
from operator_agent.core import run_contract
from operator_agent.app import hitl_tools
from operator_agent.core import task_journal




def inputs():
    return {'A': np.eye(16, dtype=np.float32), 'B': np.eye(16, dtype=np.float32)}


















@pytest.mark.parametrize('phase', ['done', 'failed'])
def test_status_exposes_generation_evidence_after_success_or_failure(tmp_path, phase):
    from operator_agent.app import hitl_tools
    from operator_agent.core import task_journal
    evidence = str(tmp_path/'generation-records.json')
    task_journal.append(tmp_path, 'task_prepared', task_id='fixture-task')
    task_journal.append(tmp_path, 'task_activated', invocation='a' * 32, pid=1)
    closed = dict(invocation='a' * 32, outcome='completed' if phase == 'done' else 'failed')
    if phase == 'failed':
        task_journal.append(tmp_path, 'task_closed', generation_evidence=evidence, **closed)
    else:
        task_journal.append(tmp_path, 'task_closed', **closed)
        (tmp_path/'conductor.json').write_text(json.dumps(dict(generation_evidence=evidence)))
    result = hitl_tools.autonomous_status(tmp_path)
    assert result['generation_evidence'] == evidence and result['phase'] == phase
