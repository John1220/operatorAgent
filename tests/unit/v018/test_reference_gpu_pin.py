"""Required-GPU preflight, using a fake SSH stream and clock. No device evidence."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from operator_agent import Verifier
from operator_agent.execute import remote_executor
from tests.unit.test_reference_contract import task as make_task, receipt

IDLE = '1, 90000, 5, GPU-test, NVIDIA H20'
BUSY = IDLE.replace(', 5,', ', 98,')
LOW = IDLE.replace('90000', '1023')
OTHER = '0, 90000, 0, GPU-other, NVIDIA H20'


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU', '1')
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU_UUID', 'GPU-test')
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU_NAME', 'NVIDIA H20')
    b = remote_executor.SSHExecutor(host='pin.invalid', platform='nvidia', timeout=480)
    b._deployed = True
    b._ssh_exec = Mock()
    b.waits = []
    clock = SimpleNamespace(sleep=b.waits.append, monotonic=lambda: 10 + sum(b.waits))
    monkeypatch.setattr(remote_executor, 'time', clock)
    return b


def held(b, reason):
    verifier = Verifier(b)
    result = verifier.reference_preflight(make_task())
    assert not result.passed and result.metrics['reference_identity_unknown']
    assert reason in result.metrics['reference_error']
    assert result.metrics['correctness']['cases'] == [] and not verifier._reference_identity_cache
    return result.metrics


def test_busy_then_same_device_requires_actual_receipt(backend):
    response = json.dumps(dict(success=True, reference_receipt=receipt()))
    backend._ssh_exec.side_effect = [OTHER+'\n'+BUSY, LOW, IDLE, response]
    v = Verifier(backend)
    t = make_task()
    assert v.reference_preflight(t) is None and v.reference_preflight(t) is None
    probes = backend._ssh_exec.call_args_list
    assert backend.waits == [2, 4] and len(probes) == 4
    assert [c.kwargs['timeout'] for c in probes[:-1]] == [30, 28, 24]
    assert 'OPERATOR_AGENT_GPU=1 ' in probes[-1].args[0]
    assert json.loads(probes[-1].kwargs['stdin_data'])['action'] == 'gpu_info'


@pytest.mark.parametrize('sample,reason', [(BUSY, 'gpu_busy'), (LOW, 'gpu_memory_low')])
def test_exhausted_before_dispatch(backend, sample, reason):
    backend._ssh_exec.return_value = OTHER+'\n'+sample
    metrics = held(backend, reason)
    assert 'probe=4' in metrics['reference_error'] and backend.waits == [2, 4, 8]
    assert all('nvidia-smi' in c.args[0] for c in backend._ssh_exec.call_args_list)
    assert backend._gpu_pin == -1 and backend._ssh_exec.call_count == 4


def test_existing_deadline_wins(backend):
    backend._profile_deadline = 13
    backend._ssh_exec.return_value = BUSY
    held(backend, 'gpu_busy')
    assert backend.waits == [2] and backend._ssh_exec.call_count == 2


@pytest.mark.parametrize('value,reason', [
    (OTHER, 'gpu_missing'), ('', 'gpu_probe_invalid'), (IDLE+'\n'+IDLE, 'gpu_probe_invalid'),
    (BUSY.replace('GPU-test','GPU-changed'), 'gpu_identity_mismatch'),
    (IDLE.replace('H20','H100'), 'gpu_identity_mismatch'),
    (IDLE.replace(', 5,', ', N/A,'), 'gpu_probe_invalid'),
    (IDLE.replace(', 5,', ', 101,'), 'gpu_probe_invalid')])
def test_no_switch_or_wait_on_bad_identity_or_measurement(backend, value, reason):
    backend._ssh_exec.return_value = value
    held(backend, reason)
    assert not backend.waits and backend._ssh_exec.call_count == 1


def test_missing_required_uuid(backend, monkeypatch):
    monkeypatch.delenv('OPERATOR_AGENT_REQUIRED_GPU_UUID')
    held(backend, 'gpu_pin_invalid')
    backend._ssh_exec.assert_not_called()


@pytest.mark.parametrize('where', ['probe', 'runner'])
def test_no_transport_retry_or_secret_leak(backend, where):
    error = TimeoutError('timeout test@secret.example port 1234')
    before = [] if where == 'probe' else [BUSY, IDLE]
    backend._ssh_exec.side_effect = [*before, error]
    metrics = held(backend, 'gpu_probe_error' if where == 'probe' else 'timeout')
    assert metrics['transport_outcome'] == 'outcome_unknown'
    assert 'secret.example' not in str(metrics) and '1234' not in str(metrics)
    assert backend._ssh_exec.call_count == len(before)+1


def test_recovery_cannot_replace_receipt_or_hide_drift(backend):
    backend._ssh_exec.side_effect = [BUSY, IDLE, '{"success":true}',
        '{"success":false,"reference_error":"drift","error":"other"}']
    held(backend, '')
    assert held(backend, 'drift')['reference_error'] == 'drift'
    assert backend._ssh_exec.call_count == 4


def test_layernorm_cp312_exact_runtime_round_trip(monkeypatch):
    from dataclasses import replace
    from operator_agent.core.contract import freeze_from_task, load_dict
    from operator_agent.decide.reference_contract import (
        ATTENTION_PY312, LAYERNORM_PY312, ReferenceIdentityError, as_reference, check_observed)
    monkeypatch.delenv('OPERATOR_AGENT_INSTALLED_PY312', raising=False)
    historical = freeze_from_task(make_task())
    old = historical.reference_contract
    monkeypatch.setenv('OPERATOR_AGENT_INSTALLED_PY312', '1')
    current = freeze_from_task(make_task())
    new = current.reference_contract
    assert new == LAYERNORM_PY312 == as_reference(new.content_dict())
    assert new.execution.native_libraries == ATTENTION_PY312.execution.native_libraries
    assert replace(new, execution=replace(new.execution, native_libraries=old.execution.native_libraries)) == old
    assert current.hash != historical.hash and current.tolerance == historical.tolerance
    assert current.correctness_suite == historical.correctness_suite and len(current.correctness_suite.cases) == 32
    assert load_dict(historical.as_dict()).hash == historical.hash
    mixed = new.execution.native_libraries[:2] + old.execution.native_libraries[2:]
    with pytest.raises(ReferenceIdentityError):
        as_reference(replace(new, execution=replace(new.execution, native_libraries=mixed)))
    with pytest.raises(ReferenceIdentityError):
        check_observed(new, old.execution.content_dict())
    monkeypatch.delenv('OPERATOR_AGENT_INSTALLED_PY312')
    assert load_dict(current.as_dict()).hash == current.hash
