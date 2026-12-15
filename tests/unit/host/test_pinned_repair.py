"""Physical GPU identity and budget boundaries for supervised repair."""
import hashlib
import json

import pytest

from operator_agent.app import hitl_tools as ht, tool_calls
from operator_agent.core.run_contract import code_hash, protocol_identity
from operator_agent.execute import gpu_lease
from operator_agent.execute.host_task_budget import HostTaskBudget

GPU = 'GPU-13c6c4b4-45ce-8963-1122-df2b3d72fb76'
OTHER = 'GPU-0c16a8be-9d4a-61fc-e703-0c659f2544d4'
OPTIONS = dict(backend='ssh', host='h20', stop_after='L2')
CODE = 'def kernel(X): return X'


@pytest.fixture(autouse=True)
def pinned(monkeypatch, tmp_path):
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU_UUID', GPU)
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU', '2')
    monkeypatch.setenv(gpu_lease.MACHINE_DIR_ENV, str(tmp_path/'leases'))


@pytest.mark.parametrize('requested', [None, '2', GPU, GPU[4:]])
def test_repro_worker_and_lease_share_physical_card(requested):
    args, key = tool_calls._repro_placement(dict(gpu=requested))
    assert args['gpu'] == key == GPU
    assert gpu_lease._clashes('h20|' + key, 'h20|' + GPU[4:])
    assert not gpu_lease._clashes('h20|' + key, 'h20|' + OTHER)


def test_repro_rejects_conflict_and_keeps_wildcard_for_unresolved_index(monkeypatch):
    with pytest.raises(ht.ToolError, match='repro_gpu_mismatch'):
        tool_calls._repro_placement(dict(gpu=OTHER))
    monkeypatch.delenv('OPERATOR_AGENT_REQUIRED_GPU_UUID')
    for args in ({}, dict(gpu='2'), dict(gpu='GPU-13c6')):
        assert tool_calls._repro_placement(args) == (args, gpu_lease.UNPINNED)
    assert tool_calls._repro_placement(dict(gpu=OTHER))[1] == OTHER


def failure(run, contract, kind='numeric', **metrics):
    directory = run/'verify-1'
    directory.mkdir()
    binding = dict(contract_hash=contract, source_hash=code_hash(CODE),
                   environment=dict(device='cuda', name='NVIDIA H20'),
                   pinned_target=ht._pinned_target('h20', None, None), stop_after='L2')
    body = dict(ok=True, backend='ssh', evidence_complete=True, binding=binding,
                implementation=protocol_identity(), route=dict(kind=kind),
                verdicts=[dict(level='L2', passed=False, metrics=metrics)])
    raw = json.dumps(body).encode()
    (directory/'result.json').write_bytes(raw)
    (directory/'complete.json').write_text(json.dumps(dict(
        binding=binding, evidence_complete=True,
        files_sha256={'result.json': hashlib.sha256(raw).hexdigest()})))


def test_rejected_host_calls_do_not_reserve_budget(tmp_path, monkeypatch):
    from operator_agent.app.host_workflow import prepared_task
    run = tmp_path/'run'
    ht.prepare(dict(operator='relu', request='relu fp32', shapes=[[4, 8]], precision='fp32'),
               run, host_budget=dict(max_verifications=4, wall_clock_s=120))
    contract = prepared_task(run)[2].hash
    failure(run, contract)
    monkeypatch.setattr(tool_calls, 'host_context', lambda _: dict(invocation_id='a'*32))
    for backend, reason in [('mock', 'pinned_backend_required'), ('ssh', 'unchanged_failed_candidate')]:
        with pytest.raises(ht.ToolError, match=reason):
            ht.verify(run, CODE, **dict(OPTIONS, backend=backend))
    assert not HostTaskBudget(run, contract).snapshot(readonly=True)['records']
    assert not (run/'gpu-lease.json').exists()


def test_retry_scope_and_integrity(tmp_path, monkeypatch):
    failure(tmp_path, 'contract')
    def check(code=CODE, purpose='explore', **kwargs):
        ht._guard_host_retry(tmp_path, 'contract', code, purpose, dict(OPTIONS, **kwargs))
    check(code=CODE+'\n')
    check(purpose='final')
    check(stop_after='L1')
    check(host='another')
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU_UUID', OTHER)
    check()
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU_UUID', GPU)
    with pytest.raises(ht.ToolError, match='unchanged_failed_candidate'):
        check()
    (tmp_path/'verify-1/result.json').write_text('null')
    check()


@pytest.mark.parametrize('kind,metrics', [('infra', {}), ('numeric', {'correctness': {'verdict': 'unknown'}})])
def test_indeterminate_failures_permit_same_source(tmp_path, kind, metrics):
    failure(tmp_path, 'contract', kind, **metrics)
    ht._guard_host_retry(tmp_path, 'contract', CODE, 'explore', OPTIONS)


@pytest.mark.parametrize('operation', ['observe', 'export'])
def test_supervisor_leases_only_the_card_given_to_worker(tmp_path, monkeypatch, operation):
    monkeypatch.setenv('OPERATOR_AGENT_WORKFLOW', 'host')
    run = tmp_path/'run'
    ht.prepare(dict(operator='relu', request='relu fp32', shapes=[[4, 8]], precision='fp32'),
               run, host_budget=dict(max_verifications=4, wall_clock_s=120))
    args = dict(run_dir=str(run), backend='ssh', host='h20', verification_round=1)
    if operation == 'observe':
        args.update(spec={})
    else:
        args.update(target_observation='a'*32, control_observation='b'*32)

    def launch(self, name, arguments):
        assert arguments['gpu'] == GPU
        assert json.loads((run/'gpu-lease.json').read_text())['machine_key'] == 'h20|' + GPU
        raise RuntimeError('fixture dispatch')

    monkeypatch.setattr(tool_calls.ToolCall, '_launch', launch)
    gpu_lease.acquire_machine('h20|' + OTHER, owner='other', tool='verify')
    with pytest.raises(RuntimeError, match='fixture dispatch'):
        tool_calls.ToolCall('operator_repro_' + operation, args)
    assert not (run/'gpu-lease.json').exists()
    gpu_lease.acquire_machine('h20|' + GPU, owner='same', tool='verify')
    with pytest.raises(ht.ToolError, match='host_gpu_busy'):
        tool_calls.ToolCall('operator_repro_' + operation, args)


def test_cache_replay_cannot_cross_pinned_cards(tmp_path):
    failure(tmp_path, 'contract')
    options = dict(contract_hash='contract', source_hash=code_hash(CODE), stop_after='L2',
                   environment=dict(device='cuda', name='NVIDIA H20'), implementation=protocol_identity())
    target = ht._pinned_target('h20', None, None)
    assert ht.verdict_cache.lookup(tmp_path, pinned_target=target, **options)
    assert not ht.verdict_cache.lookup(tmp_path, pinned_target=dict(target, gpu=OTHER), **options)
