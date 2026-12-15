"""Qwen3 capture transport and task binding, no GPU needed."""
import json

import numpy as np
import pytest

from operator_agent.app import hitl_tools as tools
from operator_agent.app.host_workflow import context, prepared_task
from operator_agent.decide.bench_cases import BenchmarkCase, BenchCaseError, QWEN_SHAPES

DECL = dict(request='qwen3-rmsnorm-bf16-v1', operator='rmsnorm', precision='bf16',
            shapes=[[1, 2048]], dsl='triton', hardware='h20', required_caps=['real_device'])


@pytest.fixture
def cases(tmp_path, monkeypatch):
    monkeypatch.setenv('OPERATOR_AGENT_QWEN_CASES', str(tmp_path))
    for m, n in QWEN_SHAPES:
        path = tmp_path/f'{m}x{n}.bf16'
        with path.open('wb') as f:
            f.truncate((m+1)*n*2)
            f.write(b'\x80\x3f')
    return tmp_path


def test_real_shapes_contract_and_capture_drift(cases):
    run = cases/'trial'
    prepared = tools.prepare(DECL, run)
    _, task, contract = prepared_task(run)
    suite = task.constraints.correctness_suite
    assert len(suite.cases) == len(QWEN_SHAPES) == 7
    assert contract.hash == prepared['contract_hash']
    case, = contract.cases
    assert BenchmarkCase.from_dict(case.to_dict()) == case
    assert case.materialize()['X'][0, 0] == 0x3f80
    with pytest.raises(BenchCaseError):
        case.seed_spec()
    payload = context(run, phase='generate', backend='ssh')
    assert 'bfloat16' in json.dumps(payload)
    (cases/'1x2048.bf16').write_bytes(bytes(8192))
    with pytest.raises(BenchCaseError):
        case.materialize()
    with pytest.raises(tools.ToolError):
        prepared_task(run)


def test_prefill_timing_shape_is_accepted(cases):
    """The 32768-token prefill shape is a real captured shape, so it may time."""
    run = cases/'prefill'
    tools.prepare(DECL | dict(shapes=[[32768, 2048]]), run)
    _, _, contract = prepared_task(run)
    case, = contract.cases
    assert [list(t.shape) for t in case.tensors] == [[32768, 2048], [2048]]
    assert case.capture_sha256


def test_ordinary_declarations_stay_closed(cases):
    for kw in [dict(operator='matmul'), dict(request='other'), dict(shapes=[[2, 2048]])]:
        with pytest.raises(tools.ToolError):
            tools.build_task(DECL | kw)


def test_real_input_wire_and_reference():
    torch = pytest.importorskip('torch')
    from remote_scripts.run_kernel import _qwen_views, _reference_torch
    x = np.array([[0x3f80, 0x4000]], dtype=np.int16)
    inputs = dict(X=x, weight=x[0])
    values = _qwen_views({k: torch.from_numpy(v) for k, v in inputs.items()})
    assert values['X'].dtype == torch.bfloat16
    assert values['X'].tolist() == [[1., 2.]]
    ref, label = _reference_torch('rmsnorm', inputs)
    assert label == 'pytorch_eager'
    expected = (values['X'].float() / (2.5 + 1e-6)**.5).bfloat16() * values['weight']
    assert torch.equal(ref().cpu(), expected)


@pytest.mark.parametrize('version, count', [('v2', 10), ('v3', 16)])
def test_same_shape_regressions_are_frozen_separately(cases, version, count):
    from operator_agent.decide.bench_cases import QWEN_REGRESSIONS, QWEN_REGRESSIONS_V3
    samples = QWEN_REGRESSIONS if version == 'v2' else QWEN_REGRESSIONS_V3

    declaration = DECL | dict(request=f'qwen3-rmsnorm-bf16-{version}')
    with pytest.raises(BenchCaseError):
        tools.build_task(declaration)
    for name, (m, n) in samples.items():
        (cases/f'{name}.bf16').write_bytes(b'\x00\x40' + bytes((m+1)*n*2-2))
    run = cases/'repair'
    tools.prepare(declaration, run)
    _, task, contract = prepared_task(run)
    suite = task.constraints.correctness_suite
    assert len(suite.cases) == count and len(contract.cases) == 1
    for case in suite.cases:
        if case.case_id in samples:
            assert type(case).from_dict(case.content_dict()).materialize()['X'][0, 0] == 0x4000
            restored = BenchmarkCase.from_dict(case.inputs.to_dict())
            assert restored.materialize()['X'][0, 0] == 0x4000
    path = cases/'model.layers.25.input_layernorm.bf16'
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(tools.ToolError):
        prepared_task(run)


def test_independent_replay_uses_l2_not_additive_allclose():
    torch = pytest.importorskip('torch')
    from benchmarks.experiments.v012.numeric_gate import compare
    from operator_agent.core.tolerance import compare_arrays

    ref = torch.tensor([0.078125], dtype=torch.bfloat16)
    actual = ref + 0.00146484375
    assert torch.allclose(ref.float(), actual.float(), atol=.001, rtol=.01)
    assert compare(ref, actual, compare_arrays)['bad_elements'] == 1
    for bad in (actual.float(), actual.repeat(2), actual * float('nan')):
        with pytest.raises(ValueError):
            compare(ref, bad, compare_arrays)


def test_gate_requires_both_splits_and_model_checks():
    from benchmarks.experiments.v012.numeric_gate import gate
    replays = {split: {phase: {arm: dict(cases=113, failed=0, bad_elements=0, max_abs=0.)
                               for arm in ('eager', 'fused', 'agent')}
                       for phase in ('prefill', 'decode')} for split in ('regression', 'holdout')}
    checks = {n: {k: dict(agent=dict(different_tokens=0, max_abs=0.))
                  for k in ('math_sdpa', 'sdpa')} for n in (128, 1024, 4096)}
    assert gate(replays, checks)
    assert not gate({'regression': replays['regression']}, checks)
    import copy
    replays['prior'] = copy.deepcopy(replays['regression'])
    for split in replays.values():
        for phase in split.values():
            for key, value in [('cases', 112), ('failed', 1), ('bad_elements', 1)]:
                previous = phase['agent'][key]
                phase['agent'][key] = value
                assert not gate(replays, checks)
                phase['agent'][key] = previous
    checks[1024]['math_sdpa']['agent']['different_tokens'] = 1
    assert not gate(replays, checks)


def test_trajectory_rejects_late_mismatch_outside_tolerance_or_wrong_digest():
    from benchmarks.experiments.v012.numeric_gate import trajectory_gate
    trace = dict(source_hash='digest', results={
        n: {arm: dict(cases=3729, mismatches=1, bad_elements=0) for arm in ('manual', 'agent')}
        for n in ('128', '1024', '4096')})
    assert trajectory_gate(trace, 'digest')
    assert not trajectory_gate(trace, 'other')
    trace['results']['4096']['agent']['bad_elements'] = 1
    assert not trajectory_gate(trace, 'digest')


def test_profile_capture_binds_device_bytes_and_output(cases):
    from operator_agent.decide.bench_cases import _rms_capture, profile_case_spec, profile_input_matches
    from operator_agent.decide.input_fidelity import describe_inputs, PROTOCOL
    from remote_scripts.run_kernel import _profile_capture

    case = _rms_capture((1, 2048))
    spec = profile_case_spec(case)
    assert 'seed' not in spec and spec['digest'] == case.capture_sha256
    raw = (cases/'1x2048.bf16').read_bytes()
    path = cases/'inputs.bf16'
    path.write_bytes(raw)
    values = _profile_capture(spec, cases/'result.json')
    assert values['X'][0, 0] == 0x3f80
    report = dict(protocol=PROTOCOL, observed=describe_inputs(values),
                  tensor_devices={'X': 'cuda:0', 'weight': 'cuda:0'})
    runner = dict(input_fidelity=report, checksum=dict(dtype='torch.bfloat16', shape=[1, 2048]),
                  capture_sha256=case.capture_sha256)
    assert profile_input_matches(case, runner)
    for kw in (dict(input_fidelity={}), dict(capture_sha256='0'*64), dict(checksum={})):
        assert not profile_input_matches(case, runner | kw)
    report['observed']['weight']['value_digest'] = '0'*64
    assert not profile_input_matches(case, runner)
    for drift in (bytes(len(raw)), raw[:-1]):
        path.write_bytes(drift)
        with pytest.raises(ValueError):
            _profile_capture(spec, cases/'result.json')


@pytest.mark.parametrize('shape', [(65536, 2048), (81920, 2048)])
def test_batch_two_is_a_separate_v3_workload(cases, shape):
    from operator_agent.decide.bench_cases import QWEN_REGRESSIONS_V3
    decl = DECL | dict(shapes=[list(shape)])
    with pytest.raises(tools.ToolError):
        tools.build_task(decl)
    for name, (m, n) in (QWEN_REGRESSIONS_V3 | {f'{shape[0]}x2048': shape}).items():
        with (cases/f'{name}.bf16').open('wb') as f:
            f.truncate((m+1)*n*2)
    task = tools.build_task(decl | dict(request='qwen3-rmsnorm-bf16-v3'))
    suite = task.constraints.correctness_suite
    assert len(suite.cases) == 17
    assert suite.cases[-1].inputs.tensors[0].shape == shape


@pytest.mark.parametrize('drift', ['gpu_uuid', 'workload', 'source_hash', 'source', 'error', None])
def test_autonomous_parent_checks_seal_before_preflight(tmp_path, monkeypatch, drift):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from benchmarks.experiments.v012 import profile_rms
    from operator_agent.app import host_workflow

    old = tmp_path/'session/run'
    old.mkdir(parents=True)
    (old/'contract.json').write_text('{"contract": {}}')
    declaration = dict(request='qwen3-rmsnorm-bf16-v3', shapes=[[81920, 2048]])
    receipt = dict(workload=declaration['request'], gpu_uuid='gpu', final=dict(round=3, source_hash='digest'))
    if drift in ('gpu_uuid', 'workload', 'error'):
        receipt[drift] = 'different'
    if drift == 'source_hash':
        receipt['final']['source_hash'] = 'different'
    (tmp_path/'dsh-evidence.json').write_text(json.dumps(receipt))
    (tmp_path/'candidate.py').write_bytes(b'other' if drift == 'source' else b'seed')
    args = SimpleNamespace(qwen_parent=tmp_path, gpu_uuid='gpu', host='h20', work_dir='remote')
    monkeypatch.setattr('operator_agent.core.contract.load_dict', lambda data: 'contract')
    evidence = dict(source_hash='digest')
    monkeypatch.setattr(host_workflow, '_verification_materials', Mock(return_value=('seed', evidence, {})))
    monkeypatch.setattr(tools, '_require_full_l2', Mock())
    monkeypatch.setattr(profile_rms, 'preflight', Mock(return_value={'action': 'start'}))
    monkeypatch.setattr(tools, 'prepare', Mock())
    monkeypatch.setattr(tools, 'verify', Mock(return_value=dict(levels={'L3': True}, validity='valid')))
    monkeypatch.setattr(tools, 'profile', Mock())
    run = tmp_path/'new'
    if drift:
        with pytest.raises(ValueError, match='sealed'):
            profile_rms.prepare_parent(run, args, declaration, {})
        profile_rms.preflight.assert_not_called()
        assert not run.exists()
    else:
        assert profile_rms.prepare_parent(run, args, declaration, {}) == 'seed'
        tools._require_full_l2.assert_called_once_with(evidence, 'contract', 3)
        tools.prepare.assert_called_once_with(declaration, run, host_budget={}, seed_source='seed',
                                              preflight_receipt={'action': 'start'})
        tools.verify.assert_called_once()
    tools.profile.assert_not_called()


def test_summary_restores_capture_directory_for_offline_review(tmp_path, monkeypatch):
    import os
    from benchmarks.delivery import autonomous_prompt, dsh_kernelbench

    key = 'OPERATOR_AGENT_QWEN_CASES'
    monkeypatch.setenv(key, 'previous')
    monkeypatch.setattr(autonomous_prompt, 'experiment_summary', lambda run, final: os.environ[key])
    assert dsh_kernelbench.optimization_summary(tmp_path, {}, tmp_path) == str(tmp_path.resolve())
    assert os.environ[key] == 'previous'
    assert dsh_kernelbench.optimization_summary(tmp_path, {}) == 'previous'
