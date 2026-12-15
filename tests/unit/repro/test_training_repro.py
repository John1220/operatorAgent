"""Exercise snapshot export, independent replay and the frozen case boundary."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from operator_agent.app.tool_calls import TRAINING_REPRO_TOOL
from operator_agent.core import task_journal
from operator_agent.repro import evaluator, training


def _run(module, *args, stdin=None):
    return subprocess.run([sys.executable, '-m', module, *map(str, args)], input=stdin,
                          capture_output=True, text=True, timeout=45)


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / 'demo'
    made = _run('benchmarks.demos.demo_training_repro', root, '--dtype', 'float16')
    assert made.returncode == 0, made.stderr
    return root


def _mcp(name, **arguments):
    request = dict(jsonrpc='2.0', id=1, method='tools/call', params=dict(name=name, arguments=arguments))
    closed = _run('operator_agent.app.mcp_server', stdin=json.dumps(request) + '\n')
    assert closed.returncode == 0, closed.stderr
    return json.loads(json.loads(closed.stdout)['result']['content'][0]['text'])


def test_captured_gradient_export_and_independent_replay(snapshot, tmp_path):
    run = tmp_path / 'run'
    arguments = dict(run_dir=str(run), snapshot=str(snapshot / 'snapshot.json'),
                     defect_file=str(snapshot / 'defect.py'))
    result = _mcp(TRAINING_REPRO_TOOL, **arguments)
    assert result['ok'], result
    assert (result['origin'], result['device'], result['self_check']) == ('controlled', 'cpu', 'passed')
    artifact = Path(result['artifact_dir'])
    seal = json.loads(Path(result['evidence']).read_text())
    assert seal['case_sha256'] == result['case_sha256']
    assert seal['snapshot']['inputs']['target']['tensors']['dY']['shape'] == [5, 4]
    assert seal['snapshot']['precision'] == 'fp16'
    assert len(seal['self_check']['runs']) == 2

    status = _mcp('operator_status', run_dir=str(run), invocation_id=result['invocation_id'])
    assert status['phase'] == 'done' and status['result']['artifact_dir'] == str(artifact)
    journal = task_journal.fold(task_journal.read_events(run))
    # 导出**不封账**：Agent 还要改候选、按证据迭代复验。账由一次通过的复验封上
    # （见 test_training_agent_tools.py）。
    assert journal['task']['phase'] == 'active'
    assert journal['jobs'][result['invocation_id']]['operation'] == 'training_repro'
    assert _mcp(TRAINING_REPRO_TOOL, **arguments)['error'] == 'training_repro_run_exists'

    output = tmp_path / 'evaluation.json'
    replay = _run('operator_agent.repro.evaluate', '--case', artifact, '--fix', snapshot / 'fixed.py',
                  '--output', output, '--quiet')
    assert replay.returncode == 0, replay.stderr + replay.stdout
    receipt = json.loads(output.read_text())
    assert receipt['verdict'] == 'reproduced'
    assert receipt['identity']['case_sha256'] == result['case_sha256']
    assert len(receipt['runs']) == 4
    assert receipt['identity']['inputs_sha256']['target.npz'] == seal['snapshot']['inputs']['target']['sha256']

    for filename in ('target.npz', 'evaluator.json'):
        edited = tmp_path / f'edited-{filename}'
        shutil.copytree(artifact, edited)
        path = edited / filename
        path.chmod(0o600)
        path.write_bytes(path.read_bytes() + b'\n')
        rejected = _run('operator_agent.repro.evaluate', '--case', edited, '--fix', snapshot / 'fixed.py', '--quiet')
        assert rejected.returncode == 3 and 'Frozen' in rejected.stderr, rejected.stderr


def test_cli_retains_evidence_when_defect_does_not_trigger(snapshot, tmp_path):
    run = tmp_path / 'matched'
    exported = _run('operator_agent', 'training-repro', '--run-dir', run,
                    '--snapshot', snapshot / 'snapshot.json', '--defect-file', snapshot / 'fixed.py')
    result = json.loads(exported.stdout)
    assert exported.returncode == 2 and result['self_check'] == 'matched', result
    assert Path(result['evidence']).is_file()
    assert not (Path(result['tool_call_dir']) / 'training-repro-export').exists()


def test_ssh_runner_receives_frozen_arrays(snapshot, tmp_path, monkeypatch):
    case_dir = tmp_path / 'frozen'
    training.freeze_case(snapshot / 'snapshot.json', snapshot / 'defect.py', case_dir, device='cuda')
    case = evaluator.load_case(case_dir)
    frozen = evaluator.frozen_files(case_dir, case)
    calls = []

    def remote(scratch, **options):
        calls.append(options['gpu'])
        assert (scratch / 'target.npz').read_bytes() == (snapshot / 'target.npz').read_bytes()
        assert (scratch / 'control.npz').read_bytes() == (snapshot / 'control.npz').read_bytes()
        assert "DEVICE = 'cuda'" in (scratch / 'test_repro.py').read_text()
        return dict(status='ok')

    monkeypatch.setattr(evaluator, '_run_ssh', remote)
    evaluator.run_once(version_path=case_dir / 'impl.py', reference_path=case_dir / case['reference'],
                       test_path=case_dir / case['test'], gate=evaluator.gate_settings(case),
                       inputs=evaluator.bound_inputs(case_dir, frozen), backend='ssh', host='h20', gpu='3')
    assert calls == ['3']


def _snapshot_with(snapshot, **fields):
    """Write a snapshot copy carrying extra fields, and return its path."""
    body = json.loads((snapshot / 'snapshot.json').read_text(encoding='utf-8'))
    body.update(fields)
    path = snapshot / 'snapshot-extra.json'
    path.write_text(json.dumps(body, indent=2) + '\n', encoding='utf-8')
    return path


def test_snapshot_records_optional_model_layer_and_stage(snapshot, tmp_path):
    """计划 §2 要求记模型/层名与阶段；这些字段进冻结元数据，原样可查。"""
    path = _snapshot_with(snapshot, model='llama-7b', layer='layers.0.mlp.down_proj',
                          stage='backward')
    run = tmp_path / 'context'
    result = _mcp(TRAINING_REPRO_TOOL, run_dir=str(run), snapshot=str(path),
                  defect_file=str(snapshot / 'defect.py'))
    assert result['ok'], result
    frozen = json.loads((Path(result['artifact_dir']) / 'snapshot.json').read_text())
    assert (frozen['model'], frozen['layer'], frozen['stage']) == (
        'llama-7b', 'layers.0.mlp.down_proj', 'backward')


def test_snapshot_rejects_unknown_and_unsupported_fields(snapshot, tmp_path):
    """闭集仍然闭着：未知字段要说清是哪些，已知但没实现的阶段也要说清。"""
    unknown = _snapshot_with(snapshot, framework_tag='2.1')
    refused = _mcp(TRAINING_REPRO_TOOL, run_dir=str(tmp_path / 'unknown'),
                   snapshot=str(unknown), defect_file=str(snapshot / 'defect.py'))
    assert refused['error'] == 'training_repro_input_invalid', refused
    assert 'framework_tag' in refused['detail'] and 'model' in refused['detail']

    forward = _snapshot_with(snapshot, stage='forward')
    refused = _mcp(TRAINING_REPRO_TOOL, run_dir=str(tmp_path / 'forward'),
                   snapshot=str(forward), defect_file=str(snapshot / 'defect.py'))
    assert refused['error'] == 'training_repro_input_invalid', refused
    assert 'backward' in refused['detail']


def test_exported_bundle_runs_standalone(snapshot, tmp_path):
    """回归包要能脱离本仓复跑：包里的判定口径与容差跟着包走。"""
    run = tmp_path / 'bundle'
    result = _mcp(TRAINING_REPRO_TOOL, run_dir=str(run), snapshot=str(snapshot / 'snapshot.json'),
                  defect_file=str(snapshot / 'defect.py'))
    assert result['ok'], result
    artifact = Path(result['artifact_dir'])
    for name in ('conftest.py', 'repro_gate.py', 'repro_tolerance.py', 'gate_config.json'):
        assert (artifact / name).is_file(), name
    packaged = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'test_repro.py'],
                              cwd=str(artifact), capture_output=True, text=True, timeout=30)
    # 随包的是**缺陷版**：目标用例必须失败，对照必须通过。
    assert '1 failed, 1 passed' in packaged.stdout, packaged.stdout + packaged.stderr


def test_reference_overflow_is_reported_as_its_own_code(tmp_path):
    """量级装不下精度时，报错要归因到参考实现，而不是记成「缺陷版出错」。"""
    root = tmp_path / 'overflow'
    root.mkdir()
    weight = (np.arange(1, 13).reshape(4, 3) / 4).astype('float16')
    for name, rows in (('target', 5), ('control', 4)):
        dY = (np.arange(1, 1 + rows * 4).reshape(rows, 4) / 8 * 4000).astype('float16')
        np.savez(root / f'{name}.npz', dY=dY, W=weight)
    body = dict(schema=training.SNAPSHOT_SCHEMA, case_id='fp16-overflow', origin='controlled',
                call_site='demo.linear.backward', step=0, rank=0,
                target='target.npz', control='control.npz')
    (root / 'snapshot.json').write_text(json.dumps(body, indent=2) + '\n', encoding='utf-8')
    (root / 'defect.py').write_text('def kernel(dY, W):\n    return dY @ W\n', encoding='utf-8')
    result = _mcp(TRAINING_REPRO_TOOL, run_dir=str(tmp_path / 'run'),
                  snapshot=str(root / 'snapshot.json'), defect_file=str(root / 'defect.py'))
    assert result['error'] == 'training_repro_reference_overflow', result
    assert 'fp32' in result['detail']
    # 归因必须落到参考实现，不能还写着「缺陷版的结局是 error」。
    assert all('参考实现溢出' in reason for reason in result['reasons']), result['reasons']
    assert all('ReferenceOverflow' in reason for reason in result['reasons']), result['reasons']
    assert Path(result['evidence']).is_file()
