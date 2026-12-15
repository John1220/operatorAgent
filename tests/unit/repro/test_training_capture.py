"""Exercise the capture adapter: hook a real backward, select samples, import the snapshot."""
import json
from pathlib import Path

import numpy as np
import pytest

from operator_agent.app.tool_calls import TRAINING_REPRO_TOOL
from operator_agent.repro import capture, evaluator, training

torch = pytest.importorskip('torch')

_DEFECT = '''def kernel(dY, W):
    result = dY @ W
    if dY.shape[0] % 4:
        result[-1] = 0
    return result
'''
_FIX = '''def kernel(dY, W):
    return dY @ W
'''


def _model():
    torch.manual_seed(0)
    layer = torch.nn.Linear(6, 4, bias=False)
    return torch.nn.Sequential(torch.nn.Linear(4, 6), layer), layer


def _capture(directory, *, dtype=torch.float32, batches=(5, 4, 6, 4)):
    model, layer = _model()
    layer = layer.to(dtype)
    model = model.to(dtype)
    with capture.LinearBackwardCapture(layer, layer='layers.1', max_samples=len(batches)) as recorder:
        for step, batch in enumerate(batches):
            recorder.set_context(step=100 + step, rank=0)
            model(torch.randn(batch, 4, dtype=dtype)).pow(2).sum().backward()
    return recorder.write(directory, case_id='real-dx', call_site='model.layers.1.backward',
                          model='demo-net', framework_version=f'torch-{torch.__version__}',
                          param_name='layers.1.weight')


def _mcp(name, **arguments):
    import subprocess
    import sys

    request = dict(jsonrpc='2.0', id=1, method='tools/call',
                   params=dict(name=name, arguments=arguments))
    closed = subprocess.run([sys.executable, '-m', 'operator_agent.app.mcp_server'],
                            input=json.dumps(request) + '\n', capture_output=True,
                            text=True, timeout=45)
    assert closed.returncode == 0, closed.stderr
    return json.loads(json.loads(closed.stdout)['result']['content'][0]['text'])


def test_capture_records_the_real_backward_input_pair(tmp_path):
    """抓到的必须是训练里真正参与 matmul 的那两个量，布局不做翻译。"""
    written = _capture(tmp_path / 'capture')
    assert written['schema'] == capture.CAPTURE_SCHEMA
    assert written['model'] == 'demo-net' and written['layer'] == 'layers.1'
    assert written['param_name'] == 'layers.1.weight'
    assert [entry['step'] for entry in written['samples']] == [100, 101, 102, 103]
    for entry in written['samples']:
        with np.load(tmp_path / 'capture' / entry['path'], allow_pickle=False) as archive:
            dy, weight = archive['dY'], archive['W']
        # dY[M,O] 与 W[O,I]：PyTorch Linear 的布局原样保留。
        assert dy.shape[1] == weight.shape[0] == 4
        assert weight.shape[1] == 6
        assert dy.dtype == weight.dtype == np.dtype('float32')
        assert entry['batch_size'] == dy.shape[0]


def test_capture_keeps_fp16_precision(tmp_path):
    written = _capture(tmp_path / 'fp16', dtype=torch.float16)
    assert written['samples'][0]['dtype'] == 'fp16'
    with np.load(tmp_path / 'fp16' / written['samples'][0]['path'], allow_pickle=False) as archive:
        assert archive['dY'].dtype == np.dtype('float16')


def test_capture_unifies_mixed_precision_to_the_gradient_dtype(tmp_path):
    """autocast 下梯度是 fp16、权重是 fp32，但算子相乘的是**都降到 fp16** 的那一份。

    抓成 fp32 就抓错了口径 —— 复现出来的不是训练里真正算过的那次乘法。
    原始 dtype 要留在采集元数据里，来源不丢。
    """
    recorder = capture.LinearBackwardCapture.__new__(capture.LinearBackwardCapture)
    recorder.samples = [dict(dY=torch.randn(5, 4, dtype=torch.float16),
                             W=torch.randn(4, 6, dtype=torch.float32), step=7, rank=0)]
    recorder.layer = 'layers.1'
    recorder.max_samples = 4
    recorder.rank = 0
    recorder.step = 7
    written = recorder.write(tmp_path / 'mixed', case_id='mixed', call_site='layers.1.backward')
    entry = written['samples'][0]
    assert entry['dtype'] == 'fp16'
    assert entry['captured_dtypes'] == {'dY': 'float16', 'W': 'float32'}
    with np.load(tmp_path / 'mixed' / entry['path'], allow_pickle=False) as archive:
        assert archive['dY'].dtype == np.dtype('float16')
        assert archive['W'].dtype == np.dtype('float16')


def test_capture_refuses_precisions_outside_this_stage(tmp_path):
    recorder = capture.LinearBackwardCapture.__new__(capture.LinearBackwardCapture)
    recorder.samples = [dict(dY=torch.randn(5, 4, dtype=torch.bfloat16),
                             W=torch.randn(4, 6, dtype=torch.bfloat16), step=1, rank=0)]
    recorder.layer = 'layers.1'
    recorder.max_samples = 4
    recorder.rank = 0
    recorder.step = 1
    with pytest.raises(capture.CaptureError, match='FP16/FP32'):
        recorder.write(tmp_path / 'bf16', case_id='bf16', call_site='layers.1.backward')


def test_select_finds_the_triggering_sample_and_a_passing_control(tmp_path):
    """选样不能猜：触发样本必须真的超出容差，对照必须真的通过。"""
    (tmp_path / 'defect.py').write_text(_DEFECT, encoding='utf-8')
    _capture(tmp_path / 'capture')
    result = capture.select_samples(tmp_path / 'capture', tmp_path / 'defect.py')
    # 缺陷版在 batch 不是 4 的倍数时抹掉最后一行。
    assert result['triggered'] == ['sample-000.npz', 'sample-002.npz']
    assert result['matched'] == ['sample-001.npz', 'sample-003.npz']
    assert result['target'] == 'sample-000.npz' and result['control'] == 'sample-001.npz'
    snapshot = json.loads((tmp_path / 'capture' / 'snapshot.json').read_text())
    assert snapshot['origin'] == 'captured'
    assert snapshot['target'] == 'sample-000.npz' and snapshot['control'] == 'sample-001.npz'
    assert snapshot['model'] == 'demo-net' and snapshot['layer'] == 'layers.1'
    assert snapshot['framework_version'].startswith('torch-')
    assert snapshot['param_name'] == 'layers.1.weight'
    assert snapshot['batch_size'] == 5


def test_snapshot_metadata_describes_the_selected_target(tmp_path):
    """元数据必须描述**被选中的那个样本**。

    目标不是采集目录里的第一条时，拿第一条的 step/batch_size 会把用例接回错误的那次
    训练 —— 而这份快照的作用恰恰是「接回那一次」。
    """
    (tmp_path / 'defect.py').write_text(_DEFECT, encoding='utf-8')
    # 批大小顺序让触发样本落在第三条：5(触发) 4(通过) 6(触发) 4(通过)
    _capture(tmp_path / 'capture', batches=(5, 4, 6, 4))
    result = capture.select_samples(tmp_path / 'capture', tmp_path / 'defect.py')
    assert result['target'] == 'sample-000.npz'   # 第一条也触发，所以它是目标
    assert result['control'] == 'sample-001.npz'

    # 现在让第一条**不**触发：目标应落到 sample-002。
    recorder = capture.LinearBackwardCapture.__new__(capture.LinearBackwardCapture)
    recorder.samples = [
        dict(dY=torch.randn(batch, 4), W=torch.randn(4, 6), step=200 + index, rank=3)
        for index, batch in enumerate((4, 4, 6, 4))]
    recorder.layer = 'layers.1'
    recorder.max_samples = 4
    recorder.rank = 3
    recorder.step = 200
    recorder.write(tmp_path / 'later', case_id='later', call_site='layers.1.backward')
    result = capture.select_samples(tmp_path / 'later', tmp_path / 'defect.py')
    assert result['target'] == 'sample-002.npz'
    snapshot = json.loads((tmp_path / 'later' / 'snapshot.json').read_text())
    assert snapshot['step'] == 202, snapshot
    assert snapshot['batch_size'] == 6, snapshot
    assert snapshot['rank'] == 3, snapshot


def test_select_refuses_when_every_sample_triggers(tmp_path):
    """全是触发样本时不能硬凑一个对照 —— 那份回执证明不了任何东西。"""
    (tmp_path / 'defect.py').write_text(_DEFECT, encoding='utf-8')
    _capture(tmp_path / 'capture', batches=(5, 6))
    with pytest.raises(capture.CaptureError, match='Every captured sample'):
        capture.select_samples(tmp_path / 'capture', tmp_path / 'defect.py')


def test_captured_snapshot_is_importable_and_reproduces(tmp_path):
    """真实抓到的快照要能直接进导出链路，并被独立评测器判成 reproduced。"""
    (tmp_path / 'defect.py').write_text(_DEFECT, encoding='utf-8')
    (tmp_path / 'fixed.py').write_text(_FIX, encoding='utf-8')
    _capture(tmp_path / 'capture')
    capture.select_samples(tmp_path / 'capture', tmp_path / 'defect.py')
    result = _mcp(TRAINING_REPRO_TOOL, run_dir=str(tmp_path / 'run'),
                  snapshot=str(tmp_path / 'capture' / 'snapshot.json'),
                  defect_file=str(tmp_path / 'defect.py'))
    assert result['ok'], result
    assert result['origin'] == 'captured'
    artifact = Path(result['artifact_dir'])
    frozen = json.loads((artifact / 'snapshot.json').read_text())
    assert frozen['model'] == 'demo-net' and frozen['batch_size'] == 5

    import subprocess
    import sys

    replay = subprocess.run([sys.executable, '-m', 'operator_agent.repro.evaluate',
                             '--case', str(artifact), '--fix', str(tmp_path / 'fixed.py'),
                             '--output', str(tmp_path / 'evaluation.json'), '--quiet'],
                            capture_output=True, text=True, timeout=60)
    assert replay.returncode == 0, replay.stderr + replay.stdout
    receipt = json.loads((tmp_path / 'evaluation.json').read_text())
    assert receipt['verdict'] == 'reproduced'


def test_select_refuses_a_sample_replaced_after_capture(tmp_path):
    """采集之后样本被换掉，就不能让它冒充那一次训练。

    采集时逐样本记了 sha256，选样却不核对 —— 那份摘要就只是个摆设。
    """
    (tmp_path / 'defect.py').write_text(_DEFECT, encoding='utf-8')
    _capture(tmp_path / 'capture')
    target = tmp_path / 'capture' / 'sample-000.npz'
    target.chmod(0o600)   # 采集产物是只读的；要模拟「被换掉」，先给写权限
    target.write_bytes(target.read_bytes() + b'\x00')
    with pytest.raises(capture.CaptureError, match='does not match the digest'):
        capture.select_samples(tmp_path / 'capture', tmp_path / 'defect.py')


def test_the_snapshot_carries_the_capture_digest_and_freeze_rechecks_it(tmp_path):
    """摘要随快照流到冻结阶段：冻结进去的必须是采集时那一份。"""
    (tmp_path / 'defect.py').write_text(_DEFECT, encoding='utf-8')
    _capture(tmp_path / 'capture')
    capture.select_samples(tmp_path / 'capture', tmp_path / 'defect.py')
    snapshot = json.loads((tmp_path / 'capture' / 'snapshot.json').read_text())
    assert set(snapshot['sample_sha256']) == {'target', 'control'}
    assert all(len(value) == 64 for value in snapshot['sample_sha256'].values())

    target = tmp_path / 'capture' / snapshot['target']
    target.chmod(0o600)
    target.write_bytes(target.read_bytes() + b'\x00')
    with pytest.raises(evaluator.CaseError, match='does not match the digest'):
        training.freeze_case(tmp_path / 'capture' / 'snapshot.json', tmp_path / 'defect.py',
                             tmp_path / 'frozen', device='cpu')


def test_selection_accepts_an_explicit_device(tmp_path):
    (tmp_path / 'defect.py').write_text(_DEFECT, encoding='utf-8')
    _capture(tmp_path / 'capture')
    result = capture.select_samples(tmp_path / 'capture', tmp_path / 'defect.py', device='cpu')
    assert result['device'] == 'cpu'
    assert result['target'] == 'sample-000.npz'
    assert result['control'] == 'sample-001.npz'


_CUDA_ONLY = '''def kernel(dY, W):
    if not dY.is_cuda:
        raise RuntimeError('this kernel requires a CUDA tensor')
    result = dY @ W
    if dY.shape[0] % 4:
        result[-1] = 0
    return result
'''


def test_cuda_only_candidate_refuses_cpu_input(tmp_path):
    (tmp_path / 'defect.py').write_text(_CUDA_ONLY, encoding='utf-8')
    _capture(tmp_path / 'capture')
    with pytest.raises(capture.CaptureError, match='this kernel requires a CUDA tensor'):
        capture.select_samples(tmp_path / 'capture', tmp_path / 'defect.py')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA device')
def test_selection_can_run_on_the_target_device(tmp_path):
    """要求 CUDA 输入的候选在 CPU 上进不了算子 —— 选样必须能在目标设备上做。"""
    (tmp_path / 'defect.py').write_text(_CUDA_ONLY, encoding='utf-8')
    _capture(tmp_path / 'capture')
    result = capture.select_samples(tmp_path / 'capture', tmp_path / 'defect.py', device='cuda')
    assert result['device'] == 'cuda'
    assert result['target'] == 'sample-000.npz'
    assert result['control'] == 'sample-001.npz'
