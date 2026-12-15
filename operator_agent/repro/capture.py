"""从真实训练步里抓下 Linear 反向的输入对，落到可导入的快照格式。

## 为什么要它

冻结与判定这一侧已经能吃一份 `training-repro-snapshot-v1`，但没人产得出那份快照 ——
真实训练里的 `dY`（Linear 输出的梯度）和 `W`（权重）没有地方留下来。这一层补上那段：
**挂一个钩子把输入对抓下来 → 逐个试出哪个真的触发差异 → 写成快照**。

## 抓的是哪两个量

`nn.Linear` 的反向是 `dX = dY @ W`，其中

* `dY` —— 输出侧的梯度，形状 `[batch, out_features]`；
* `W` —— 权重，形状 `[out_features, in_features]`，正是 PyTorch `Linear` 的布局。

这与 `dX = dY @ W` 的约定一致：算子拿到的是 `dY` 与 `W`，产出 `dX = [batch, in_features]`。
布局不需要在这里翻译 —— 抓到的就是训练里用的那份权重。

## 三段用法

```python
from operator_agent.repro.capture import LinearBackwardCapture

with LinearBackwardCapture(layer_module, layer='layers.0.mlp.down_proj') as capture:
    train_step()                      # 训练照常跑，反向时自动记一笔
    capture.set_context(step=1200, rank=3)
    train_step()

capture.write('/data3/case-a', case_id='llama-dx-1200',
              call_site='llama.layers.0.mlp.down_proj.backward', model='llama-7b')
```

写出来的是一份 **采集目录**（`capture.json` + 若干 `sample-*.npz`），还不是快照 ——
因为「哪个样本触发差异」要拿缺陷版跑过才知道。于是有第三步：

```python
from operator_agent.repro.capture import select_samples

select_samples('/data3/case-a', 'defect.py')     # 写出 snapshot.json / target.npz / control.npz
```

之后这份目录就能直接喂给 `python -m operator_agent training-repro --snapshot ...`。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from ..core import tolerance as tolerance_module
from ..core.run_layout import write_once_artifact
from . import binding, training
from .infra import gpu as gpu_module
from .infra import remote
from .shipped import reference as shipped_reference
from .shipped import repro_select as shipped_select

CAPTURE_SCHEMA = 'training-repro-capture-v1'
_SAMPLE_PREFIX = 'sample-'
_SAMPLE_SUFFIX = '.npz'
_PRECISIONS = {'float16': 'fp16', 'float32': 'fp32'}


class CaptureError(ValueError):
    """采集或选样这一步出了问题 —— 不是被测算子的错。"""


def _as_numpy(value, name):
    """把张量落成 C 连续的 numpy 数组。"""
    if hasattr(value, 'detach'):
        value = value.detach()
    if hasattr(value, 'to'):
        value = value.to('cpu')
    # 精度先判再转：bfloat16 张量转 numpy 会抛 numpy 的 TypeError，
    # 那种报错说不清「本阶段只覆盖 FP16/FP32」，所以这里自己拦。
    label = str(getattr(value, 'dtype', '')).replace('torch.', '')
    if label not in ('float16', 'float32'):
        raise CaptureError(
            f'{name} must be float16 or float32 (this stage covers FP16/FP32 only), '
            f'got {label or type(value).__name__}')
    array = np.asarray(value)
    if array.ndim != 2 or not array.size:
        raise CaptureError(f'{name} must be a nonempty 2-D matrix, got shape {array.shape}')
    if not np.isfinite(array).all():
        raise CaptureError(f'{name} contains nonfinite values')
    return np.ascontiguousarray(array)


class LinearBackwardCapture:
    """在目标 `nn.Linear` 上挂反向钩子，记下每次反向的 `dY` 与 `W`。

    每次反向记一个样本。用 `max_samples` 限制条数（默认 8）——训练步跑多了会把磁盘
    写满，而要用的往往只是头几条。
    """

    def __init__(self, module, *, layer=None, max_samples=8, rank=0):
        if not hasattr(module, 'register_full_backward_hook'):
            raise CaptureError('The target must be a torch module with a backward hook.')
        self.module = module
        self.layer = layer
        self.max_samples = int(max_samples)
        self.rank = int(rank)
        self.step = None
        self.samples = []
        self._handle = None

    # ── 钩子 ─────────────────────────────────────────────────────────────────

    def _hook(self, module, grad_input, grad_output):
        if not grad_output or grad_output[0] is None:
            return
        if len(self.samples) >= self.max_samples:
            return
        gradient = grad_output[0]
        weight = getattr(module, 'weight', None)
        if weight is None:
            raise CaptureError('The target module has no weight to capture.')
        self.samples.append(dict(dY=gradient.detach().clone(), W=weight.detach().clone(),
                                 step=self.step, rank=self.rank))

    def __enter__(self):
        self._handle = self.module.register_full_backward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def set_context(self, *, step=None, rank=None):
        """给**接下来**记下的样本打上 step / rank 标记。"""
        if step is not None:
            self.step = int(step)
        if rank is not None:
            self.rank = int(rank)

    # ── 落盘 ─────────────────────────────────────────────────────────────────

    def write(self, out_dir, *, case_id, call_site, model=None, origin='captured',
              framework_version=None, param_name=None, stage='backward'):
        """把抓到的样本写成一份**采集目录**（还不是快照）。"""
        if not self.samples:
            raise CaptureError('No backward sample was captured.')
        if not isinstance(case_id, str) or not case_id.strip():
            raise CaptureError('case_id must be a nonempty string')
        if not isinstance(call_site, str) or not call_site.strip():
            raise CaptureError('call_site must be a nonempty string')
        destination = Path(out_dir)
        destination.mkdir(parents=True, exist_ok=True)
        entries = []
        for index, sample in enumerate(self.samples):
            dy = _as_numpy(sample['dY'], 'dY')
            weight = _as_numpy(sample['W'], 'W')
            captured_dtypes = dict(dY=str(dy.dtype), W=str(weight.dtype))
            if dy.dtype != weight.dtype:
                # autocast 下输出梯度是 fp16、权重是 fp32，但算子真正相乘的是
                # **两者都降到 fp16** 之后的那一份。所以统一到梯度精度 —— 那是
                # 训练里真正参与 matmul 的类型，而不是权重的存储精度。
                # 原始 dtype 记进采集元数据，来源不丢。
                weight = weight.astype(dy.dtype)
            if dy.shape[1] != weight.shape[0]:
                raise CaptureError(
                    f'sample {index}: dY[batch,{dy.shape[1]}] must match W[{weight.shape[0]},in]')
            name = f'{_SAMPLE_PREFIX}{index:03d}{_SAMPLE_SUFFIX}'
            raw = _npz_bytes(dy, weight)
            write_once_artifact(destination / name, raw)
            entries.append(dict(path=name, sha256=hashlib.sha256(raw).hexdigest(),
                                shape=dict(dY=list(dy.shape), W=list(weight.shape)),
                                dtype=_PRECISIONS.get(str(dy.dtype), str(dy.dtype)),
                                captured_dtypes=captured_dtypes,
                                step=sample['step'], rank=sample['rank'],
                                batch_size=int(dy.shape[0])))
        capture = dict(schema=CAPTURE_SCHEMA, case_id=case_id, origin=origin,
                       call_site=call_site, stage=stage, samples=entries)
        for name, value in (('model', model), ('layer', self.layer),
                            ('framework_version', framework_version),
                            ('param_name', param_name)):
            if value is not None:
                capture[name] = value
        # step 是**每条样本各自的**（见 entries），采集目录这一层只记会话的 rank。
        # 顶层再放一个「第一条样本的 step」会误导 —— 被选中的目标未必是第一条。
        capture['rank'] = entries[0]['rank']
        write_once_artifact(destination / 'capture.json',
                            (json.dumps(capture, ensure_ascii=False, sort_keys=True, indent=2)
                             + '\n').encode('utf-8'))
        return capture


def _npz_bytes(dy, weight):
    import io

    buffer = io.BytesIO()
    np.savez(buffer, dY=dy, W=weight)
    return buffer.getvalue()


def _capture_metadata(directory):
    """采集目录的元数据（不读样本）。"""
    path = Path(directory) / 'capture.json'
    if not path.is_file():
        raise CaptureError(f'{path} is missing; run LinearBackwardCapture.write() first.')
    try:
        capture = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise CaptureError(f'{path} is not readable: {error}') from error
    if not isinstance(capture, dict) or capture.get('schema') != CAPTURE_SCHEMA:
        raise CaptureError(f'{path} is not a {CAPTURE_SCHEMA} file')
    return capture


def _snapshot_from_facts(capture, facts):
    """按选样事实拼出快照。

    快照字段的**闭集**只有 `training` 一处定义：这里不新增字段，也不改名字。

    元数据必须描述**被选中的那个样本**，不是采集目录里的第一条。目标不是第一条时，
    拿第一条的 step/batch_size 会把用例接回错误的那次训练。
    """
    entries = {entry['path']: entry for entry in capture.get('samples') or []}
    target, control = facts['target'], facts['control']
    target_entry = entries.get(target)
    if target_entry is None:
        raise CaptureError(f'selected target {target} is not in the capture manifest')
    snapshot = dict(schema=training.SNAPSHOT_SCHEMA, case_id=capture['case_id'],
                    origin=capture.get('origin', 'captured'),
                    call_site=capture['call_site'],
                    step=int(target_entry.get('step') or 0),
                    rank=int(target_entry.get('rank', capture.get('rank') or 0)),
                    target=target, control=control)
    for name in training.OPTIONAL_SNAPSHOT_FIELDS:
        if name in capture:
            snapshot[name] = capture[name]
    snapshot['batch_size'] = int(target_entry.get('batch_size') or 0)
    # 摘要随快照流下去：冻结阶段据此复核「冻结进去的正是采集时那一份」。
    snapshot['sample_sha256'] = {'target': facts['digests'][target],
                                 'control': facts['digests'][control]}
    return snapshot


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def select_facts(capture_dir, defect_file, *, atol=None, rtol=None, rho=None, device=None):
    """**本机**选样。返回 (capture, facts, snapshot)，不落盘。

    判据只有一份：`shipped/repro_select.py`。进程内与远端跑的是同一段代码、
    同一把尺子（`core/tolerance.py`，按字节带过去）、同一个参考（`shipped/reference.py`）。
    """
    directory = Path(capture_dir)
    try:
        facts = shipped_select.select(directory, defect_file, tolerance=tolerance_module,
                                     reference=shipped_reference.reference, device=device,
                                     atol=atol, rtol=rtol, rho=rho)
    except shipped_select.SelectionError as error:
        raise CaptureError(str(error)) from error
    capture = _capture_metadata(directory)
    return capture, facts, _snapshot_from_facts(capture, facts)


def select_samples(capture_dir, defect_file, *, atol=None, rtol=None, rho=None, device=None):
    """用缺陷版逐个试样本，挑出**触发**的与**通过**的，写成可导入的快照。

    触发样本的判据与判定层一致：`|a-e| > atol` 且 `|a-e|/(|e|+eps) > rtol`。
    挑不出触发样本时如实报错 —— 这一步不能猜，因为「哪个样本是坏的」正是要交付的事实。

    `device` 指定目标设备（如 `'cuda'`）时，候选与参考都放到那台设备上比较 ——
    要求 CUDA 输入的候选在 CPU 上进不了算子，而 CPU 与 GPU 的数值并不相同。

    读档时核对采集时记下的摘要：样本在采集之后被换掉过，就不能让它冒充那一次训练。

    选样要在**目标卡**上做时用 `select_remote_facts` —— 那条路把同一份判据带过去跑。
    """
    directory = Path(capture_dir)
    capture, facts, snapshot = select_facts(directory, defect_file, atol=atol, rtol=rtol,
                                            rho=rho, device=device)
    write_once_artifact(directory / 'snapshot.json', _json_bytes(snapshot))
    return dict(snapshot=snapshot, target=facts['target'], control=facts['control'],
                triggered=facts['triggered'], matched=facts['matched'],
                capture_dir=str(directory), device=facts['device'])


def _select_sources():
    """选样要下发到目标卡的三份文件。**按字节**带过去。"""
    return {'repro_select.py': binding.SELECT_SOURCE,
            'repro_tolerance.py': binding.SOURCES['repro_tolerance.py'],
            'reference.py': binding.REFERENCE_SOURCE}


def select_remote_facts(capture_dir, defect_file, *, device='cuda', host=None, port=None,
                        user=None, key_path=None, remote_python='/usr/bin/python3',
                        remote_root='/data3/repro-select', timeout=300.0, gpu=None):
    """在**远端目标卡**上选样。返回 (capture, facts, snapshot)，不落盘。

    远端只跑那份按字节带过去的判据，跑完把「哪几条触发、哪几条通过、每条的摘要」
    取回来；**快照由本地按采集元数据拼** —— 快照字段的闭集只有一处定义，远端不参与。

    取回来的摘要要与本地样本逐条核对：远端算的是它手上那份字节，对不上就说明材料
    在途中变了，这次选样不算数。
    """
    if device != 'cuda':
        raise CaptureError('Remote selection runs on the target card; use device=cuda.')
    directory = Path(capture_dir)
    capture = _capture_metadata(directory)
    entries = capture.get('samples') or []
    gpu_value, gpu_choice = gpu_module.resolve(gpu, backend='ssh', host=host, port=port,
                                                user=user, key_path=key_path)
    scratch = Path(tempfile.mkdtemp(prefix='repro-select-'))
    try:
        shutil.copyfile(directory / 'capture.json', scratch / 'capture.json')
        for entry in entries:
            shutil.copyfile(directory / entry['path'], scratch / entry['path'])
        shutil.copyfile(Path(defect_file), scratch / 'defect.py')
        for name, source in _select_sources().items():
            shutil.copyfile(source, scratch / name)
        environment = {'CUDA_VISIBLE_DEVICES': gpu_value} if gpu_value else {}
        result = remote.run(scratch, command='repro_select.py --dir . --out selection.json '
                                             '--device cuda',
                            fetch_names=('selection.json',), backend='ssh', host=host,
                            port=port, user=user, key_path=key_path, remote_root=remote_root,
                            remote_python=remote_python, timeout=timeout, env=environment)
        if result.get('status') != 'ok':
            raise CaptureError(f"Remote selection failed: {result.get('reason', '')[:300]}")
        facts = json.loads((scratch / 'selection.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise CaptureError(f'Remote selection could not be read back: {error}') from error
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    # 实际钉在哪张卡上，是**执行事实**：回执要记的是**解析之后**的值，
    # 不是模型传进来的那个字符串（「5」与「GPU-<uuid>」指的是同一张卡，不是两个值）。
    facts['placement'] = {'gpu': gpu_value, 'gpu_choice': gpu_choice, 'host': host}
    for name, digest in (facts.get('digests') or {}).items():
        local = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if local != digest:
            raise CaptureError(
                f'{name} changed between the local capture and the remote selection '
                f'({digest[:12]}… vs {local[:12]}…)')
    snapshot = _snapshot_from_facts(capture, facts)
    return capture, facts, snapshot


def materialize_selection(capture_dir, snapshot, destination):
    """把选中的样本与快照落进 `destination`。

    快照引用的样本是**相对快照目录**的路径，所以样本必须与快照同住 ——
    否则冻结阶段会找不到它们。
    """
    directory = Path(capture_dir)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name in (snapshot['target'], snapshot['control']):
        write_once_artifact(destination / name, (directory / name).read_bytes())
    write_once_artifact(destination / 'snapshot.json', _json_bytes(snapshot))
    return destination

