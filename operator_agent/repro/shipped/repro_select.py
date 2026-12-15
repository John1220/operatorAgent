"""选样：挑出**触发**差异的样本与**通过**的对照。

## 为什么这一份代码有两个住处

选样要在**要复现的那台设备**上做：要求 CUDA 输入的候选在 CPU 上根本进不了算子，
而 CPU 与 GPU 的数值并不相同 ——「在 CPU 上触发」不等于「在目标卡上触发」。

于是选样有两处调用方：

* 进程内（`operator_agent.repro.capture.select_samples`）：本机就是目标设备；
* 远端（下发到目标卡）：作为 `repro_select.py` 跑在那张卡上。

**判据只有这一份代码**：两处调用的是同一个 `select()`，尺子（`repro_tolerance`）
与参考实现（`reference.py`）都是**按字节**带过去的。不在这里另写一份「远端版选样」——
那种副本迟早会与进程内那一份漂移，而漂移的后果是「选样说触发、导出说不触发」。

## 它报什么

哪几条样本触发、哪几条通过、选了哪一条做目标与对照、每条的 sha256。
**不报**期望值本身 —— 判定的尺子与参考都在评测侧，不进选样的回包。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import numpy as np

SCHEMA = 'training-repro-selection-v1'


class SelectionError(ValueError):
    """选样这一步出了问题 —— 不是被测算子的错。"""


def _load_kernel(path):
    """加载缺陷版源码，返回它的 `kernel(dY, W)`。"""
    source = Path(path).expanduser()
    spec = importlib.util.spec_from_file_location('captured_defect', source)
    if spec is None or spec.loader is None:
        raise SelectionError(f'Cannot load a kernel module from {source}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernel = getattr(module, 'kernel', None)
    if not callable(kernel):
        raise SelectionError(f'{source} does not define a callable kernel(dY, W)')
    return kernel


def _to_numpy(value):
    if hasattr(value, 'detach'):
        return value.detach().to('cpu').numpy()
    return np.asarray(value)


def _device_tensors(dy, weight, device):
    """把样本放到目标设备上。

    `device=None` / `'cpu'` → 仍是 numpy 数组；`'cuda'` → 那张卡上的 torch 张量。
    """
    if device in (None, 'cpu'):
        return dy, weight
    import torch

    if not torch.cuda.is_available():
        raise SelectionError(f'CUDA is not available; cannot select samples on {device}.')
    return torch.from_numpy(dy).to(device), torch.from_numpy(weight).to(device)


def _call_kernel(kernel, dy, weight, backend):
    """按选定后端调用缺陷版。

    缺陷版可能是按 numpy 写的（CPU 用例），也可能是按 torch 写的（真机用例）。
    这里先试一个后端，失败就换另一个 —— 选样这一步不该要求用户为了选样本去改核。
    """
    if backend == 'torch':
        import torch

        return kernel(dy if isinstance(dy, torch.Tensor) else torch.from_numpy(dy),
                      weight if isinstance(weight, torch.Tensor) else torch.from_numpy(weight))
    return kernel(dy, weight)


def _detect_backend(kernel, dy, weight, device=None):
    """试出缺陷版能吃哪种输入。

    指定了目标设备时**只**在那台设备上试：候选要 CUDA 输入，就不给它退回 CPU 的
    机会 —— 退回去等于换了一条路径，选出来的样本未必在目标卡上触发。
    """
    errors = []
    if device not in (None, 'cpu'):
        tensors = _device_tensors(dy, weight, device)
        try:
            _call_kernel(kernel, tensors[0], tensors[1], 'torch')
            return 'torch'
        except Exception as error:  # noqa: BLE001 — 这里的目的就是把失败说清楚
            raise SelectionError(f'The defect kernel does not run on {device}: '
                                 f'{type(error).__name__}: {error}')
    for backend in ('numpy', 'torch'):
        try:
            _call_kernel(kernel, dy, weight, backend)
            return backend
        except Exception as error:  # noqa: BLE001 — 换后端是这里的目的
            errors.append(f'{backend}: {type(error).__name__}: {error}')
    raise SelectionError('The defect kernel does not run on numpy or torch input: '
                         + '; '.join(errors))


def read_capture(capture_dir):
    """读采集目录，返回 (capture, samples)。样本的摘要要与采集时记下的一致。"""
    directory = Path(capture_dir)
    capture_path = directory / 'capture.json'
    if not capture_path.is_file():
        raise SelectionError(f'{capture_path} is missing; run LinearBackwardCapture.write() first.')
    capture = json.loads(capture_path.read_text(encoding='utf-8'))
    entries = capture.get('samples') or []
    if len(entries) < 2:
        raise SelectionError('Need at least two samples: one to trigger and one to pass.')
    loaded = []
    for entry in entries:
        raw = (directory / entry['path']).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        recorded = entry.get('sha256')
        if recorded and recorded != digest:
            raise SelectionError(
                f'{entry["path"]} does not match the digest recorded at capture time '
                f'({recorded[:12]}… vs {digest[:12]}…); the sample was replaced after capture.')
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            loaded.append((entry, archive['dY'], archive['W'], digest))
    return capture, loaded


def select(capture_dir, defect_file, *, tolerance, reference, device=None,
           atol=None, rtol=None, rho=None):
    """用缺陷版逐个试样本，挑出**触发**的与**通过**的。

    触发样本的判据与判定层一致：`|a-e| > atol` 且 `|a-e|/(|e|+eps) > rtol`，
    判据由 `tolerance`（那份**按字节**带过来的尺子）给出。挑不出触发样本时如实报错 ——
    这一步不能猜，因为「哪个样本是坏的」正是要交付的事实。

    `device` 指定目标设备（如 `'cuda'`）时，候选与参考都放到那台设备上比较 ——
    要求 CUDA 输入的候选在 CPU 上进不了算子，而 CPU 与 GPU 的数值并不相同。

    返回的是**选样事实**：哪几条触发、哪几条通过、选了哪一条做目标与对照、每条的摘要。
    快照本身由调用方（`capture`）按本地采集元数据拼 —— 快照的字段闭集只有一处定义。
    """
    capture, loaded = read_capture(capture_dir)
    kernel = _load_kernel(defect_file)
    precision = (loaded[0][0].get('dtype') or 'fp32')
    default_atol, default_rtol, default_rho = tolerance.tolerance_for(precision)
    atol = default_atol if atol is None else atol
    rtol = default_rtol if rtol is None else rtol
    rho = default_rho if rho is None else rho
    backend = _detect_backend(kernel, loaded[0][1], loaded[0][2], device)

    triggered, matched = [], []
    for entry, dy, weight, digest in loaded:
        # 候选与参考放在**同一台设备**上：参考走的是同一份字节（shipped/reference.py），
        # 差别只来自设备与精度 —— 那正是选样要认的东西。
        tensors = _device_tensors(dy, weight, device)
        actual = _to_numpy(_call_kernel(kernel, tensors[0], tensors[1], backend))
        expected = _to_numpy(reference(tensors[0], tensors[1]))
        if actual.shape != expected.shape:
            raise SelectionError(
                f'{entry["path"]}: the defect kernel returned {actual.shape}, '
                f'the reference returned {expected.shape}')
        comparable = np.isfinite(expected)
        abs_error = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
        bad, _ = tolerance.compare_arrays(abs_error, np.abs(expected.astype(np.float32)),
                                          atol, rtol, comparable)
        has_nonfinite = bool((~np.isfinite(actual)).any())
        n_bad = int(bad.sum())
        n_compared = int(comparable.sum())
        passed, _ = tolerance.evaluate(n_bad, n_compared, has_nonfinite, rho)
        (matched if passed else triggered).append(entry['path'])

    if not triggered:
        raise SelectionError(
            'No captured sample triggers the defect; capture more steps or check that '
            'the defect version is the one that failed in training.')
    if not matched:
        raise SelectionError(
            'Every captured sample triggers the defect; a passing control is required '
            'so the repro can rule out "this input path in general".')
    digests = {entry['path']: digest for entry, _, _, digest in loaded}
    return dict(schema=SCHEMA, device=device or 'cpu', backend=backend,
                triggered=list(triggered), matched=list(matched),
                target=triggered[0], control=matched[0],
                digests={name: digests[name]
                         for name in list(triggered) + list(matched)},
                capture_id=capture.get('case_id'))


# ── 远端执行 ─────────────────────────────────────────────────────────────────

def _load_flat(name, path):
    """按文件路径加载一个**平铺**的模块（远端目录里的 `repro_tolerance.py` 等）。"""
    source = Path(path)
    spec = importlib.util.spec_from_file_location(name, str(source))
    if spec is None or spec.loader is None:
        raise SelectionError(f'Cannot load {source}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='在目标设备上选样')
    parser.add_argument('--dir', default='.', help='采集目录（capture.json 与样本都在这里）')
    parser.add_argument('--defect', default='defect.py', help='缺陷版 kernel(dY, W) 源码')
    parser.add_argument('--out', default='selection.json', help='选样事实的落盘位置')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    args = parser.parse_args(argv)
    directory = Path(args.dir).resolve()
    try:
        tolerance = _load_flat('repro_tolerance', directory / 'repro_tolerance.py')
        reference_module = _load_flat('reference', directory / 'reference.py')
        facts = select(directory, directory / args.defect, tolerance=tolerance,
                       reference=reference_module.reference, device=args.device)
    except SelectionError as error:
        print(json.dumps({'schema': SCHEMA, 'error': 'selection_failed',
                          'detail': str(error)}, ensure_ascii=False))
        return 1
    (directory / args.out).write_text(
        json.dumps(facts, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
        encoding='utf-8')
    print(json.dumps(facts, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
