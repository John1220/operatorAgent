"""Turn a captured Linear backward input pair into a portable repro case."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from ..core.run_layout import write_once_artifact
from ..core.tolerance import tolerance_for
from . import binding, evaluator

SNAPSHOT_SCHEMA = 'training-repro-snapshot-v1'
FROZEN_SNAPSHOT_SCHEMA = 'training-repro-frozen-snapshot-v1'
SNAPSHOT_FIELDS = {'schema', 'case_id', 'origin', 'call_site', 'step', 'rank', 'target', 'control'}
#: 可选字段。计划 §2 要求快照记「模型或层名」与「前向或反向阶段」——这几项是采集端
#: 唯一能补上的上下文。仍然是**闭集**：不在表里的字段一律拒绝，免得采集端随手塞的
#: 东西悄悄改变冻结身份。
#:
#: `framework_version` / `param_name` / `batch_size` 是真实训练采集会带上的三项：
#: 前两个用于把用例接回具体的那次训练，第三个记录捕获时的批大小。
OPTIONAL_SNAPSHOT_FIELDS = {'model', 'layer', 'stage',
                             'framework_version', 'param_name', 'batch_size',
                             'sample_sha256'}
#: 这些可选字段不要求是字符串 —— `batch_size` 是整数，`sample_sha256` 是摘要映射。
OPTIONAL_INTEGER_FIELDS = {'batch_size'}
#: 采集端记下的样本摘要。冻结阶段据此复核「冻结进去的正是采集时那一份」——
#: 否则样本在采集之后被换掉，快照仍会顶着原来那一次训练的 step/rank。
OPTIONAL_DIGEST_FIELDS = {'sample_sha256'}
#: 当前只实现反向阶段的 Linear dX（`dX = dY @ W`）。前向阶段要的是另一份参考与另一套
#: 判据，不能靠改一个标签糊过去。
SNAPSHOT_STAGES = ('backward',)
#: 参考实现溢出时抛的**专属异常类名**。上层靠它把「参考装不下」与「缺陷版出错」
#: 分开 —— 两者在用例里都是 error，但归因完全不同。用类名而不是一句提示文字，
#: 是因为判定链路只把异常摘要（最后一行）传上来，文字可能被截断。
REFERENCE_OVERFLOW = 'ReferenceOverflow'
_PRECISIONS = {np.dtype('float16'): 'fp16', np.dtype('float32'): 'fp32'}
_TEST_NAME = 'test_repro.py'
_TEST_CLASS = 'LinearDxRepro'
#: 参考实现是**独立单文件**（`shipped/reference.py`）：冻结时按字节拷进 case 目录，
#: 选样时直接 import 它。两边是同一份字节，不是「看起来一样」的两份实现 ——
#: 采集选样与最终判定因此不会漂移。这里也不需要 exec：包里没有进程内 exec 了。
_REFERENCE_FILE = binding.REFERENCE_SOURCE
_TEST_BODY = '''

def _inputs(label):
    name, digest = INPUT_FILES[label]
    raw = Path(__file__).with_name(name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'Captured input changed: {name}')
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        inputs = {name: archive[name] for name in ('dY', 'W')}
    if DEVICE == 'cuda':
        import torch
        inputs = {name: torch.from_numpy(value).to('cuda:0') for name, value in inputs.items()}
    return inputs


class LinearDxRepro(unittest.TestCase):
    def test_target(self):
        repro_gate.assert_kernel_matches(inputs=_inputs('target'), label='target')

    def test_control(self):
        repro_gate.assert_kernel_matches(inputs=_inputs('control'), label='control')
'''


def _is_hex(value):
    return all(character in '0123456789abcdef' for character in value)


def _snapshot(path):
    snapshot = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(snapshot, dict) or snapshot.get('schema') != SNAPSHOT_SCHEMA:
        raise evaluator.CaseError(f'Expected {SNAPSHOT_SCHEMA} with fields {sorted(SNAPSHOT_FIELDS)}')
    missing = SNAPSHOT_FIELDS - set(snapshot)
    unknown = set(snapshot) - SNAPSHOT_FIELDS - OPTIONAL_SNAPSHOT_FIELDS
    if missing or unknown:
        raise evaluator.CaseError(
            f'Snapshot fields are wrong: missing {sorted(missing)}, unknown {sorted(unknown)}; '
            f'optional fields are {sorted(OPTIONAL_SNAPSHOT_FIELDS)}')
    for name in ('case_id', 'call_site', 'target', 'control'):
        if not isinstance(snapshot[name], str) or not snapshot[name].strip():
            raise evaluator.CaseError(f'{name} must be a nonempty string')
    for name in ('model', 'layer', 'framework_version', 'param_name'):
        if name in snapshot and (not isinstance(snapshot[name], str) or not snapshot[name].strip()):
            raise evaluator.CaseError(f'{name} must be a nonempty string')
    if ('batch_size' in snapshot
            and (type(snapshot['batch_size']) is not int or snapshot['batch_size'] < 0)):
        raise evaluator.CaseError('batch_size must be a nonnegative integer')
    if 'sample_sha256' in snapshot:
        digests = snapshot['sample_sha256']
        if not isinstance(digests, dict) or set(digests) != {'target', 'control'}:
            raise evaluator.CaseError('sample_sha256 must name exactly target and control')
        for role in ('target', 'control'):
            value = digests[role]
            if not isinstance(value, str) or len(value) != 64 or not _is_hex(value):
                raise evaluator.CaseError(f'sample_sha256[{role}] must be a sha256 hex digest')
    if snapshot['origin'] not in ('captured', 'controlled'):
        raise evaluator.CaseError('origin must be captured or controlled')
    if any(type(snapshot[name]) is not int or snapshot[name] < 0 for name in ('step', 'rank')):
        raise evaluator.CaseError('step and rank must be nonnegative integers')
    stage = snapshot.get('stage', SNAPSHOT_STAGES[0])
    if stage not in SNAPSHOT_STAGES:
        raise evaluator.CaseError(
            f'stage must be one of {list(SNAPSHOT_STAGES)}; '
            'a forward-stage case needs its own reference and gate')
    return snapshot, stage


def _sample(root, name):
    relative = Path(name)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or relative.suffix != '.npz':
        raise evaluator.CaseError('Sample paths must be .npz files relative to the snapshot directory')
    raw = path.read_bytes()
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            if sorted(archive.files) != ['W', 'dY']:
                raise evaluator.CaseError(f'{name} must contain exactly dY and W')
            inputs = {key: archive[key] for key in ('dY', 'W')}
    except evaluator.CaseError:
        raise
    except (OSError, ValueError, TypeError, EOFError, zipfile.BadZipFile) as exc:
        raise evaluator.CaseError(f'Cannot read numeric arrays from {name}: {exc}') from exc
    for key, array in inputs.items():
        if (array.ndim != 2 or not array.size or array.dtype not in _PRECISIONS
                or not array.flags.c_contiguous or not np.isfinite(array).all()):
            raise evaluator.CaseError(f'{name}: {key} must be a nonempty, finite, C-contiguous FP16/FP32 matrix')
    dy, weight = inputs['dY'], inputs['W']
    if dy.dtype != weight.dtype or dy.shape[1] != weight.shape[0]:
        raise evaluator.CaseError(f'{name}: use matching dtypes and shapes dY[M,O], W[O,I]')
    tensors = {key: dict(shape=list(array.shape), dtype=str(array.dtype),
                         stride=[stride // array.itemsize for stride in array.strides])
               for key, array in inputs.items()}
    return raw, tensors, _PRECISIONS[dy.dtype]


def _test_source(device, input_files):
    return ('import hashlib\nimport io\nfrom pathlib import Path\nimport unittest\n\n'
            'import numpy as np\nimport repro_gate\n\n'
            f'DEVICE = {device!r}\nINPUT_FILES = {input_files!r}\n' + _TEST_BODY)


def _json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def freeze_case(snapshot_path, defect_file, destination, *, device):
    """Freeze captured values, a built-in reference and the exact test before dispatch.

    冻结出来的目录是**自包含**的：除了输入、参考和测试，还带着判定口径
    （`repro_gate.py` + `repro_tolerance.py` + `gate_config.json`）与 `conftest.py`。
    拿到这个目录的人可以直接 `pytest test_repro.py` 复跑，不必先装本仓 —— 计划 §5
    说的「可交接的回归包」是这句承诺的兑现方式。这些文件同样进 `frozen_files`，
    所以「包里的尺子和评测器用的是同一把」是可对账的事实，不是声称。
    """
    if device not in ('cpu', 'cuda'):
        raise evaluator.CaseError('device must be cpu or cuda')
    source = Path(snapshot_path).expanduser().resolve()
    snapshot, stage = _snapshot(source)
    defect = Path(defect_file).expanduser().read_bytes()
    if not defect.decode('utf-8').strip():
        raise evaluator.CaseError('defect_file must contain a Python kernel')
    files = {'impl.py': defect}
    samples, input_files, precisions = {}, {}, set()
    digests = snapshot.get('sample_sha256') or {}
    for label in ('target', 'control'):
        filename = f'{label}.npz'
        raw, tensors, precision = _sample(source.parent, snapshot[label])
        digest = hashlib.sha256(raw).hexdigest()
        # 采集端记下的摘要要在这里复核：样本在采集之后被换掉过，就不能让它冒充
        # 那一次训练 —— 快照仍会顶着原来的 step/rank 与 call_site。
        expected_digest = digests.get(label)
        if expected_digest and expected_digest != digest:
            raise evaluator.CaseError(
                f'The {label} sample does not match the digest recorded at capture time '
                f'({expected_digest[:12]}… vs {digest[:12]}…); the sample was replaced '
                'after it was captured.')
        files[filename] = raw
        samples[label] = dict(path=filename, sha256=digest, tensors=tensors)
        input_files[label] = (filename, digest)
        precisions.add(precision)
    if len(precisions) != 1 or files['target.npz'] == files['control.npz']:
        raise evaluator.CaseError('Use separate target and control samples with the same precision')
    precision = precisions.pop()
    metadata = {key: snapshot[key] for key in ('case_id', 'origin', 'call_site', 'step', 'rank')}
    metadata.update(schema=FROZEN_SNAPSHOT_SCHEMA, operator='linear_dx', stage=stage,
                    device=device, precision=precision, inputs=samples)
    for name in OPTIONAL_SNAPSHOT_FIELDS:
        if name in snapshot:
            metadata[name] = snapshot[name]
    files.update({'snapshot.json': _json(metadata),
                  'reference.py': Path(_REFERENCE_FILE).read_bytes(),
                  _TEST_NAME: _test_source(device, input_files).encode('utf-8'),
                  'conftest.py': binding.CONFTEST.encode('utf-8'),
                  'repro_gate.py': Path(binding.SOURCES['repro_gate.py']).read_bytes(),
                  'repro_tolerance.py': Path(binding.SOURCES['repro_tolerance.py']).read_bytes()})
    atol, rtol, rho = tolerance_for(precision)
    gate_config = dict(precision=precision, task_max_error=None, atol=atol, rtol=rtol, rho=rho)
    files['gate_config.json'] = _json(gate_config)
    case = dict(schema=evaluator.CASE_SCHEMA, case_id=snapshot['case_id'],
                versions={'defect': 'impl.py'}, reference='reference.py', test=_TEST_NAME,
                target_tests=[f'{_TEST_NAME}::{_TEST_CLASS}::test_target'],
                control_tests=[f'{_TEST_NAME}::{_TEST_CLASS}::test_control'],
                repeats=evaluator.MIN_REPEATS,
                gate=dict(precision=precision, atol=atol, rtol=rtol, rho=rho),
                frozen_files={name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()})
    files['evaluator.json'] = _json(case)
    destination = Path(destination)
    destination.mkdir(mode=0o700)
    for name, raw in files.items():
        write_once_artifact(destination / name, raw)
    return hashlib.sha256(files['evaluator.json']).hexdigest()
