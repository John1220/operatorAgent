"""Independent, deliberately small P2 probes. Labels never enter the repair prompt."""
from pathlib import Path

from benchmarks.kernelbench.run import ROOT
from operator_agent.app.hitl_tools import build_task
from operator_agent.core.contract import freeze_from_task
from operator_agent.core.run_contract import code_hash
from .replay import Fixture


def fixture(name, src, op, precision, *, stride=False, tail=False):
    declaration = dict(operator=op, request=f'{precision} 32x4096 {op} over the last dimension',
                       precision=precision, hardware='nvidia_gpu', dsl='triton', shapes=[[32, 4096]],
                       min_speedup=1.0)
    contract = freeze_from_task(build_task(declaration))
    expected = dict(levels=dict(L1=True, L2=not (stride or tail)), passing_cases=[], failing_cases=[])
    for width, layout, fails in [(32, 'contiguous', tail), (32, 'strided', stride), (33, 'contiguous', tail)]:
        key = f'auto-cols{width}-rows8-{precision}-random-{layout}'
        if fails:
            expected['failing_cases'].append(dict(case_id=key))
        else:
            expected['passing_cases'].append(key)
    case = dict(declaration=declaration, contract_hash=contract.hash, expected=expected,
                origin=dict(source_hash=code_hash(src)))
    return Fixture(name, case, src, contract)


def cases():
    renamed = (ROOT/'tests/fixtures/layernorm_guarded_missing_column_stride.txt').read_text()
    for old, new in [('stride_x', 'source_pitch'), ('cols', 'lane'), ('x_ptr', 'base'),
                     ('anchor', 'origin'), ('_layernorm_kernel', '_standardize')]:
        renamed = renamed.replace(old, new)
    loop = Path(__file__).with_name('p2_loop.py.txt').read_text()
    fixed = (loop.replace('count, pitch, TILE', 'count, pitch, step, TILE')
             .replace('ptr + index,', 'ptr + index * step,')
             .replace('X.stride(0), TILE', 'X.stride(0), X.stride(1), TILE'))
    # Correct addresses, wrong scale in the exponent on non-unit strides.
    scale = fixed.replace('tl.exp(val - top)', 'tl.exp((val - top) * step)')
    # All columns addressed correctly, but padding contributes to the denominator.
    padding = fixed.replace('other=-float("inf")', 'other=0.')
    return [fixture('rename', renamed, 'layernorm', 'fp32', stride=True),
            fixture('loop', loop, 'softmax', 'fp16', stride=True),
            fixture('scale', scale, 'softmax', 'fp16', stride=True),
            fixture('padding', padding, 'softmax', 'fp16', stride=True, tail=True),
            fixture('fixed', fixed, 'softmax', 'fp16')]
