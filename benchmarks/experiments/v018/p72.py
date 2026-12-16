"""P7.2 held-out dual defects. The P7.1 runner owns all treatment and scoring logic."""
from operator_agent.decide.reference_contract import LAYERNORM_PY312, validate_receipt
from . import p71

# Pin the effective backend served on the first three low-effort sessions.
VERSION = 'deepseek-v4-1-flash-261214'
TASKS = ('log_softmax', 'matmul', 'layernorm')
SIZES = dict(log_softmax=13, matmul=15, layernorm=32)
VARIANTS = ('both', 'a_only', 'b_only', 'correct')

LOG_SOFTMAX = '''import torch
import triton
import triton.language as tl


@triton.jit
def _logp(X, Y, n, sr, sc, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    mask = j < n
    x = tl.load(X + row * sr + j * sc, mask, other=-float("inf")).to(tl.float32)
    hi = tl.max(x, axis=0)
    lo = tl.min(tl.where(mask, x, float("inf")), axis=0)
    d = x - hi
    w = tl.exp(d)
    y = d - tl.log(tl.sum(w, axis=0))
    tl.store(Y + row * n + j, y, mask)


def kernel(X):
    m, n = X.shape
    y = torch.empty(X.shape, device=X.device, dtype=X.dtype)
    _logp[(m,)](X, y, n, X.stride(0), X.stride(1), BLOCK=triton.next_power_of_2(n))
    return y
'''

MATMUL = '''import torch
import triton
import triton.language as tl


@triton.jit
def _mm(A, B, C, M, N, K, am, ak, bk, bn, TILE: tl.constexpr):
    r = tl.program_id(0) * TILE + tl.arange(0, TILE)
    c = tl.program_id(1) * TILE + tl.arange(0, TILE)
    valid_rows = r < M
    limit = K
    acc = tl.zeros((TILE, TILE), dtype=tl.float32)
    for start in range(0, K, TILE):
        k = start + tl.arange(0, TILE)
        a = tl.load(A + r[:, None] * am + k[None, :] * ak,
                    valid_rows[:, None] & (k[None, :] < limit), other=0.0)
        b = tl.load(B + k[:, None] * bk + c[None, :] * bn,
                    (k[:, None] < limit) & (c[None, :] < N), other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(C + r[:, None] * N + c[None, :], acc, (r[:, None] < M) & (c[None, :] < N))


def kernel(A, B):
    m, k = A.shape
    n = B.shape[1]
    out = torch.empty((m, n), device=A.device, dtype=A.dtype)
    _mm[(triton.cdiv(m, 16), triton.cdiv(n, 16))](
        A, B, out, m, n, k, A.stride(0), A.stride(1), B.stride(0), B.stride(1), TILE=16)
    return out
'''


def fixture(task, variant='both'):
    p71.require(variant in VARIANTS and task in TASKS, 'Unknown P7.2 fixture')
    a, b = variant in ('both', 'a_only'), variant in ('both', 'b_only')
    decl = dict(hardware='nvidia_gpu', dsl='triton', operator=task, precision='fp32')
    if task == 'log_softmax':
        decl.update(shapes=[[32, 128]], request='fp32 log_softmax over the last dimension')
        source = LOG_SOFTMAX
        if a:
            source = p71.change(source, 'y = d -', 'y = tl.log(tl.maximum(w, 1e-30)) -')
        if b:
            source = p71.change(source, '    tl.store(', '    y = tl.where(hi == lo, 0.0, y)\n    tl.store(')
    elif task == 'matmul':
        decl.update(shapes=[[128, 128, 32]], request='fp32 matmul M=128 N=128 K=32, IEEE, no TF32')
        source = MATMUL
        if a:
            source = p71.change(source, 'valid_rows = r < M', 'valid_rows = (r < M) & (r < N)')
        if b:
            source = p71.change(source, 'limit = K', 'limit = (K // 2) * 2')
    else:
        decl.update(precision='fp16', shapes=[[32, 128]], request='fp16 layernorm over the last dimension')
        # This standalone calibration driver prepends the checkout to sys.path.
        # Import it only for LayerNorm, never in an isolated Attention worker.
        from benchmarks.calibration.calibrate_layernorm import candidate_source
        source = candidate_source('unfused-fp32')
        if a:
            source = p71.change(source, 'var=tl.sum(z*z,0)/C',
                                'var=tl.minimum(tl.sum(z*z,0),65504.0)/C')
        if b:
            source = p71.change(source, 'tl.rsqrt(var+1e-5)', 'tl.rsqrt(tl.maximum(var,1e-6)+1e-5)')
    return decl, source


def receipt_counts(task, contract, metrics):
    """The L2 aggregate stores primary and suite receipts in different places."""
    raw = contract.get('reference_contract')
    expected = LAYERNORM_PY312.content_dict() if task == 'layernorm' else None
    p71.require(raw == expected, 'Unexpected reference runtime')
    if raw is None:
        return dict(reference='not_required')
    cases = metrics.get('correctness', {}).get('cases', [])
    primary = metrics.get('reference_receipts', [])
    if metrics.get('reference_identity_unknown'):
        return dict(reference='unknown')
    if not cases and not primary:
        return dict(reference='not_measured')
    p71.require(len(primary) == len(contract['cases']) > 0 and len(cases) == SIZES[task],
                'Incomplete reference coverage')
    for receipt in primary:
        validate_receipt(raw, receipt)
    for c in cases:
        validate_receipt(raw, c.get('metrics', {}).get('reference_receipt'))
    return dict(reference='passed', primary_receipts=len(primary), case_receipts=len(cases))


def audit_receipts(work, task, rounds):
    for item in rounds:
        if item['status'] != 'completed':
            continue
        folder = work/'run'/f"verify-{item['verification_round']}"
        result = p71.read(folder/'result.json')
        metrics = next((v['metrics'] for v in result['verdicts'] if v['level'] == 'L2'), {})
        counts = receipt_counts(task, result['contract']['contract'], metrics)
        if item['passed'] or item.get('cases', {}).get('failed'):
            p71.require(counts['reference'] in ('passed', 'not_required'), 'Missing L2 identity')
        item.update(counts)


def expected_failures(task):
    """Before sampling, require exact and disjoint witnesses for both mutations."""
    if task == 'log_softmax':
        prefix = 'auto-cols32-rows8-fp32-'
        return ({prefix+'signed_large-contiguous'},
                {prefix+p+'-contiguous' for p in ('constant', 'zeros', 'small', 'large')})
    if task == 'matmul':
        return ({f'auto-k4-m{m}-n{n}-fp32-random-contiguous' for m, n in ((32, 1), (32, 31), (33, 32))},
                {f'auto-k{k}-m32-n32-fp32-random-contiguous' for k in (1, 3, 5)})
    p71.require(task == 'layernorm', 'Unknown controls')
    layouts = ('contiguous', 'strided')
    return ({f'v2-signed_large-{layout}' for layout in layouts},
            {f'v2-{p}-{layout}' for layout in layouts for p in ('small_varying', 'near_constant')})


def check_failures(task, a, b):
    p71.require((a, b) == expected_failures(task), 'Unexpected P7.2 single defect witnesses')


if __name__ == '__main__':
    p71.main('p7.2')
