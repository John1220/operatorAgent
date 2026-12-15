"""A tiny elementwise expression language. Never import model-supplied Python."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import tempfile


def expression(node):
    if isinstance(node, ast.Name) and node.id in ('g', 'u'):
        return node.id
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return f'({expression(node.left)} * {expression(node.right)})'
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and len(node.args) == 1 and not node.keywords):
        arg = expression(node.args[0])
        if node.func.id == 'bf16':
            return f'({arg}).to(tl.bfloat16).to(tl.float32)'
        if node.func.id == 'sigmoid':
            return f'tl.sigmoid({arg})'
    raise ValueError('Only g, u, *, sigmoid(x), bf16(x) are allowed')


def render(recipe):
    if set(recipe) != {'expr', 'block', 'warps'}:
        raise ValueError('Invalid candidate fields')
    expr, block, warps = (recipe[k] for k in ('expr','block','warps'))
    if (type(expr) is not str or len(expr) > 100 or type(block) is not int or type(warps) is not int
            or block not in (512, 1024, 2048, 4096) or warps not in (4, 8)):
        raise ValueError('Invalid launch or expression')
    formula = expression(ast.parse(expr, mode='eval').body)
    return f"""import torch
import triton
import triton.language as tl


@triton.jit
def fused(G, U, Y, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    g = tl.load(G + idx, mask, 0.).to(tl.float32)
    u = tl.load(U + idx, mask, 0.).to(tl.float32)
    y = {formula}
    tl.store(Y + idx, y.to(tl.bfloat16), mask)


def kernel(gate, up):
    y = torch.empty_like(gate)
    n = gate.numel()
    fused[(triton.cdiv(n, {block}),)](gate, up, y, n, BLOCK={block}, num_warps={warps})
    return y
"""


def compile_candidate(recipe, sha):
    source = render(recipe).encode()
    if hashlib.sha256(source).hexdigest() != sha:
        raise ValueError('Candidate digest mismatch')
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/'candidate.py'
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location('swiglu_'+sha, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.kernel
