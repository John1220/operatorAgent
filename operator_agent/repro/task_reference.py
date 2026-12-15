"""Portable reference adapters for the built-in host L2 operators."""

from ..decide.reference_contract import PROFILE_FUSED_LN_RESIDUAL, PROFILE_V2

_TORCH_EXPRESSIONS = {
    "matmul": 'values["A"] @ values["B"]',
    "gemm": 'values["A"] @ values["B"]',
    "relu": 'torch.relu(values["X"])',
    "softmax": 'F.softmax(values["X"], dim=-1)',
    "layernorm": 'F.layer_norm(values["X"], values["X"].shape[-1:], '
                 'values.get("weight"), values.get("bias"))',
    "attention": 'F.scaled_dot_product_attention(values["Q"], values["K"], values["V"], '
                 'is_causal=values["causal"])',
}
_NUMPY_EXPRESSIONS = {
    "matmul": 'inputs["A"] @ inputs["B"]',
    "gemm": 'inputs["A"] @ inputs["B"]',
    "relu": 'np.maximum(inputs["X"], 0)',
    "softmax": 'ex / np.sum(ex, axis=-1, keepdims=True)',
    "layernorm": 'normalized * inputs.get("weight", 1) + inputs.get("bias", 0)',
}
_NUMPY_PREPARE = {
    "softmax": '        x = inputs["X"]\n'
               '        ex = np.exp(x - np.max(x, axis=-1, keepdims=True))\n',
    "layernorm": '        x = inputs["X"]\n'
                 '        normalized = (x - np.mean(x, axis=-1, keepdims=True)) / '
                 'np.sqrt(np.var(x, axis=-1, keepdims=True) + 1e-5)\n',
}


def source_for(task, contract):
    if task.source.reference_source:
        return task.source.reference_source
    profile = contract.reference_contract
    if profile is not None and profile.profile == PROFILE_V2:
        return 'from builtin_layernorm import native_layernorm as reference\n'
    if profile is not None and profile.profile == PROFILE_FUSED_LN_RESIDUAL:
        return 'from builtin_fused_layernorm_residual import native_residual_layernorm as reference\n'
    operator = contract.kernel_type
    if operator not in _TORCH_EXPRESSIONS:
        return None
    source = (
        'import numpy as np\n\n'
        'def reference(**inputs):\n'
        '    numpy_inputs = any(isinstance(value, np.ndarray) for value in inputs.values())\n'
    )
    if operator in _NUMPY_EXPRESSIONS:
        source += ('    try:\n'
                   '        import torch\n'
                   '    except ImportError:\n'
                   + _NUMPY_PREPARE.get(operator, '')
                   + f'        return {_NUMPY_EXPRESSIONS[operator]}\n')
    else:
        source += '    import torch\n'
    return source + (
        '    import torch.nn.functional as F\n'
        '    values = {name: torch.from_numpy(np.array(value, copy=True))\n'
        '              if isinstance(value, np.ndarray) else value\n'
        '              for name, value in inputs.items()}\n'
        '    with torch.no_grad():\n'
        f'        result = {_TORCH_EXPRESSIONS[operator]}\n'
        '    return result.cpu().numpy() if numpy_inputs else result\n'
    )
