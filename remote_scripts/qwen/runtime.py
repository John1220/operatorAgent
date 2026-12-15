"""Inference-only Qwen3-1.7B, with the frozen v0.13 kernels."""
import hashlib
import time
from pathlib import Path
from types import MethodType

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from . import candidate, kernel

TEXT = "在大模型推理中，如何区分计算瓶颈和内存带宽瓶颈？请结合矩阵乘法、注意力和归一化解释。\n"


def measure(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000, result


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def norm(self, x):
    if self.variance_epsilon != 1e-6 or not x.is_contiguous():
        raise ValueError('Unexpected RMSNorm input')
    return candidate.kernel(x.view(-1, x.size(-1)), self.weight).view_as(x)


def activation(gate, up):
    if (gate.shape != up.shape or gate.numel() == 0 or gate.device != up.device or
            any(t.dtype != torch.bfloat16 or not t.is_cuda or not t.is_contiguous()
                for t in (gate, up))):
        raise ValueError('Expected matching contiguous CUDA BF16 tensors')
    return kernel.kernel(gate, up)


class Runtime:
    def __init__(self, path, policy):
        for module, key in [(kernel, 'source_hash'), (candidate, 'rms_sha')]:
            if digest(module.__file__) != policy[key]:
                raise ValueError('Kernel mismatch')
        self.routes = policy['routes']
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True
        ).eval().to('cuda')
        self.ids = self.tokens(TEXT * 200)
        self.layers = [b.mlp for b in self.model.model.layers]
        self.norms = [m for m in self.model.modules() if isinstance(m, Qwen3RMSNorm)]
        if (len(self.norms) != 113 or self.ids.size(1) < 4096 or
                self.model.config._attn_implementation != 'sdpa' or
                any(not p.is_cuda or p.dtype != torch.bfloat16 for p in self.model.parameters())):
            raise ValueError('Unexpected Qwen model or device')

    def tokens(self, text):
        return self.tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids.cuda()

    def pack(self):
        for m in self.layers:
            projections = (m.gate_proj, m.up_proj)
            if any(p.bias is not None for p in projections):
                raise ValueError('Expected bias-free projections')
            m.register_buffer('packed', torch.cat([p.weight for p in projections]), persistent=False)
            for proj, view in zip(projections, m.packed.chunk(2)):
                proj.weight = torch.nn.Parameter(view, requires_grad=False)

    def select(self, arm, n, trace=None):
        route = self.routes.get(str(n), {}) if arm == 'C' else {}

        def forward(m, x):
            phase = 'decode' if x.size(1) == 1 else 'prefill'
            action = route.get(phase) if x.size(0) == 1 and x.size(1) in (1, n) else None
            if trace is not None:
                trace.append(action or 'native')
            if action == 'projection':
                gate, up = torch.nn.functional.linear(x, m.packed).chunk(2, dim=-1)
                return m.down_proj(m.act_fn(gate) * up)
            if action == 'fusion':
                return m.down_proj(activation(m.gate_proj(x), m.up_proj(x)))
            return type(m).forward(m, x)

        for m in self.norms:
            if arm == 'A':
                m.__dict__.pop('forward', None)
            else:
                m.forward = MethodType(norm, m)
        for m in self.layers:
            if route:
                m.forward = MethodType(forward, m)
            else:
                m.__dict__.pop('forward', None)

    def request(self, tokens, steps):
        generated = []

        def step(ids, cache=None):
            out = self.model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            token = out.logits[:, -1].argmax(-1, keepdim=True)
            generated.append(token)
            return token, out.past_key_values

        def decode(state):
            for _ in range(steps):
                state = step(*state)
            return state

        pre, first = measure(lambda: step(tokens))
        dec, last = measure(lambda: decode(first)) if steps else (0, first)
        if not last[0].is_cuda or last[1].get_seq_length() != tokens.size(1)+steps:
            raise ValueError('Invalid output device or cache length')
        return dict(prefill=pre, decode=dec/steps if steps else None, total=pre+dec,
                    token=hashlib.sha256(torch.cat(generated, 1).cpu().numpy().tobytes()).hexdigest(),
                    peak_mib=torch.cuda.max_memory_allocated()/2**20)
