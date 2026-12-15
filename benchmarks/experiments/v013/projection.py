"""Paired Qwen3 gate/up experiment. Stage with the same v012 files as hotspots.py."""
import hashlib
import json
import sys
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import compare_rms as compare
import rmsnorm as rms
from qwen_baseline import measure

MIB = 2**20


def merged(self, x):
    gate, up = F.linear(x, self.packed).chunk(2, dim=-1)
    return self.down_proj(self.act_fn(gate) * up)


def adaptive(self, x):
    if x.shape[-2] == 1:
        return merged(self, x)
    return type(self).forward(self, x)


def install(layers, packed, hybrid=False):
    for m in layers:
        if packed:
            m.forward = MethodType(adaptive if hybrid else merged, m)
        else:
            m.__dict__.pop('forward', None)


def pack(layers, hybrid=False):
    for m in layers:
        if (m.gate_proj.bias is not None or m.up_proj.bias is not None
                or m.gate_proj.weight.shape != m.up_proj.weight.shape):
            raise ValueError('Expected equal bias-free projections')
        m.register_buffer('packed', torch.cat([m.gate_proj.weight, m.up_proj.weight]))
        if hybrid:
            # Inference only. Keep both original Linear modules as views into a single buffer.
            for proj, view in zip((m.gate_proj, m.up_proj), m.packed.chunk(2)):
                proj.weight = torch.nn.Parameter(view, requires_grad=False)
                assert proj.weight.is_contiguous()


def inspect_layer(layer, x):
    joint = F.linear(x, layer.packed)
    gate, up = joint.chunk(2, dim=-1)
    report = dict(stride=list(gate.stride()), contiguous=gate.is_contiguous(),
                  views=all(t.untyped_storage().data_ptr() == joint.untyped_storage().data_ptr()
                            for t in (gate, up)),
                  gate_equal=torch.equal(gate, layer.gate_proj(x)),
                  up_equal=torch.equal(up, layer.up_proj(x)))
    for packed in (False, True):
        install([layer], packed)
        layer(x)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            y = layer(x)
            torch.cuda.synchronize()
        if not packed:
            ref = y
        else:
            report['output_equal'] = torch.equal(y, ref)
        report['packed' if packed else 'base'] = {e.key: e.count for e in prof.key_averages()
                                                  if e.key.startswith('aten::')}
    install([layer], False)
    return report


def check(model, layers, tokens, hybrid):
    for packed in (False, True):
        install(layers, packed, hybrid)
        logits = compare.forward_run(model, tokens, True)
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite logits')
        if not packed:
            ref = logits
    return dict(different_logits=int((ref != logits).sum()),
                max_abs=float((ref.float()-logits.float()).abs().max()),
                different_tokens=int((ref.argmax(-1) != logits.argmax(-1)).sum()))


@torch.inference_mode()
def run(path, digest, mode="all"):
    if mode not in ("all", "hybrid"):
        raise ValueError(mode)
    hybrid = mode == "hybrid"
    if hashlib.sha256(Path('candidate.py').read_bytes()).hexdigest() != digest:
        raise ValueError('Candidate drift')
    from candidate import kernel
    compare.kernel = kernel
    torch.set_num_threads(1)
    model, ids, norms = rms.load(path)
    compare.install(norms, 'agent')
    layers = [block.mlp for block in model.model.layers]
    assert len(layers) == 28
    before = torch.cuda.memory_allocated()
    ms, _ = measure(lambda: pack(layers, hybrid))
    report = dict(mode=mode, source_hash=digest, gpu=str(torch.cuda.get_device_properties(0).uuid),
                  torch=torch.__version__, pack_ms=ms, base_mib=before/MIB,
                  extra_mib=(torch.cuda.memory_allocated()-before)/MIB, lengths={})
    for n in (128, 1024, 4096):
        tokens = ids[:, :n]
        row = report['lengths'][n] = dict(pairs=[])
        row['sdpa'] = check(model, layers, tokens, hybrid)
        with sdpa_kernel(SDPBackend.MATH):
            row['math_sdpa'] = check(model, layers, tokens, hybrid)
        for packed in (False, True):
            install(layers, packed, hybrid)
            for _ in range(3):
                compare.forward_run(model, tokens)
        for i in range(12):
            pair = {}
            for arm in ('base', 'packed')[::(-1)**i]:
                install(layers, arm == 'packed', hybrid)
                torch.cuda.reset_peak_memory_stats()
                pair[arm] = compare.forward_run(model, tokens)
                pair[arm]['peak_mib'] = torch.cuda.max_memory_allocated()/MIB
            row['pairs'].append(pair)
        print(n, row['sdpa'], row['math_sdpa'], flush=True)
        Path('projection.json').write_text(json.dumps(report, indent=2))
    if hybrid:
        return
    install(layers, False)
    captured = []
    handle = layers[0].register_forward_pre_hook(lambda mod, args: captured.append(args[0]))
    logits, cache = rms.step(model, ids[:, :1024])
    rms.step(model, logits.argmax(-1, keepdim=True), cache)
    handle.remove()
    report['first_layer'] = [inspect_layer(layers[0], x) for x in captured]
    Path('projection.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    run(*sys.argv[1:])
