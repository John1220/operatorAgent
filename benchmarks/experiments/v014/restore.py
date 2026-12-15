"""Exercise partial fallback and complete removal outside the timing window."""
import json
from pathlib import Path
import sys

import torch
from remote_scripts.qwen.runtime import Runtime


@torch.inference_mode()
def run(model):
    policy = json.loads(Path('plan.json').read_bytes())
    if str(torch.cuda.get_device_properties(0).uuid) != policy['gpu']:
        raise ValueError('GPU mismatch')
    approved = json.loads(Path('approved.json').read_bytes())
    if set(approved) != set(policy['routes']) or any(type(v) is not bool for v in approved.values()):
        raise ValueError('Invalid acceptance map')
    rt = Runtime(model, policy)
    rt.routes = {k: v for k,v in rt.routes.items() if approved[k]}
    tokens = rt.ids[:, :1024]
    reference = rt.request(tokens, 2)['token']
    originals = [m.forward for m in rt.layers+rt.norms]
    rt.pack()
    phases = []
    for n in (1024, 1023, 128, 4096, 1025, 1024):
        trace = []
        rt.select('C', n, trace)
        rt.request(rt.ids[:, :n], 2)
        route = rt.routes.get(str(n), {})
        expected = ([route.get('prefill','native')]*28 + [route.get('decode','native')]*56
                    if route else [])
        if trace != expected:
            raise ValueError('Route mismatch')
        phases.append(dict(n=n, calls=len(trace), fusion=trace.count('fusion'),
                           projection=trace.count('projection')))
    # Exercise a synthetic per-length disable independently of the accepted subset.
    rt.routes = {k:v for k,v in policy['routes'].items() if k != '1024'}
    for n in (1024, 4096):
        rt.select('C', n)
        if sum('forward' in m.__dict__ for m in rt.layers) != (28 if n == 4096 else 0):
            raise ValueError('Partial fallback failed')
        if n == 1024 and rt.request(tokens, 2)['token'] != reference:
            raise ValueError('Partial fallback output mismatch')
    rt.select('A', 0)
    for m in rt.layers:
        for proj in (m.gate_proj, m.up_proj):
            proj.weight = torch.nn.Parameter(proj.weight.clone(), requires_grad=False)
        del m.packed
        if m.gate_proj.weight.untyped_storage().data_ptr() == m.up_proj.weight.untyped_storage().data_ptr():
            raise ValueError('Shared storage after rollback')
    if ([m.forward for m in rt.layers+rt.norms] != originals
            or any(m._forward_hooks for m in rt.model.modules())
            or rt.request(tokens, 2)['token'] != reference):
        raise ValueError('Rollback failed')
    Path('restore.json').write_text(json.dumps(dict(approved=approved, phases=phases, partial=True, restored=True,
                                                    reference=reference), indent=2))


if __name__ == '__main__':
    run(sys.argv[1])
