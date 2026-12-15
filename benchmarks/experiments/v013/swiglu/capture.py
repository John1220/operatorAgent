"""Capture both inputs of the first MLP at each phase, before merging projections."""
import hashlib
import json
import sys
from pathlib import Path

import torch

from projection import compare, rms


@torch.inference_mode()
def capture(path, digest):
    if hashlib.sha256(Path('candidate.py').read_bytes()).hexdigest() != digest:
        raise ValueError('RMSNorm drift')
    from candidate import kernel
    compare.kernel = kernel
    torch.set_num_threads(1)
    model, ids, norms = rms.load(path)
    compare.install(norms, 'agent')
    results = {}
    for length, layer in [(128, 0), (1024, 0), (4096, 0), (1792, 19)]:
        m = model.model.layers[layer].mlp
        values = []
        def hook(mod, inputs, out):
            values.append(out.detach().cpu())
        handles = [p.register_forward_hook(hook) for p in (m.gate_proj, m.up_proj)]
        y, cache = rms.step(model, ids[:, :length])
        rms.step(model, y.argmax(-1, keepdim=True), cache)
        for h in handles:
            h.remove()
        assert len(values) == 4
        for i, phase in enumerate(('prefill', 'decode')):
            gate, up = values[2*i:2*i+2]
            assert gate.shape == up.shape == (1, length if not i else 1, 6144)
            assert gate.dtype == up.dtype == torch.bfloat16
            file = Path(f'{length}-{phase}.pt')
            torch.save((gate, up), file)
            results[file.name] = dict(layer=layer, shape=list(gate.shape),
                                      digest=hashlib.sha256(file.read_bytes()).hexdigest())
        del cache
    Path('captures.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    capture(*sys.argv[1:])
