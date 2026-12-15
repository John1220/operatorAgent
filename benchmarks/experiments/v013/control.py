"""Isolate SDPA repeatability and replay each MLP against identical inputs."""
import hashlib
import json
import sys
from pathlib import Path

import torch

from projection import compare, install, merged, pack, rms


@torch.inference_mode()
def run(path, digest):
    if hashlib.sha256(Path('candidate.py').read_bytes()).hexdigest() != digest:
        raise ValueError('Source drift')
    from candidate import kernel
    compare.kernel = kernel
    torch.set_num_threads(1)
    model, ids, norms = rms.load(path)
    compare.install(norms, 'agent')
    layers = [block.mlp for block in model.model.layers]
    pack(layers)
    report = dict(source_hash=digest, gpu=str(torch.cuda.get_device_properties(0).uuid), lengths={})
    for n in (128, 1024, 4096):
        row = report['lengths'][n] = {}
        tokens = ids[:, :n]
        for arm in ('packed', 'base'):
            install(layers, arm == 'packed')
            a = compare.forward_run(model, tokens, True)
            b = compare.forward_run(model, tokens, True)
            row[arm] = dict(different_logits=int((a != b).sum()),
                            different_tokens=int((a.argmax(-1) != b.argmax(-1)).sum()),
                            max_abs=float((a.float()-b.float()).abs().max()))
        diffs = []

        def replay(module, args, output):
            other = merged(module, args[0])
            diffs.append((other != output).sum())

        handles = [layer.register_forward_hook(replay) for layer in layers]
        try:
            compare.forward_run(model, tokens)
        finally:
            for h in handles:
                h.remove()
        assert len(diffs) == 28*33
        row.update(mlp_calls=len(diffs), different_elements=int(torch.stack(diffs).sum()))
        print(n, row, flush=True)
    Path('control.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    run(*sys.argv[1:])
