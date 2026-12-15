"""Untimed native-trajectory replay of every decode step under math SDPA."""
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import compare_rms as experiment
from numeric_gate import compare
from tolerance import compare_arrays


@torch.inference_mode()
def trace(model_path, digest):
    if hashlib.sha256(Path('candidate.py').read_bytes()).hexdigest() != digest:
        raise ValueError('Candidate source mismatch')
    from candidate import kernel
    experiment.kernel = kernel
    rms = experiment.rms
    model, ids, norms = rms.load(model_path)
    report = dict(source_hash=digest, results={})

    def check(name, module, args, ref):
        x, = args
        for arm, fn in [('manual', rms.fused), ('agent', experiment.agent)]:
            metrics = compare(ref, fn(x, module.weight, module.variance_epsilon), compare_arrays)
            row = current[arm]
            row['cases'] += 1
            row['bad_elements'] += metrics['bad_elements']
            row['mismatches'] += metrics['mismatches']
            if metrics['mismatches']:
                row['locations'].append(dict(step=step, module=name, **metrics))

    handles = [m.register_forward_hook(lambda m, a, y, n=n: check(n, m, a, y)) for n, m in norms.items()]
    try:
        with sdpa_kernel(SDPBackend.MATH):
            for length in (128, 1024, 4096):
                current = {k: dict(cases=0, mismatches=0, bad_elements=0, locations=[])
                           for k in ('manual', 'agent')}
                tokens, cache = ids[:, :length], None
                for step in range(33):
                    logits, cache = rms.step(model, tokens, cache)
                    tokens = logits.argmax(-1, keepdim=True)
                if any(row['cases'] != 33*113 for row in current.values()):
                    raise ValueError('Incomplete trajectory')
                report['results'][length] = current
                print(length, [(k, v['mismatches'], v['bad_elements']) for k, v in current.items()])
    finally:
        for handle in handles:
            handle.remove()
    return report


if __name__ == '__main__':
    torch.set_num_threads(1)
    Path('trace.json').write_text(json.dumps(trace(*sys.argv[1:]), indent=2)+'\n')
