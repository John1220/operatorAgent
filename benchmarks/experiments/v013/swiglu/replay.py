"""Independent activation replay. Timings are exploratory CUDA event measurements."""
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch
from numeric_gate import compare
from tolerance import compare_arrays


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def elapsed(fn):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for _ in range(20):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)*50


@torch.inference_mode()
def replay(sha, mode):
    if digest('kernel.py') != sha:
        raise ValueError('Source drift')
    from kernel import kernel
    report = dict(source_hash=sha, gpu=str(torch.cuda.get_device_properties(0).uuid), cases={})
    for file, spec in json.loads(Path('captures.json').read_bytes()).items():
        if mode == 'dev' and spec['layer'] != 0:
            continue
        if digest(file) != spec['digest']:
            raise ValueError('Capture drift')
        gate, up = torch.load(file, weights_only=True, map_location='cuda')
        assert list(gate.shape) == list(up.shape) == spec['shape']
        ref = lambda: torch.nn.functional.silu(gate)*up
        fused = lambda: kernel(gate, up)
        expected = ref()
        row = report['cases'][file] = compare(expected, fused(), compare_arrays)
        row['capture_sha256'] = spec['digest']
        if not torch.equal(ref(), expected):
            raise ValueError('Input mutation')
        if 'decode' in file and file != '1024-decode.pt':
            continue
        for _ in range(5):
            ref()
            fused()
        costs = {'ref': [], 'fused': []}
        for i in range(10):
            for name, fn in [('ref', ref), ('fused', fused)][::(-1)**i]:
                costs[name].append(elapsed(fn))
        row['median_us'] = {k: statistics.median(v) for k,v in costs.items()}
        if mode != 'dev':
            row['samples_us'] = costs
    if len(report['cases']) != (6 if mode == 'dev' else 8):
        raise ValueError('Incomplete cases')
    report['ok'] = all(r['bad_elements'] == 0 for r in report['cases'].values())
    Path(mode+'.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    replay(*sys.argv[1:])
