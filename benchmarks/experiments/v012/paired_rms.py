"""Head-to-head model timing for two source-bound RMSNorm variants on the card.

Run beside compare_rms.py with the sealed sources as parent.py and candidate.py.
The positional arguments are the local model directory and both SHA-256 digests.
"""
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch

import compare_rms as experiment


@torch.inference_mode()
def compare(model_path, parent_digest, child_digest):
    parent = Path('parent.py').read_bytes()
    child = Path('candidate.py').read_bytes()
    if (hashlib.sha256(parent).hexdigest() != parent_digest
            or hashlib.sha256(child).hexdigest() != child_digest
            or parent.count(b'num_warps=4') != 1
            or parent.replace(b'num_warps=4', b'num_warps=1') != child):
        raise ValueError('Expected the source-bound 4 to 1 warp experiment')
    import candidate
    import parent as original

    model, ids, norms = experiment.rms.load(model_path)
    experiment.install(norms, 'agent')
    output = dict(parent=parent_digest, child=child_digest, gpu=str(torch.cuda.get_device_properties(0).uuid),
                  results={})
    arms = {'four': original.kernel, 'one': candidate.kernel}
    for length in (128, 1024, 4096, 32768):
        tokens = ids.repeat(1, (length + ids.size(1) - 1) // ids.size(1))[:, :length]
        for kernel in arms.values():
            experiment.kernel = kernel
            for _ in range(3):
                experiment.forward_run(model, tokens)
        pairs = []
        for order in (('four', 'one'), ('one', 'four')) * 6:
            pair = {}
            for key in order:
                experiment.kernel = arms[key]
                pair[key] = experiment.forward_run(model, tokens)
            pairs.append(pair)
        summary = {}
        for phase in ('prefill', 'decode'):
            a, b = ([row[k][phase] for row in pairs] for k in arms)
            gains = [100 * (1 - y/x) for x, y in zip(a, b)]
            summary[phase] = dict(four_ms=statistics.median(a), one_ms=statistics.median(b),
                                  reduction_pct=statistics.median(gains), wins=sum(v > 0 for v in gains))
        print(length, summary)
        output['results'][length] = dict(summary=summary, pairs=pairs)
    return output


if __name__ == '__main__':
    torch.set_num_threads(1)
    Path('paired.json').write_text(json.dumps(compare(*sys.argv[1:]), indent=2)+'\n')
