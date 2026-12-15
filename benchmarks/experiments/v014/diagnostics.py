"""H13 worker. Run in a private directory with one visible GPU and installed Qwen runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import torch

from remote_scripts.qwen.kernel import kernel
from remote_scripts.qwen.runtime import Runtime, digest


@torch.inference_mode()
def run(mode, model, expected):
    plan = json.loads(Path('plan.json').read_bytes())
    gpu = str(torch.cuda.get_device_properties(0).uuid)
    if gpu != plan['gpu'] or torch.cuda.device_count() != 1:
        raise ValueError('GPU drift')
    source = digest(sys.modules[kernel.__module__].__file__)
    if source != plan['source_hash']:
        raise ValueError('Source drift')
    facts = dict(mode=mode, gpu=gpu, source=source)
    if mode in ('base', 'fusion'):
        path = Path('swiglu-4096-prefill.bf16')
        if digest(path) != expected:
            raise ValueError('Capture drift')
        gate, up = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.bfloat16).reshape(
            2, 1, 4096, 6144).cuda()

        def eager():
            return torch.nn.functional.silu(gate)*up

        fn = eager if mode == 'base' else lambda: kernel(gate, up)
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        actual = fn()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        if not torch.equal(actual, eager()):
            raise ValueError('Output mismatch')
        return dict(facts, input_sha=expected, exact=True)

    if mode == 'fallback':
        if any(shutil.which(name) for name in ('ncu', 'nsys')):
            raise ValueError('Missing-profiler fixture still exposes a profiler')
        facts['profiler'] = 'unavailable'
    rt = Runtime(model, plan)
    rt.pack()
    rt.select('C', 1024)
    ids = rt.ids[:, :1024]
    ref = rt.request(ids, 32)
    if mode == 'timeline':
        torch.cuda.cudart().cudaProfilerStart()
    row = rt.request(ids, 32)
    if mode == 'timeline':
        torch.cuda.cudart().cudaProfilerStop()
    if ref['token'] != row['token']:
        raise ValueError('Trajectory mismatch')
    return dict(facts, token=row['token'], input_sha=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('base', 'fusion', 'timeline', 'fallback'))
    parser.add_argument('model')
    parser.add_argument('expected')
    print(json.dumps(run(**vars(parser.parse_args()))))
