"""Installed worker. Isolate each cold process with its own cache environment."""
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers
import triton

from .runtime import Runtime, digest, measure


def cold(rt, arm, n):
    rt.select(arm, n)
    durations = []
    starts = []

    def start(**kwargs):
        starts.append(time.perf_counter())

    def end(**kwargs):
        durations.append((time.perf_counter()-starts.pop())*1000)

    hooks = triton.knobs.runtime
    hooks.jit_cache_hook, hooks.jit_post_compile_hook = start, end
    try:
        first = rt.request(rt.ids[:, :n], 32)
    finally:
        hooks.jit_cache_hook = hooks.jit_post_compile_hook = None
    return dict(first=first, repeat=rt.request(rt.ids[:, :n], 32), jit_ms=durations)


@torch.inference_mode()
def main(path, mode, length='0'):
    if sys.version_info[:2] != (3, 12) or 'site-packages' not in Path(__file__).parts:
        raise RuntimeError('Require installed Python 3.12 wheel')
    policy = json.loads(Path('plan.json').read_bytes())
    device = torch.cuda.get_device_properties(0)
    if str(device.uuid) != policy['gpu'] or torch.cuda.device_count() != 1:
        raise ValueError('GPU mismatch')
    torch.set_num_threads(1)
    row = dict(arm=mode, length=int(length), gpu=str(device.uuid), device=device.name,
               python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
               triton=triton.__version__, transformers=transformers.__version__, policy=policy,
               driver=subprocess.check_output(['nvidia-smi','-i','GPU-'+policy['gpu'],
                   '--query-gpu=driver_version,memory.free,utilization.gpu','--format=csv,noheader'],
                   text=True).strip(), affinity=sorted(os.sched_getaffinity(0)), pack_ms=0,
               wheel=digest(next(Path('..').glob('*.whl'))), lease=Path.cwd().parent.name)
    row['load_ms'], rt = measure(lambda: Runtime(path, policy))
    torch.cuda.reset_peak_memory_stats()
    if mode not in ('A', 'B'):
        row['pack_ms'], _ = measure(rt.pack)
    row['pack_peak_mib'] = torch.cuda.max_memory_allocated()/2**20
    row['inputs'] = {n: hashlib.sha256(rt.ids[:, :n].cpu().numpy().tobytes()).hexdigest()
                     for n in (128, 1024, 4096)}
    if mode in ('A', 'B', 'C'):
        cache = Path(os.environ['TRITON_CACHE_DIR'])
        row.update(cache=cache.name, before=len(list(cache.rglob('*.cubin'))))
        row.update(cold(rt, mode, int(length)))
        row['after'] = len(list(cache.rglob('*.cubin')))
    else:
        row['model_files'] = {p.name: digest(p) for p in sorted(Path(path).iterdir())
                              if p.suffix in ('.safetensors', '.json')}
        from .warm import run
        gc.collect()
        gc.disable()
        row['results'] = run(rt, mode)
    with open('results.jsonl', 'a') as f:
        print(json.dumps(row, allow_nan=False), file=f)


if __name__ == '__main__':
    main(*sys.argv[1:])
