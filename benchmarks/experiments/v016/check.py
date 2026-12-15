"""Run the additional probe on the sealed H20 candidate."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import uuid

from benchmarks.experiments.v014.audit import final_source, sha
from operator_agent.execute import gpu_lease


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    modes = parser.add_mutually_exclusive_group()
    for mode in ('holdout', 'stress', 'fresh'):
        modes.add_argument('--'+mode, action='store_const', dest='mode', const=mode)
    args = parser.parse_args()
    work = args.work.resolve()
    src = final_source(work/'run')
    if sha(src) != sha(work/'generated.py'):
        raise ValueError('Generated and final sources differ')
    gpu = json.loads((work/'summary.json').read_text())['gpu']
    remote = '/data3/operator-work/probe-' + uuid.uuid4().hex
    subprocess.run(['ssh', 'h20', 'mkdir -m700 '+remote], check=True)
    subprocess.run(['scp', '-q', src, Path(__file__).with_name('probe.py'), 'h20:'+remote+'/'], check=True)
    owner = uuid.uuid4().hex
    gpu_lease.acquire(work, owner=owner, tool='attention-probe', host='h20',
                      gpu_uuid=gpu, deadline=time.time()+360)
    proc = subprocess.run(['ssh', 'h20', f'cd {remote} && CUDA_VISIBLE_DEVICES=GPU-{uuid.UUID(gpu.removeprefix("GPU-"))} '
                           '/data/miniconda3/envs/qwenimage/bin/python3.12 -I probe.py'
                           + (' --'+args.mode if args.mode else '')],
                          stdout=subprocess.PIPE, timeout=300)
    if 0 <= proc.returncode < 255:
        gpu_lease.release(work, owner)
    proc.check_returncode()
    results = json.loads(proc.stdout)
    expected = {'holdout': (1025, 1984, 3072), 'fresh': (1001, 2049, 3584)}.get(
        args.mode, (1024, 1537, 4096))
    pairs = [(1024, False), (1025, False)] if args.mode == 'stress' else [(n, c) for n in expected for c in (False, True)]
    if [(r['length'], r['causal']) for r in results] != pairs:
        raise ValueError('Incomplete probe')
    filename = (args.mode or 'probe') + '.json'
    (work/filename).write_text(json.dumps(dict(source_hash=sha(src), results=results), indent=2))
    return int(any(r['mismatches'] or r['peak_extra_bytes'] >= r['dense_fp16_bytes'] for r in results))


if __name__ == '__main__':
    raise SystemExit(main())
