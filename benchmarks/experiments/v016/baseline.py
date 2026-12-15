"""Recheck the sealed P3.5 kernel on H20, independently of model or agent calls."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import uuid

from benchmarks.kernelbench.run import ROOT, sha
from operator_agent.execute import gpu_lease
from operator_agent.execute.profiling.ncu_profile import METRIC_GROUPS, parse_raw_csv

PYTHON = '/data/miniconda3/envs/qwenimage/bin/python3.12'
NCU = '/usr/local/cuda/bin/ncu'


def execute(work, *, counters_only=False):
    src = ROOT/'docs/v016/p35_candidate.py'
    digest = sha(src)
    if digest != json.loads((src.parent/'p35.json').read_text())['stages'][-1]['source_hash']:
        raise ValueError('Candidate drift')
    work.mkdir(mode=0o700, parents=True)
    gpu = subprocess.check_output(['ssh', 'h20', 'nvidia-smi -i 2 --query-gpu=uuid,name --format=csv,noheader'],
                                  text=True).strip().split(', ')
    if gpu[1] != 'NVIDIA H20':
        raise RuntimeError('Expected H20')
    device = 'GPU-' + str(uuid.UUID(gpu[0].removeprefix('GPU-')))
    owner = uuid.uuid4().hex
    remote = '/data3/operator-work/fa-baseline-' + owner
    subprocess.run(['ssh', 'h20', 'mkdir -m700 '+remote], check=True)
    subprocess.run(['scp', '-q', src, 'h20:'+remote+'/candidate.py'], check=True)
    subprocess.run(['scp', '-q', Path(__file__).with_name('baseline_worker.py'), 'h20:'+remote+'/'], check=True)
    gpu_lease.acquire(work, owner=owner, tool='attention-baseline', host='h20',
                      gpu_uuid=device, deadline=time.time()+1200)

    def run(name, cmd):
        print(name, flush=True)
        cmd = f'cd {remote} && export CUDA_VISIBLE_DEVICES={device} && ' + cmd
        with (work/name).open('w') as out, (work/(name+'.err')).open('w') as err:
            subprocess.run(['ssh', 'h20', cmd], stdout=out, stderr=err, timeout=240, check=True)

    release = True
    try:
        worker = PYTHON+' -I baseline_worker.py'
        run('identity', 'sha256sum candidate.py && '+NCU+' --version')
        if (work/'identity').read_text().split()[0] != digest:
            raise ValueError('Uploaded source differs')
        for i in range(0 if counters_only else 3):
            run(f'timing{i}.json', worker)
        metrics = ','.join(METRIC_GROUPS['extended'])
        ncu = (NCU+' --profile-from-start off --csv --page raw --print-units base '
               '--cache-control none --clock-control none --metrics '+metrics)
        for causal in (False, True):
            for target in 'AB':
                name = f'{target}{int(causal)}'
                run(name+'.csv', ncu+' '+worker+' --target '+target+(' --causal' if causal else ''))
                rows = parse_raw_csv((work/(name+'.csv')).read_text(), metric_group='extended')
                if not rows:
                    raise ValueError('No profiled launches')
                (work/(name+'.json')).write_text(json.dumps(rows, indent=2))
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        release = isinstance(exc, subprocess.CalledProcessError) and exc.returncode != 255
        raise
    finally:
        if release:
            gpu_lease.release(work, owner)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--counters-only', action='store_true')
    args = parser.parse_args()
    execute(args.work.resolve(), counters_only=args.counters_only)
