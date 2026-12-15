"""Replicated paired timing and range-limited NCU on verified one-factor variants."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import uuid

from operator_agent.execute import gpu_lease
from operator_agent.execute.profiling.ncu_profile import METRIC_GROUPS, parse_raw_csv
from .baseline import ROOT, PYTHON, NCU, sha
from .variants import variants


def inputs(root):
    sources = {'base': ROOT/'docs/v016/p35_candidate.py'}
    for name, code in variants():
        work = root/name
        source = work/'generated.py'
        if source.read_text() != code:
            raise ValueError('Unexpected change')
        if not json.loads((work/'explore').read_text())['levels'].get('L2'):
            continue
        final = json.loads((work/'final').read_text())
        if not final['levels'].get('L2') or final['source_hash'] != sha(source):
            continue
        for mode, count in [('fresh', 6), ('stress', 2)]:
            probe = json.loads((work/(mode+'.json')).read_text())
            if probe['source_hash'] != sha(source) or len(probe['results']) != count:
                raise ValueError('Invalid probe')
            if any(r['nonfinite'] or r['mismatches'] for r in probe['results']):
                break
        else:
            sources[name] = source
    if len(sources) < 2:
        raise ValueError('No eligible variant')
    return sources


def execute(root, out):
    measure(inputs(root), out, counters=True)


def measure(sources, out, *, counters=False, cache_pair=False, primary_only=False,
            causal=False, sessions=3, first_seed=None):
    if list(sources)[0] != 'base' or not all(name.isascii() and name.isidentifier() for name in sources):
        raise ValueError('Invalid comparison arms')
    out.mkdir(mode=0o700)
    gpu, name = subprocess.check_output(['ssh', 'h20',
        'nvidia-smi -i 2 --query-gpu=uuid,name --format=csv,noheader'], text=True).strip().split(', ')
    device = 'GPU-'+str(uuid.UUID(gpu.removeprefix('GPU-')))
    if name != 'NVIDIA H20':
        raise ValueError('Wrong target')
    owner = uuid.uuid4().hex
    remote = '/data3/operator-work/fa-factor-'+owner
    subprocess.run(['ssh', 'h20', 'mkdir -m700 '+remote], check=True)
    for key, path in sources.items():
        (out/(key+'.py')).write_bytes(path.read_bytes())
    subprocess.run(['scp', '-q', *out.glob('*.py'), Path(__file__).with_name('factor_worker.py'),
                    Path(__file__).with_name('baseline_worker.py'), 'h20:'+remote+'/'], check=True)

    def run(name, cmd):
        print(name, flush=True)
        with (out/name).open('w') as out_file, (out/(name+'.err')).open('w') as err:
            subprocess.run(['ssh', 'h20', f'cd {remote} && export CUDA_VISIBLE_DEVICES={device} && '+cmd],
                           stdout=out_file, stderr=err, check=True, timeout=240)

    keys = list(sources)
    run('identity', 'sha256sum '+' '.join(k+'.py' for k in keys))
    if (out/'identity').read_text().splitlines() != [sha(sources[k])+'  '+k+'.py' for k in keys]:
        raise ValueError('Remote source drift')
    gpu_lease.acquire(out, owner=owner, tool='attention-factors', host='h20',
                      gpu_uuid=device, deadline=time.time()+1800)
    release = True
    try:
        worker = PYTHON+' -I factor_worker.py '
        metrics = ','.join(METRIC_GROUPS['extended'])
        ncu = (NCU+' --profile-from-start off --csv --page raw --print-units base '
               '--cache-control none --clock-control none --metrics '+metrics+' '+worker+'--profile ')
        for i in range(sessions):
            order = keys if i % 2 == 0 else [keys[0], *keys[:0:-1]]
            options = '--primary ' if primary_only else ''
            if causal:
                options += '--causal '
            if first_seed is not None:
                options += f'--seed {int(first_seed)+i} '
            start = time.monotonic()
            run(f'timing{i}.json', worker+options+' '.join(order))
            (out/f'wall{i}.json').write_text(json.dumps(dict(seconds=time.monotonic()-start)))
            if cache_pair:
                run(f'cache{i}.json', worker+'--cache-pair '+' '.join(order))
        for i in range(3 if counters else 0):
            order = keys[i % len(keys):]+keys[:i % len(keys)]
            for c in (0, 1):
                path = f'ncu{i}-{c}'
                run(path+'.csv', ncu+('--causal ' if c else '')+' '.join(order))
                rows = parse_raw_csv((out/(path+'.csv')).read_text(), metric_group='extended')
                if len(rows) != len(keys) or any(r['kernel'] != '_attn_fwd' or r['invalid_metrics'] for r in rows):
                    raise ValueError('Unexpected NCU launch sequence')
                (out/(path+'.json')).write_text(json.dumps(dict(zip(order, rows)), indent=2))
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        release = isinstance(exc, subprocess.CalledProcessError) and exc.returncode != 255
        raise
    finally:
        if release:
            gpu_lease.release(out, owner)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    execute(args.root.resolve(), args.out.resolve())
