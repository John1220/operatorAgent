"""Independent blind L2 checks for P7 through P7.3 attempts without a device receipt. Never change the score."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from . import p7, p71

CAMPAIGNS = {'p7': p7, 'p7.1': p71, 'p7.2': p71, 'p7.3': p71}


def eligible(source, item):
    p7.require(item['status'] == 'completed' and item['kind'] == 'no_device' and not item['device']
               and not item['cases'] and not item['cache'] and p7.sha(source) == item['source'],
               'Only check a sealed candidate missing its device receipt')
    result = p7.read(source.parent/'result.json')
    p7.require(result['route']['route'] == 'hold' and any(
        v['level'] == 'L2' and v['metrics'].get('reference_identity_unknown') for v in result['verdicts']),
        'Not a missing reference')


def check(root, gpu=None):
    phase = p7.read(root/'setup.json')['phase']
    campaign = CAMPAIGNS[phase]
    config, refs = campaign.setup(root)
    checked = {}
    for task in refs:
        for key, arm in config['order'][task].items():
            src = root/'runs'/task/key
            if not (src/'meta.json').exists():
                continue
            row = campaign.audit(src, config, refs[task], task, arm)
            for item in row['rounds']:
                if item['kind'] != 'no_device':
                    continue
                name = f"{task}/{key}/{item['verification_round']}"
                source = src/'run'/f"verify-{item['verification_round']}"/'candidate.py'
                eligible(source, item)
                work = root/'recheck'/name
                if gpu is not None and not work.exists():
                    p7.require(gpu >= 0 and gpu not in config['gpus'].values(), 'Use an independent GPU')
                    p7.wait_gpu(gpu)
                    _, uuid, env, runtime = p7.study.setup(work, task, row['mode'], config['budget'], gpu)
                    (work/'meta.json').write_text(json.dumps(dict(budget=config['budget'], gpu=uuid, tool_version=36)))
                    (work/'candidate.py').write_bytes(source.read_bytes())
                    subprocess.run([sys.executable, '-m', 'benchmarks.experiments.v018.p7_recheck',
                                    str(work), '--worker', phase, task], cwd=runtime['PYTHONPATH'],
                                   env={**env, **runtime, 'PYTHONPATH':runtime['PYTHONPATH']+os.pathsep+str(p7.ROOT)},
                                   check=True, stdout=sys.stderr)
                meta = p7.read(work/'meta.json')
                info = p7.results.evidence(work/'run', meta)
                result, = info['rounds']
                p7.require(result['source'] == item['source'] and info['contract'] == row['contract']
                           and meta['gpu'] != row['gpu'] and not result['cache']
                           and result['device'] and result['suite'] == refs[task]['check']['suite'],
                           'Recheck did not certify the same source and suite on an independent GPU')
                checked[name] = dict(gpu=meta['gpu'], contract=info['contract'], arm=arm,
                                     original_purpose=item['purpose'], original_final=row['final'], check=result)
    return checked


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--execute-gpu', type=int)
    mode.add_argument('--worker', nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    root = args.root.resolve()
    if args.worker:
        phase, task = args.worker
        p7.worker(root, task, candidate=(root/'candidate.py').read_text(), material=(p7 if phase == "p7" else p71.series(phase)).fixture)
    else:
        print(json.dumps(check(root, args.execute_gpu), indent=2, allow_nan=False))
