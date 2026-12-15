"""P4.4: freeze separate rankings before measuring the entire grid on fresh seeds."""
import argparse
from statistics import median
from pathlib import Path

from .factor_report import paired
from .factors import measure
from .optimize import ROOT, read, sha, write
from .sweep import sweep
from .sweep_control import materialize

BASE = 'm128n128w8s2'


def rank(scores):
    return sorted((k for k in scores if k not in (BASE, 'sdpa')), key=lambda k: -scores[k])


def collect(folder, arms, causal, seeds):
    runs = []
    for i, seed in enumerate(seeds):
        case, = read(folder/f'timing{i}.json')
        if (case['length'], case['causal'], case['seed'], case['repeat']) != (4096, causal, seed, 8):
            raise ValueError('Measurement workload drift')
        if set(case['pairs']) != set(arms)-{'base'}:
            raise ValueError('Missing comparison')
        runs.append(dict(metrics={k: paired(v) for k,v in case['pairs'].items()},
                         timing_s=case['timing_s'], wall_s=read(folder/f'wall{i}.json')['seconds']))
    scores = {k: median(r['metrics'][k]['saved_pct'] for r in runs) for k in runs[0]['metrics']}
    return dict(order=rank(scores), scores=scores, runs=runs)


def run(w, causal):
    if not w.exists():
        sweep(w, quick=True, causal=causal)
    data = read(w/'pass0.json')
    arms = materialize(w)
    old = read(ROOT/'docs/v016/p43.json')['passes'][0]
    if (data['causal'] != causal or len(arms) != 13 or sha(arms['base']) != sha(arms[BASE])
            or any(sha(arms[r['name']]) != r['source'] for r in old['rows'])):
        raise ValueError('Grid drift')
    scores = {r['name']: median(100*(1-b/a) for a,b,_ in r['pairs']) for r in data['rows']}
    keys = [k for k in rank(scores) if scores[k] >= -5]
    if keys != data['rank'] or len(keys) < 2:
        raise ValueError('Invalid screen')
    subset = {k:v for k,v in arms.items() if k == 'base' or k in keys}
    measure(subset, w/'rerank', primary_only=True, causal=causal, sessions=1, first_seed=1640)
    second = collect(w/'rerank', subset, causal, [1640])
    write(w/'selection.json', second)
    print(w, second['order'], flush=True)
    sdpa = w/'sdpa.py'
    sdpa.write_text('from torch.nn.functional import scaled_dot_product_attention as attention\n'
                    'def kernel(Q,K,V,causal): return attention(Q,K,V,is_causal=causal)\n')
    arms['sdpa'] = sdpa
    measure(arms, w/'audit', primary_only=True, causal=causal, first_seed=4401)
    audit = collect(w/'audit', arms, causal, range(4401,4404))
    print(audit['scores'], flush=True)
    write(w/'result.json', dict(screen=data, wall_s=read(w/'wall0.json')['seconds'],
                                rerank=second, audit=audit))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    root = p.parse_args().root.resolve()
    root.mkdir(exist_ok=True)
    for mode in ('noncausal', 'causal'):
        run(root/mode, mode == 'causal')
