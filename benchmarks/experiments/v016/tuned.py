"""P4.5: trusted FlashAttention adapter for the host parameter tuner."""
import argparse
import os
from itertools import product
from pathlib import Path
import subprocess
import sys

from operator_agent.app.parameter_tuning import tune, verify_selection
from .factors import measure
from .optimize import read, sha, start, verify, write
from .trial import finish, setup
from .two_stage import collect

DEFAULT = (128, 128, 8, 2)
GRID = {f'm{m}n{n}w{w}s{s}': (m,n,w,s)
        for (m,n),w,s in product([(64,64), (128,64), (128,128)], (4,8), (2,3))}
MODES = ('noncausal', 'causal')


def specialize(parent, plain, causal):
    for token, default, a, b in zip(('BLOCK_M = ', 'BLOCK_N = ', 'num_warps=', 'num_stages='),
                                    DEFAULT, plain, causal, strict=True):
        anchor = token + str(default)
        if parent.count(anchor) != 1:
            raise ValueError('Ambiguous kernel parameter')
        value = str(a) if a == b else f'({b} if causal else {a})'
        parent = parent.replace(anchor, token + value)
    return parent


class Attention:
    def measure(self, parent, mode, subset, stage, out):
        if stage != 'full' or mode not in MODES:
            raise ValueError('Expected small-grid exhaustive search')
        folder = out/mode
        folder.mkdir()
        arms = {'base': folder/'base.py'}
        arms['base'].write_text(parent)
        for name, params in subset.items():
            path = folder/(name+'.py')
            path.write_text(specialize(parent, params, params))
            arms[name] = path
        measure(arms, folder/'pairs', primary_only=True, causal=mode=='causal',
                sessions=1, first_seed=4500)
        result = collect(folder/'pairs', arms, mode=='causal', [4500])
        write(folder/'summary.json', result)
        return result['scores']

    def build_candidate(self, parent, choices):
        return specialize(parent, *(choices[k] or DEFAULT for k in MODES))


def propose(w):
    setup(w)
    decision, path = tune(w/'run', 1, GRID, MODES, Attention(),
                          hypothesis='Causal and dense tiles have different optimal pipeline depths and warp counts.',
                          change='Select tile dimensions, warp count and stages separately by causal flag.',
                          exhaustive_limit=16, min_gain_pct=0.5)
    write(w/'decision.json', decision)
    if decision['changed']:
        step = w/'turn1'
        step.mkdir()
        (step/'candidate.py').write_bytes(path.read_bytes())
        print({k:v['winner'] for k,v in decision['results'].items()}, flush=True)


def submit(w):
    setup(w)
    decision = read(w/'decision.json')
    if decision['changed']:
        src = w/'turn1/candidate.py'
        if sha(src) != decision['source_hash']:
            raise ValueError('Tuned source drift')
        verify_selection(w/'run', decision, lambda path, **kw: verify(w, path, 'child1', **kw))


def audit(w):
    for mode in ('fresh', 'stress'):
        subprocess.run([sys.executable, '-m', 'benchmarks.experiments.v016.check', str(w), '--'+mode],
                       check=True)
    arms = dict(base=w/'base.py', tuned=w/'generated.py')
    for mode in MODES:
        out = w/('audit-'+mode)
        measure(arms, out, primary_only=True, causal=mode=='causal', first_seed=4501)
        result = collect(out, arms, mode=='causal', range(4501,4504))
        write(w/(mode+'.json'), result)


if __name__ == '__main__':
    stages = [start, propose, submit, finish, audit]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('--begin', choices=[s.__name__ for s in stages], default='start')
    p.add_argument('--single', action='store_true')
    args = p.parse_args()
    os.environ["OPERATOR_AGENT_INSTALLED_PY312"] = "1"
    remaining = stages[[s.__name__ for s in stages].index(args.begin):]
    if args.single:
        remaining[0](args.work.resolve())
    else:
        # Each persistent SSH runner must exit before the next round claims the GPU.
        for stage in remaining:
            subprocess.run([sys.executable, '-m', __spec__.name, str(args.work.resolve()),
                            '--begin', stage.__name__, '--single'], check=True)
