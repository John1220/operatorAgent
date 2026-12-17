"""Complete the unallocated RMSNorm pair with Tokens Anywhere. Never rerun a settled slot."""
import argparse
from pathlib import Path
import subprocess
import sys

from benchmarks.experiments.v018 import natural35, study
from benchmarks.experiments.v018.p1 import read, require, sha
from operator_agent.core.run_contract import digest
from . import p3, p3_audit, p4, p42, p42_audit

TARGET = p4.DOCS/'p42-transition.json'
PENDING = {'rmsnorm/4-1':'A', 'rmsnorm/4-2':'B'}

# Run from inside each original tree. Only the two constants consumed by
# p4.slot for study.execute change. The P4 worker runs in a fresh process.
DISPATCH = """
import sys
from pathlib import Path
from benchmarks.experiments.v018 import natural35
from benchmarks.experiments.v018.p1 import require
from benchmarks.experiments.v019 import p4
require(p4.ROOT == Path.cwd(), 'Wrong runtime')
p4.minimax = natural35
p4.slot(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
"""


def transition():
    prior = read(p42_audit.CHECKPOINT)
    require(prior['pending'] == list(PENDING) and prior['plan'] == digest(read(p42.TARGET)),
            'Wrong interruption point')
    return dict(schema='operator-search-p42-transition-v1', plan=prior['plan'],
                checkpoint=digest(prior), slots=PENDING, provider=natural35.PROVIDER,
                model=natural35.MODEL, effort='low', thinking='enabled',
                origin='https://tokens-anywhere.cn', meter=natural35.METER,
                launcher=sha(Path(__file__)), require_same_returned_model=True)


def execute(root):
    frozen = p42.frozen_plan(root)
    data = transition()
    require(p42_audit.audit(root, checkpoint=True)==read(p42_audit.CHECKPOINT),
            'Earlier results changed')
    for num in ('1','2'):
        tree = root/'pack/runtime'/num
        require(sha(tree/'benchmarks/experiments/v018/meter.cjs') == data['meter']
                and sha(tree/'benchmarks/experiments/v018/natural35.py') == sha(Path(natural35.__file__)),
                'Provider adapter drift')
        study.patch_for('operator', {'PYTHONPATH':str(tree)}, tree/'integrations/dsh-operator',
                        Path(sys.executable), provider=data['provider'], model_id=data['model'],
                        effort=data['effort'])
    marker = root/'transition.json'
    if not TARGET.exists():
        require(all(not (root/key).exists() for key in PENDING), 'Cannot assign retrospectively')
        p3.save(TARGET, data)
    require(data == read(TARGET), 'Transition changed')
    if not marker.exists():
        require(all(not (root/key).exists() for key in PENDING), 'Already allocated')
        p3.save(marker, data)
    require(read(marker)==data, 'Wrong continuation')
    print('P4.2 transition', digest(data), flush=True)
    for key, arm in PENDING.items():
        work = root/key
        if (work/'finished.json').exists():
            continue
        if arm == 'B':
            usage = p3_audit.lines(root/'rmsnorm/4-1/usage.jsonl')
            require(usage and all(u['status']==200 and u.get('total_tokens') for u in usage),
                    'Check provider before proceeding')
        require(not work.exists(), 'Unsettled slot. Never resample.')
        num = '1' if arm=='A' else '2'
        tree = root/'pack/runtime'/num
        require(p3.tree_hash(tree)==frozen['trees'][num], 'Runtime drift')
        print('Start', key, arm, flush=True)
        subprocess.run([sys.executable, '-c', DISPATCH, str(work), arm, str(p42.SUBJECT['rmsnorm'])],
                       cwd=tree, env=p4.local_env(tree), check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--execute', action='store_true', required=True)
    execute(parser.parse_args().root.resolve())
