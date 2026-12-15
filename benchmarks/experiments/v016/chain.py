"""P3.5: two linked repair turns, no model access to the grader or archived fixes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.kernelbench.run import ROOT, Ledger, model, sha
from .ablation import apply_edits
from .diagnosis import project
from .repair_pairs import pair

BUDGET = 40000


def read(path):
    return json.loads(path.read_text())


def repair(parent, work, args, ledger):
    report = project(parent)
    src, prompts = pair(parent)
    if sha(parent/'generated.py') != report['bindings']['source_hash']:
        raise ValueError('Parent drift')
    args.max_output = min(16000, ledger.remaining - 12500)
    if args.max_output <= 0:
        raise ValueError('Insufficient reservation')
    print(work.name, report['failed'], report['findings'][0]['kind'], flush=True)
    reply = model.generate(args, model.settings(args), work, prompts['B'], ledger.remaining, ledger)
    (work/'diagnosis.json').write_text(json.dumps(report, indent=2))
    (work/'answer.json').write_text(reply)
    candidate = apply_edits(src, reply)
    if candidate == src:
        raise ValueError('No change')
    path = work/'candidate.py'
    path.write_text(candidate)
    print(work.name, sha(path), 'used', ledger.used, flush=True)
    return path


def replay(work, src, *, tail, explore):
    cmd = [sys.executable, '-m', 'benchmarks.experiments.v016.replay', str(work), '--source', str(src)]
    if tail:
        cmd.append('--tail')
    if explore:
        cmd.append('--explore-only')
    subprocess.run(cmd, check=True)
    if sha(work/'generated.py') != sha(src):
        raise ValueError('Replay drift')
    return read(work/'explore')['levels']['L2']


def run(root, args):
    os.environ['OPERATOR_AGENT_WORKFLOW'] = 'host'
    args.profile = Path.home()/'.dsh/profiles/desktop/cordis.patch.yml'
    args.provider = 'scnet'
    args.model = 'DeepSeek-V4.1-Flash-1017-Event'
    args.reasoning_effort = 'low'
    ledger = Ledger(BUDGET, BUDGET)
    seed = root/'seed'
    case = read(ROOT/'benchmarks/repro/attention_causal_20261109/case.json')
    if (sha(seed/'generated.py') != case['origin']['source_hash']
            or read(seed/'explore')['contract_hash'] != case['contract_hash']):
        raise ValueError('Wrong starting point')
    if not args.execute:
        print(project(seed)['state'])
        return
    src = repair(seed, root/'turn1', args, ledger)
    if not replay(root/'original', src, tail=False, explore=True):
        raise RuntimeError('First edit did not clear original suite')
    expanded = root/'expanded'
    if not replay(expanded, src, tail=True, explore=False):
        src = repair(expanded, root/'turn2', args, ledger)
        final = root/'repaired'
        if not replay(final, src, tail=True, explore=False):
            raise RuntimeError('Second edit did not clear expanded suite')
    else:
        final = expanded
    if not read(final/'final')['levels']['L2']:
        raise RuntimeError('Final verification failed')
    for mode in ('fresh', 'stress'):
        subprocess.run([sys.executable, '-m', 'benchmarks.experiments.v016.check',
                        str(final), '--'+mode], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    run(args.root.resolve(), args)
