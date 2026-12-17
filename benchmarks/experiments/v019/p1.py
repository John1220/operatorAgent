"""P1 on H20. Only --execute runs remote verification. No DSH or model client."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.experiments.v018 import closure, p4, p7, study, sweep
from benchmarks.experiments.v018.p1 import ROOT, read, require
from operator_agent.app.hitl_tools import TOOL_VERSION
from operator_agent.core.run_contract import code_hash

ORDER = ('positive', 'negative', 'same', 'attention')
DOCS = ROOT / 'docs/v019'


def controls(name):
    op = 'attention' if name == 'attention' else 'matmul'
    decl, seed = p4.fixture(op)
    evidence = read(DOCS / 'p0-evidence.json')
    expected = evidence['fixtures'][op]
    require(evidence['contract_version'] == 37 and name in ORDER
            and code_hash(seed) == expected['seed'] and decl['min_speedup'] == expected['min_speedup'],
            'Changed seed or target')
    if name == 'attention':
        _, probe, good = closure.fixture('attention')
        tail = read(ROOT / 'docs/v018/closure.json')['controls']['attention']['rounds'][0]
        require(good == seed and code_hash(probe) == tail['source'], 'Changed tail control')
    elif name == 'same':
        probe = seed
    else:
        i = {'positive': 3, 'negative': 4}[name]
        probe = sweep.variant(*sweep.CONFIGS[i])
        require(code_hash(probe) == evidence['fixed_sources'][i], 'Changed fixed control')
    return decl, seed, probe


def budget(name):
    # HostTaskLimits requires a positive ceiling. There is no model dispatch.
    return study.policy(calls=1, verifications=3,
                        **({'attention_experiments': True} if name == 'attention' else {}))


def plan():
    controls_by_name = {}
    for name in ORDER:
        decl, seed, probe = controls(name)
        controls_by_name[name] = dict(declaration=decl, seed=code_hash(seed), probe=code_hash(probe),
                                      budget=budget(name))
    return dict(tool_version=37, model_calls=0, preflight_reps=5, order=list(ORDER),
                threshold_pct=2.5, controls=controls_by_name)


def worker(work, name):
    require(TOOL_VERSION == 37, 'Run historical GPU controls with contract 37')
    from operator_agent.app.tool_calls import ToolCall
    from benchmarks.experiments.v018 import baseline
    settings = read(work / 'setup.json')
    decl, seed, probe = controls(name)
    require(settings['declaration'] == decl and settings['budget'] == budget(name)
            and (work / 'seed.py').read_text() == seed, 'Changed setup')
    baseline.start(work)
    for purpose in ('explore', 'final'):
        opts = dict(run_dir=str(work / 'run'), verification_purpose=purpose, stop_after='L3',
                    backend='ssh', host='h20', work_dir=(work / 'remote').read_text(),
                    persistent=True, timeout=480)
        if purpose == 'explore':
            opts.update(code=probe, candidate_origin='outer')
        # Final omits source. Exercise the production ledger selection and rollback.
        call = ToolCall('operator_verify', opts)
        while (reply := call.poll()) is None:
            time.sleep(.15)
        if reply.get('isError'):
            raise ValueError(str(reply['content'][0]['text'])[:500])
        receipt = json.loads(reply['content'][0]['text'])
        print(name, purpose, receipt.get('levels'), flush=True)
        require('L2' in receipt.get('levels', {}), 'No correctness receipt')


def execute(root, gpu):
    require(TOOL_VERSION == 37, 'Run historical GPU controls with contract 37')
    require(gpu >= 0, 'Invalid GPU index')
    frozen = plan()
    root.mkdir(mode=0o700, parents=True)
    (root / 'plan.json').write_text(json.dumps(frozen, indent=2) + '\n')
    pinned = None
    for name in ORDER:
        require(plan() == frozen, 'Controls changed during calibration')
        work = root / name
        print('Starting', name, flush=True)
        p7.wait_gpu(gpu)
        decl, seed, _ = controls(name)
        _, uuid, env, runtime = study.setup(work, decl['operator'], 'compact', budget(name), gpu)
        if pinned is None:
            pinned = uuid
        require(uuid == pinned, 'GPU changed')
        (work / 'seed.py').write_text(seed)
        (work / 'setup.json').write_text(json.dumps(dict(declaration=decl, gpu=uuid,
                                                        budget=budget(name), tool_version=37)))
        env.update(runtime)
        env['PYTHONPATH'] += os.pathsep + str(ROOT)
        subprocess.run([sys.executable, '-m', __spec__.name, str(work), '--worker', name],
                       cwd=runtime['PYTHONPATH'], env=env, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--execute', type=int, metavar='INDEX')
    options.add_argument('--worker', choices=ORDER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.root.resolve(), args.worker)
    elif args.execute is not None:
        execute(args.root.resolve(), args.execute)
    else:
        from .p1_audit import audit
        print(json.dumps(audit(args.root.resolve()), indent=2))
