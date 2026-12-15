"""Evaluate a fixed candidate against the historical FP16 causal regression suite."""
import argparse
import json
import os
from pathlib import Path

from benchmarks.kernelbench import remote
from benchmarks.kernelbench.run import ROOT, call, sha


def evaluate(work, src, *, tail=False, explore_only=False, experiments=False):
    case = ROOT/'benchmarks/repro/attention_causal_20261109'
    data = json.loads((case/'case.json').read_text())
    if tail:
        from operator_agent.app.hitl_tools import build_task
        from operator_agent.core.contract import freeze_from_task
        data['declaration']['attention_tail'] = True
        contract = freeze_from_task(build_task(data['declaration']))
        if contract.hash == data['contract_hash']:
            raise ValueError('Missing tail suite')
        data['contract_hash'] = contract.hash
    if src is None:
        src = case/'candidate.py'
        if sha(src) != data['origin']['source_hash']:
            raise ValueError('Historical candidate mismatch')
    work.mkdir(parents=True, mode=0o700)
    code = src.read_bytes()
    (work/'generated.py').write_bytes(code)
    if not code.strip():
        raise ValueError('Empty candidate')
    os.environ.update(OPERATOR_AGENT_WORKFLOW='host', OPERATOR_AGENT_OUTPUT_DIR=str(work/'output'),
                      OPERATOR_AGENT_KERNEL_DB=str(work/'kernel_db.jsonl'),
                      OPERATOR_AGENT_FAILURE_DB=str(work/'failure_db.jsonl'))
    directory, gpu = remote.setup('h20', work)
    budget = dict(wall_clock_s=1500, max_verifications=2)
    if experiments:
        budget.update(attention_experiments=True, max_verifications=4)
    receipt = call(work, 'prepare', **data['declaration'], host_budget=budget)
    if receipt.get('contract_hash') != data['contract_hash']:
        raise RuntimeError('Frozen contract drift')
    for step in ('explore', 'final'):
        result = call(work, 'verify', backend='ssh', host='h20', work_dir=directory,
                      persistent=True, timeout=480, candidate_origin='outer',
                      code_file=str(work/'generated.py'), verification_purpose=step)
        (work/step).write_text(json.dumps(result, ensure_ascii=False, indent=2))
        if result['source_hash'] != sha(src):
            raise RuntimeError('Candidate drift')
        print(step, result['levels'], flush=True)
        if experiments and step == 'explore' and result['levels']['L2']:
            decision = call(work, 'context', phase='optimize', verification_round=1, backend='ssh')
            (work/'decision.json').write_text(json.dumps(decision['context']['optimization'], indent=2))
        if explore_only or not result['levels']['L2']:
            break
    (work/'summary.json').write_text(json.dumps(dict(gpu=gpu, levels=result['levels'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--tail', action='store_true')
    parser.add_argument('--explore-only', action='store_true')
    parser.add_argument('--experiments', action='store_true')
    args = parser.parse_args()
    evaluate(args.work.resolve(), args.source, tail=args.tail, explore_only=args.explore_only,
             experiments=args.experiments)
