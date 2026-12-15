"""Reconcile a completed P4.5 run with its host ledger and independent probes."""
import argparse
import os
from pathlib import Path

from benchmarks.experiments.v014.audit import final_source, task_state
from operator_agent.app.host_workflow import prepared_task, _verification_materials
from .optimize import ROOT, read, sha, write
from .tuned import Attention, GRID, MODES, specialize
from operator_agent.app.parameter_tuning import search
from .two_stage import collect


def expected_rounds(decision, event, selected):
    parent, child = decision['parent_hash'], decision['source_hash']
    if decision['changed'] is not (child != parent) or selected not in (parent, child):
        raise ValueError('Invalid selection')
    if child == parent:
        if event['status'] not in ('observed', 'planned') or 'child_source_hash' in event:
            raise ValueError('Unexpected child verification')
        return [parent, parent]
    if (event['status'] != 'verified' or event['child_source_hash'] != child
            or event['child_verification_round'] != 2):
        raise ValueError('Invalid child verification')
    return [parent, child, selected]


def check_sources(folder, sources):
    expected = {k+'.py': digest for k,digest in sources.items()}
    lines = (folder/'identity').read_text().splitlines()
    if (sorted(lines) != sorted(f'{v}  {k}' for k,v in expected.items())
            or any(sha(folder/k) != v for k,v in expected.items())):
        raise ValueError('Paired source drift')


def report(w):
    run, _, contract = prepared_task(w/'run')
    selected = sha(final_source(run))
    decision = read(w/'decision.json')
    key = decision['experiment_id']
    folder = run/'tuning'/key
    event = read(run/'experiments'/(key+'.json'))
    plan = read(folder/'plan.json')
    if (decision != read(folder/'selection.json') or plan['contract_hash'] != contract.hash
            or plan['experiment_id'] != key or event['id'] != key
            or plan['parent_hash'] != decision['parent_hash'] or plan['parent_round'] != 1
            or plan['configs'] != {k:list(v) for k,v in GRID.items()} or plan['workloads'] != list(MODES)
            or event['parent_source_hash'] != sha(w/'base.py')
            or decision['parent_hash'] != event['parent_source_hash']
            or decision['source_hash'] != sha(folder/'candidate.py')
            or event['parent_verification_round'] != 1):
        raise ValueError('Experiment binding changed')
    state = task_state(run)
    rows = []
    for record in state['records']:
        _, r, _ = _verification_materials(run, contract, 'ssh', record['id'])
        metrics = {v['level']: v['metrics'] for v in r['verdicts']}
        cases = metrics['L2']['correctness']['cases']
        if (r['source_hash'] != record['source_hash'] or not r['implementation_stable']
                or len(cases) != 9 or any(c['verdict'] != 'passed' for c in cases)):
            raise ValueError('Invalid verification')
        rows.append(dict(purpose=record['purpose'], source_hash=r['source_hash'], cases=len(cases),
                         levels=r['levels'], validity=r['validity'],
                         reasons=metrics['L3'].get('measurement_validity_reasons', []),
                         **{k:metrics['L3'][k] for k in ('median_time_ms','baseline_time_ms','speedup_vs_baseline')}))
    expected = expected_rounds(decision, event, selected)
    if ([r['source_hash'] for r in rows] != expected
            or [r['purpose'] for r in rows] != ['explore']*(len(expected)-1)+['final']
            or selected != sha(w/'generated.py')):
        raise ValueError('Unexpected ledger')
    probes = {}
    for probe, count in [('fresh',6),('stress',2)]:
        data = read(w/(probe+'.json'))
        if data['source_hash'] != selected or len(data['results']) != count or any(
                r['nonfinite'] or r['mismatches'] or r['peak_extra_bytes'] >= r['dense_fp16_bytes']
                for r in data['results']):
            raise ValueError('Probe failed')
        probes[probe] = data['results']
    audits, searches, choices = {}, {}, {}
    for mode in MODES:
        causal = mode == 'causal'
        from operator_agent.core.run_contract import code_hash
        parent = (w/'base.py').read_text()
        check_sources(folder/mode/'pairs', dict(base=decision['parent_hash'], **{
            k:code_hash(specialize(parent,v,v)) for k,v in GRID.items()}))
        check_sources(w/('audit-'+mode), dict(base=decision['parent_hash'], tuned=selected))
        measured = collect(folder/mode/'pairs', {'base', *GRID}, causal, [4500])
        choice = decision['results'][mode]
        replayed = search(GRID, [mode], lambda *_: measured['scores'], **plan['policy'])
        if replayed[mode] != choice:
            raise ValueError('Score drift')
        choices[mode] = GRID[choice['winner']] if choice['winner'] else None
        searches[mode] = measured['runs'][0]
        audits[mode] = collect(w/('audit-'+mode), {'base','tuned'}, causal, range(4501,4504))
    if Attention().build_candidate((w/'base.py').read_text(), choices) != (folder/'candidate.py').read_text():
        raise ValueError('Dispatch drift')
    deployed = 'parent' if selected == decision['parent_hash'] else 'proposal'
    if selected not in (decision['source_hash'], decision['parent_hash']):
        raise ValueError('Unknown final selection')
    return dict(audit_target=deployed, plan=plan, selection=decision, verification=rows, selected=selected,
                comparison=event.get('l3_comparison'), probes=probes, search=searches, audit=audits)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    os.environ['OPERATOR_AGENT_INSTALLED_PY312'] = '1'
    write(ROOT/'docs/v016/p45.json', report(parser.parse_args().work.resolve()))
