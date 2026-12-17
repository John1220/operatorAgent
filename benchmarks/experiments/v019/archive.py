"""Rebuild the small public P0 supplement from private, read-only v0.18 records."""
import argparse
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

from benchmarks.experiments.v014.audit import task_state
from benchmarks.experiments.v018 import p4, sweep
from benchmarks.experiments.v018.p1 import ROOT, read, require, sha
from benchmarks.experiments.v018.results import ledger_check, verify_round
from operator_agent.app import hitl_tools
from operator_agent.core.contract import freeze_from_task
from operator_agent.core.run_contract import code_hash
from operator_agent.execute import host_task_budget as host

RAW = ROOT / 'debug/v018'
OUT = ROOT / 'docs/v019/p0-evidence.json'
# The published incremental pair was run under plan, not the earlier trial.
FOLDERS = {'p4': 'p4', 'p4-large': 'large5', 'p5': 'p5', 'p5-sweep': 'sweep',
           'p5-continuous': 'continuous', 'p5-guarded': 'guarded', 'incremental': 'plan'}


def freeze(name, large):
    with patch.dict(os.environ, LAB_LARGE_RMS=str(int(large)), OPERATOR_AGENT_INSTALLED_PY312='1',
                    OPERATOR_AGENT_QWEN_CASES=str(ROOT / 'debug/v012/repair-cases')):
        declaration, source = p4.fixture(name)
        contract = freeze_from_task(hitl_tools.build_task(declaration))
    suite = contract.correctness_suite
    return dict(contract=contract.hash, seed=code_hash(source), min_speedup=contract.min_speedup,
                shape=declaration['shapes'][0], suite=suite.digest(),
                cases=[case.case_id for case in suite.cases])


def baseline_recommendations(records, band, policy, target):
    """Contract 37 applied to settled prefixes, not a claim about what the old model saw."""
    limits = policy['limits']
    result = {}
    for i, r in enumerate(records, 1):
        if r['purpose'] == 'final':
            break
        prefix = records[:i]
        selected = host._selection(prefix, band['pct'], band)
        plan = policy.get('candidate_plan')
        pending = plan and host._candidate_progress(plan, prefix)['remaining']
        recommend, reason = host._final_recommendation(
            can_reserve_final=bool(selected['best']) and not pending,
            remaining_exploration=limits['max_verifications'] - i - 1,
            target=target, best=selected['best'], candidates=selected['candidates'],
            attention_experiments=limits.get('attention_experiments', False))
        if recommend:
            result[str(i)] = reason
    return result


def supplement(run, row, fixture):
    # For a manual follow-up the original ledger was archived before restarting.
    history = run.parent / 'resume' if 'after_resume' in row else run
    state = task_state(history)
    records = state['records']
    policy = read(run / 'host-task-policy.json')
    contract = read(run / 'contract.json')
    version = read(run / 'run.json')['tool_version']
    band = host._noise_band(run)
    require(contract['hash'] == row['contract'] == fixture['contract'] == policy['contract_hash']
            and row['shape'] == fixture['shape'] and sorted(policy['required_case_ids']) == sorted(fixture['cases'])
            and row['suite_size'] == len(fixture['cases']), 'Fixture mismatch')
    require(band['source'] == 'preflight' and band['gpu_uuid'] == row['gpu']
            and band['identity']['source_hash'] == records[0]['source_hash'] == fixture['seed']
            and read(run / 'preflight.json')['costs_ms'] == row['preflight_ms'], 'Wrong preflight')
    require(len(row['rounds']) == len(records) and all(
        dict(s['budget'], final_reserve=1) == policy['limits'] for s in row['sessions']), 'Budget drift')
    calls = read(history / 'host-model-budget.json')['records']
    require(ledger_check(history, [s for part in row['sessions'] for s in part['steps']])
            == row['bound'] == len(calls), 'Bound calls mismatch')
    observations = []
    for i, record in enumerate(records, 1):
        public = row['rounds'][i-1]
        sealed = verify_round(run, record, contract, row['gpu'], version)
        require(sealed == {k: v for k, v in public.items() if k != 'delta_vs_incumbent_pct'}
                and record['id'] == i and record.get('finished_after_deadline') is False
                and record.get('accepted_by_supervisor') is not False, 'Unverified round')
        finish = record['finished_epoch']
        # Count already reserved requests, even when still in flight at settlement.
        point = dict(n=i, bound_used=sum(c['reserved_at'] <= finish * 1000 for c in calls),
                     elapsed_s=math.ceil(finish - state['started_epoch']))
        if record.get('performance'):
            pairs = [host._pair_evidence(r, record, band) for r in records[:i] if r.get('performance')]
            point['clean'] = all(p['comparable'] and p['formal_clean'] for p in pairs)
        if public['kind'] == 'numeric':
            verdicts = read(Path(record['evidence']))['verdicts']
            l2, = [v['metrics'] for v in verdicts if v['level'] == 'L2']
            point['compile_failure'] = bool(l2.get('candidate_compile_failure'))
        observations.append(point)

    # Audit labels are checked here, never exported as search inputs.
    best = host._selection(records, band['pct'], band)['formal']
    final = next((r for r in records if r['purpose'] == 'final'), None)
    delivery = host._delivery_formal(records, final, band, fixture['min_speedup'])
    require(best == row['selection_review'] and delivery == row['delivery']
            and not host._ptx_duplicates(records), 'Historical scoring mismatch')
    return dict(version=version, observations=observations,
                contract37_final=baseline_recommendations(records, band, policy, fixture['min_speedup']))


def build():
    require(hitl_tools.TOOL_VERSION == 37, 'Rebuild with the frozen contract 37 checkout')
    fixtures = {name: freeze(name, False) for name in p4.TASKS}
    fixtures['rmsnorm-large'] = freeze('rmsnorm', True)
    files = [code_hash(sweep.variant(*cfg)) for cfg in sweep.CONFIGS]
    require(len(set(files)) == 10, 'Fixed candidates changed')
    sources, traces = {}, {}
    for name, folder in FOLDERS.items():
        path = ROOT / 'docs/v018' / (name + '.json')
        sources[name] = sha(path)
        for op, arms in read(path)['tasks'].items():
            base = RAW / folder
            if name.startswith('p4'):
                base /= op
            key = 'rmsnorm-large' if name == 'p4-large' else op
            for arm, row in arms.items():
                run = (base / arm / 'run').resolve()
                traces[f'{name}/{op}/{arm}'] = supplement(run, row, fixtures[key])
    return dict(contract_version=37, sources=sources, fixtures=fixtures, fixed_sources=files, traces=traces)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Replace only the sanitized supplement')
    args = parser.parse_args()
    data = build()
    if args.write:
        OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    require(read(OUT) == data, 'Supplement mismatch')
    print('Verified', len(data['traces']), 'histories against private ledgers and contract 37.')
