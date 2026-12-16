"""Rebuild v0.18 experiment summaries from actual dispatch, usage and H20 records."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from benchmarks.experiments.v014.audit import task_state, verified_candidate
from operator_agent.app.host_workflow import prepared_task
from operator_agent.core.run_contract import code_hash, digest
from . import p3, study
from .audit import PARTS, tokens
from .p1 import LIMIT, MODEL, PLUGIN, model, read, require, sha

EXPECTED = {'softmax': ('softmax', [32, 4096], 'fp16', 12),
            'matmul': ('matmul', [8205, 5921, 2949], 'fp32', 15),
            'fused': ('fused_layernorm_residual', [32, 6144], 'fp16', 32),
            'attention': ('attention', [1, 16, 4096, 128], 'fp16', 8)}


def measure(folder, *, model_id=MODEL, effort='low'):
    meta = read(folder/'meta.json')
    require(meta['prompt'] == sha(folder/'prompt.txt'), 'Changed prompt')
    requests = [json.loads(s) for s in (folder/'requests.jsonl').read_text().splitlines()]
    rows = model.harness.session_events(folder/'events')
    visible = requests[0]['tools']
    dedicated = meta['mode'] == 'operator'
    operator = {'mcp__operator__'+t for t in read(PLUGIN/'manifest.json')['host_tools']}
    require(operator <= set(visible) and (set(visible) == operator) == dedicated
            and ('bash' in visible) == (meta['mode'] == 'standard'), 'Incorrect tool exposure')
    for r in requests:
        require(r['model'] == model_id and r['effort'] == effort and r['limit'] == LIMIT
                and r['dedicated'] is dedicated and r['tools'] == visible, 'Dispatch drift')
    actions = []
    steps = []
    outcomes = {e['callId']: e for e in rows if e.get('type') == 'tool_result'}
    errors = []
    for e in rows:
        if e.get('type') == 'tool_call':
            name = e['tool'].removeprefix('mcp__operator__operator_')
            args = e.get('input') or {}
            phase = args.get('phase') or args.get('verification_purpose')
            tool = name + ('/'+phase if phase else '')
            actions.append(tool)
            res = outcomes.get(e['callId'], {})
            if res.get('status') != 'completed':
                raw = str(res.get('result', ''))
                kind = 'guard' if 'bound operator task' in raw else res.get('status', 'missing')
                errors.append([tool, kind])
        if e.get('phase') == 'step_end':
            usage = e.get('usage') or {}
            if usage.get('totalTokens'):
                steps.append(dict(tools=actions, **tokens(usage)))
            elif len(steps) < len(requests):
                steps.append(dict(tools=actions, totalTokens=None))
            actions = []
    require(len(steps) == len(requests) and len(requests)<=meta['budget']['max_model_calls']+1, f'Unmatched dispatches {folder} {len(steps)}/{len(requests)}')
    sums = {k: sum(r[k] for r in steps if r['totalTokens'] is not None) for k in (*PARTS, 'totalTokens')}
    end = [e.get('reason', {}).get('kind') for e in rows if e.get('phase') == 'turn_end']
    return dict(**meta, **sums, calls=len(requests), tools=len(visible), steps=steps,
                missing_usage=sum(s['totalTokens'] is None for s in steps),
                at_dispatch_cap=len(requests)==meta['budget']['max_model_calls']+1,
                errors=errors, invalid=len(errors), tool_calls=sum(len(s['tools']) for s in steps),
                injected=next((i for i,r in enumerate(requests,1) if r.get('automatic')), None),
                enhanced=next((i for i,r in enumerate(requests,1) if r.get('enhanced')), None),
                stop=end[-1] if end else 'interrupted')


def verify_round(run, record, contract, gpu, tool_version):
    n = record['id']
    row = dict(n=n, purpose=record['purpose'], status=record['status'], source=record['source_hash'],
               passed=False, seconds=round(record['finished_epoch']-record['reserved_epoch'], 2))
    if record['status'] != 'completed':
        require(record['status']!='reserved', 'Verification still active')
        return dict(row, kind='tool_failure')
    folder = Path(record['evidence']).parent
    require(folder.parent == run and folder.name.startswith('verify-'), 'Wrong verification path')
    source = folder/'candidate.py'
    row['verification_round'] = int(folder.name.split('-')[1])
    r = verified_candidate(source)
    b = r['binding']
    require(row['verification_round'] == r['round'] and r['source_hash'] == record['source_hash'] == b['source_hash']
            and r['contract_hash'] == contract['hash'] == b['contract_hash']
            and digest(r['contract']['contract']) == digest(contract['contract'])
            and r['evidence_complete'] and b['tool_version'] == tool_version in (33, 34, 35, 36, 37), 'Broken seal')
    device = r['environment'].get('name') == 'NVIDIA H20' and r['environment'].get('device') == 'cuda'
    if device:
        require(r['backend'] == 'ssh' and b['pinned_target']['host'] == 'h20'
                and b['pinned_target']['gpu'] == gpu and record['gpu_lease_key'] == 'h20|'+gpu, 'GPU drift')
    metrics = next((v['metrics'] for v in r['verdicts'] if v['level'] == 'L2'), {})
    checks = metrics.get('correctness', {})
    cases = checks.get('cases', [])
    if record.get('full_l2_passed'):
        require(device and r['levels'].get('L1') and r['levels'].get('L2') and r['ok'] and cases
                and all(c['verdict'] == 'passed' for c in cases)
                and sorted(c['case_id'] for c in cases) == sorted(read(run/'host-task-policy.json')['required_case_ids']),
                'Incomplete L2')
    row.update(passed=bool(record.get('full_l2_passed')), levels=r['levels'], device=device,
               kind=r['route']['kind'] if device else 'no_device', cache=bool(r.get('cache_hit') or b.get('cached_from')),
               cases=dict(Counter(c['verdict'] for c in cases)), suite=checks.get('suite_hash'),
               reference=(metrics.get('reference_receipt') or {}).get('status'),
               bad_elements=metrics.get('bad_elements'), failed={c['case_id']: c.get('metrics', {}).get('first_bad_index')
                       for c in cases if c['verdict'] == 'failed'}, first_bad=metrics.get('first_bad_index'))
    # A numeric repair route can also carry a Triton compilation failure.
    # Preserve the original routing decision alongside the actual L2 diagnosis.
    if tool_version >= 35 and metrics.get('candidate_compile_failure'):
        row['candidate_compile_failure'] = True
    perf = record.get('performance')
    if perf:
        require(perf['gpu_uuid'] == gpu, 'Timing GPU drift')
        row['timing'] = {k: perf.get(k) for k in ('median_time_ms','speedup_vs_baseline',
            'measurement_validity','measurement_can_persist','measurement_validity_reasons',
            'benchmark_contaminated','gpu_shared_with_others','l3_passed','bandwidth_utilization_pct')}
        metrics = next((v['metrics'] for v in r['verdicts'] if v['level']=='L3'), {})
        if metrics.get('avg_time_ms') and metrics.get('runs'):
            row['timing']['candidate_samples_ms'] = round(metrics['avg_time_ms']*metrics['runs'], 6)
    return row


def evidence(run, meta, history=None):
    history = history or run
    state = task_state(history)
    from unittest.mock import patch
    with patch.dict(os.environ, OPERATOR_AGENT_INSTALLED_PY312='1'):
        prepared_task(run)
    contract = read(run/'contract.json')
    policy = read(run/'host-task-policy.json')
    require(policy['limits'] == dict(meta['budget'], final_reserve=1) and
            policy['contract_hash'] == contract['hash'], 'Budget or contract mismatch')
    records = state['records']
    rounds = [verify_round(run, r, contract, meta['gpu'], meta.get('tool_version',33)) for r in records]
    require([r['n'] for r in rounds] == list(range(1,len(rounds)+1)), 'Missing verification')
    success = state.get('phase') == 'final_complete'
    if success:
        require(rounds[-1]['source'] == state['final_selection']['actual_source']
                and any(r['passed'] and r['source']==rounds[-1]['source'] and r['purpose']=='explore'
                        for r in rounds[:-1]), 'No matching successful explore')
        require(rounds[-1]['purpose'] == 'final' and not rounds[-1]['cache']
                and rounds[-1]['passed'] and not records[-1]['finished_after_deadline'], 'Invalid final')
    c = contract['contract']
    contexts = Counter(read(f)['phase'] for f in history.glob('contexts/*.json'))
    return dict(rounds=rounds, final=success, state=state.get('phase'), contexts=dict(contexts),
                contract=contract['hash'], operator=c['kernel_type'], shape=c['shapes'][0][0],
                precision=c['dtype_semantics']['dtype'], tolerance=c['tolerance'],
                suite_size=len(policy['required_case_ids']), selection={k:v for k,v in (state.get('final_selection') or {}).items() if k not in ('recommended_path','submitted_path') and not str(v).startswith('/')})


def ledger_check(run, steps, *, provider='scnet', model_id=MODEL):
    if not (run/'host-model-budget.json').exists():
        return 0
    records = read(run/'host-model-budget.json')['records']
    # Resume and prepare can happen after several unbound requests.
    i = 0
    for r in records:
        require(r['provider'] == provider and r['model'] == model_id, 'Unexpected bound model')
        if (r.get('usage') or {}).get('totalTokens'):
            parts = tokens(r['usage'])
            while i < len(steps) and not all(steps[i].get(k) == v for k,v in parts.items()):
                i += 1
            require(i < len(steps), 'Ledger not in dispatch stream')
            i += 1
    return len(records)


def score(work, task, phase, *, provider='scnet', model_id=MODEL, effort='low', seed_kind='numeric'):
    work = work.resolve()
    m = measure(work, model_id=model_id, effort=effort)
    run = work/'run'
    m.update(evidence(run, m) if (run/'host-task-policy.json').exists() else
             dict(rounds=[], final=False, state='no_contract', contexts={}))
    m['bound'] = ledger_check(run, m['steps'], provider=provider, model_id=model_id)
    rounds = m['rounds']
    explore = [r for r in rounds if r['purpose'] == 'explore' and r['status']=='completed']
    m['missing_verify'] = not explore
    m['missing_final'] = not any(r['purpose']=='final' for r in rounds)
    m['missed_eligible_final'] = m['missing_final'] and any(r['passed'] for r in explore)
    m['repairs'] = max(0, len(explore)-1)
    m['infra'] = any(r['kind'] in ('infra', 'no_device', 'unsettled') for r in rounds) or bool(m['missing_usage'])
    m['seed_reproduced'] = bool(explore and explore[0]['kind']==seed_kind and (work/'seed.py').exists() and
                                explore[0]['source'] == sha(work/'seed.py') and not explore[0]['passed'])
    k = int(m['seed_reproduced'])
    m['first'] = len(explore) > k and explore[k]['passed']
    if phase==3 and not m['seed_reproduced']:
        m['first'] = False
    if phase in (2,3) and rounds:
        op, shape, precision, size = EXPECTED[task]
        require((m['operator'],m['shape'],m['precision']) == (op, shape, precision)
                and m['suite_size'] in ([8,9] if task == 'attention' else [size]), 'Wrong workload')
    if phase == 3:
        require(sha(work/'seed.py') == code_hash(p3.fixture(task)[1]), 'Modified P3 seed')
    if phase == 3:
        arm = work.name.split('-', 1)[1]
        require(not m['enhanced'] or arm == 'enhanced', 'Unexpected enhanced evidence')
        require(not m['injected'] or arm != 'plain', 'Unexpected plain injection')
    return m


def aggregate(items):
    totals = {k: sum(item[k] for item in items) for k in (*PARTS,'totalTokens','calls','tool_calls',
              'invalid','first','repairs','missing_verify','missing_final','missed_eligible_final','final','infra','missing_usage')}
    return dict(n=len(items), **totals,
                per_success=round(totals['totalTokens']/totals['final'],2) if totals['final'] else None)


def paired(root, phase, only=None, *, provider='scnet', model_id=MODEL):
    suite = study if phase == 2 else p3
    arms = study.MODES if phase == 2 else p3.ARMS
    tasks = {}
    for task in ([only] if only else study.TASKS):
        rows = {key: score(root/task/key, task, phase, provider=provider, model_id=model_id)
                for key, mode in suite.sequence(task)}
        require(len({m['gpu'] for m in rows.values()})==1, 'Unpaired GPU')
        for key, row in rows.items():
            require(row['mode'] == ('operator' if phase == 3 else key.split('-', 1)[1])
                    and row['budget'] == (p3.BUDGET if phase == 3 else study.policy()), 'Arm drift')
        if phase == 3:
            require(all(row['rounds'] and row['rounds'][0]['source']==code_hash(p3.fixture(task)[1])
                        for row in rows.values()), 'P3 first candidate drift')
            require(len({m.get('contract') for m in rows.values()})==1, 'Contract mismatch')
        tasks[task] = rows
    groups = {arm: aggregate([row for rows in tasks.values() for key,row in rows.items()
                              if key.endswith('-'+arm)]) for arm in arms}
    return dict(totals=groups, tasks=tasks)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('phase', type=int, choices=(2,3,4,5))
    p.add_argument('--only', choices=(*study.TASKS,'rmsnorm'))
    args = p.parse_args()
    root = args.root.resolve()
    if args.phase <= 3:
        out = paired(root, args.phase, args.only)
    else:
        from .performance import report
        out = report(root, args.phase, args.only)
    print(json.dumps(dict(phase=args.phase, provider='scnet', model=MODEL, effort='low', **out),
                     ensure_ascii=False, indent=2, allow_nan=False))
