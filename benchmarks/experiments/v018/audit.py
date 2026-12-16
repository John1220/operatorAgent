"""Offline checks against DSH dispatches, host reservations and sealed H20 receipts."""
import json
import os
from collections import Counter

from benchmarks.experiments.v014.audit import final_source, require, sha, task_state, verified_candidate
from operator_agent.app.hitl_tools import build_task
from operator_agent.core.contract import freeze_from_task
from operator_agent.core.run_contract import code_hash, digest
from .p1 import ARMS, BUDGET, CONTROL, LIMIT, MODEL, PLUGIN, TASKS, inputs, model, prompt, read

PARTS = ('inputTokens', 'cacheReadTokens', 'cacheWriteTokens', 'outputTokens')


def tokens(usage):
    parts = [usage.get(k, 0) for k in PARTS]
    require(all(type(n) is int and n >= 0 for n in parts) and parts[-1] <= LIMIT
            and type(usage.get('totalTokens')) is int and 0 < sum(parts) == usage['totalTokens'],
            'Unconfirmed usage')
    return dict(zip(PARTS, parts), totalTokens=sum(parts))


def measure(work, arm):
    events = model.harness.session_events(work/'events')
    requests = [json.loads(line) for line in (work/'requests.jsonl').read_text().splitlines()]
    ledger = read(work/'run/host-model-budget.json')
    tools = requests[0]['tools']
    expected = {'mcp__operator__'+name for name in read(PLUGIN/'manifest.json')['host_tools']}
    require((set(tools) == expected if arm == 'operator' else set(tools) > expected)
            and all(req['tools'] == tools and req['dedicated'] == (arm == 'operator')
                    and req['effort'] == 'low' and req['model'] == MODEL and req['limit'] == LIMIT
                    for req in requests), 'Model or tool scope drift')
    steps, actions = [], []
    for e in events:
        if e.get('type') == 'tool_call':
            args = e['input']
            action = e['tool'].removeprefix('mcp__operator__operator_')
            phase = args.get('phase') or args.get('verification_purpose')
            actions.append(action + ('/'+phase if phase else ''))
        if e.get('phase') == 'step_end':
            steps.append(dict(tools=actions, **tokens(e['usage'])))
            actions = []
    require(len(steps) == len(requests) == len(ledger['records'])+1 and not actions
            and steps[0]['tools'][:1] == ['prepare']
            and len(steps) <= BUDGET['max_model_calls']+1, 'Missing or extra dispatch')
    for rec, step in zip(ledger['records'], steps[1:], strict=True):
        require(rec['provider'] == 'scnet' and rec['model'] == MODEL and rec['status'] == 'answered'
                and all(step[k] == v for k, v in tokens(rec['usage']).items()), 'Host ledger drift')
    visible = next((i for i, req in enumerate(requests, 1) if req['automatic']), None)
    end, = [e['reason']['kind'] for e in events if e.get('phase') == 'turn_end']
    return dict(calls=len(steps), visible_tools=len(tools), tool_calls=sum(len(s['tools']) for s in steps),
                auto_summary_first_request=visible, end=end, steps=steps,
                **{k: sum(s[k] for s in steps) for k in (*PARTS, 'totalTokens')})


def inspect(work, task, arm):
    meta = read(work/'meta.json')
    run = work/'run'
    decl, seed = inputs(task)
    text = prompt(work, (work/'remote').read_text(), decl, seed)
    require((work/'prompt.txt').read_text() == text and meta['prompt'] == sha(work/'prompt.txt')
            and read(run/'declaration.json') == decl, 'Task drift')
    policy = read(run/'host-task-policy.json')
    contract = freeze_from_task(build_task(decl))
    suite = contract.correctness_suite
    ids = sorted(c.case_id for c in suite.cases)
    require(policy['limits'] == dict(BUDGET, final_reserve=1) and policy['contract_hash'] == contract.hash
            and sorted(policy['required_case_ids']) == ids, 'Contract or budget drift')
    state = task_state(run)
    rounds = []
    for i, record in enumerate(state['records'], 1):
        src = run/f'verify-{i}/candidate.py'
        r = verified_candidate(src)
        owner = record['owner_invocation_id']
        result = read(run/'tool-calls'/owner/'result.json')
        receipt = json.loads(result['content'][0]['text'])
        require(receipt['invocation_id'] == owner and receipt['verification_purpose'] == record['purpose']
                and all(receipt[k] == r[k] for k in ('source_hash', 'contract_hash', 'round', 'levels')),
                'Tool receipt drift')
        b = r['binding']
        target = b['pinned_target']
        require(record['status'] == 'completed' and i == record['id'] == r['round']
                and record['source_hash'] == r['source_hash'] == b['source_hash']
                and contract.hash == r['contract_hash'] == b['contract_hash'] == r['contract']['hash']
                and digest(r['contract']['contract']) == digest(contract.as_dict())
                and target['host'] == 'h20' and target['gpu'] == meta['gpu']
                and record['gpu_lease_key'] == 'h20|'+meta['gpu']
                and r['environment'] == b['environment'] and r['environment']['name'] == 'NVIDIA H20'
                and r['environment']['device'] == 'cuda' and r['backend'] == 'ssh'
                and r['stop_after'] == b['stop_after'] == 'L2'
                and b['tool_version'] == meta.get('tool_version', 33) in (33, 34, 35)
                and r['ok'] and r['evidence_complete'] and not r.get('cache_hit')
                and 'cached_from' not in b, 'Invalid H20 evidence')
        if i == 1 and seed:
            require(r['source_hash'] == code_hash(seed) == sha(work/'seed.py'), 'Seed changed')
        metrics = next((v['metrics'] for v in r['verdicts'] if v['level'] == 'L2'), {})
        checks = metrics.get('correctness', {})
        cases = checks.get('cases', [])
        if 'L2' in r['levels']:
            require(checks['suite_hash'] == suite.digest() and sorted(c['case_id'] for c in cases) == ids,
                    'Suite drift')
        passed = r['levels'].get('L2') is True
        require(record['full_l2_passed'] is passed and r['passed'] is passed and
                (not passed or (r['levels']['L1'] and all(c['verdict'] == 'passed' for c in cases))),
                'Inconsistent L2')
        rounds.append(dict(round=i, source=r['source_hash'], purpose=record['purpose'], levels=r['levels'],
                           kind=r['route']['kind'], cases=dict(Counter(c['verdict'] for c in cases)),
                           failed={c['case_id']: c['metrics'].get('first_bad_index')
                                   for c in cases if c['verdict'] == 'failed'},
                           primary={k: metrics[k] for k in ('matched_ratio', 'first_bad_index', 'bad_elements',
                                                            'compared_elements', 'max_error') if k in metrics}))
    if task in ('attention', 'matmul'):
        require(rounds[0]['kind'] == 'numeric' and rounds[0]['levels'] == dict(L1=True, L2=False),
                'Expected numerical failure not reproduced')
    success = state.get('phase') == 'final_complete' and state['records'][-1]['full_l2_passed']
    if success:
        final_source(run)
    contexts = [read(f) for f in (run/'contexts').glob('*.json')]
    repairs = []
    for c in contexts:
        require(c['contract_hash'] == contract.hash and (c['phase'] != 'repair' or any(
            x['source'] == c['candidate']['source_hash'] and not x['levels'].get('L2') for x in rounds)),
            'Context drift')
        if c['phase'] == 'repair':
            repairs.append(dict(source=c['candidate']['source_hash'], diagnosis=c['diagnosis']['state'],
                                findings=[f['kind'] for f in c['diagnosis']['findings']],
                                verdicts=c['feedback']['verdicts']))
    return dict(**measure(work, arm), **meta, contract=contract.hash, suite=suite.digest(),
                rounds=rounds, final_pass=success, contexts=dict(Counter(c['phase'] for c in contexts)),
                repair_evidence=sorted(repairs, key=lambda item: item['source']),
                repairs=max(0, sum(x['purpose'] == 'explore' for x in rounds)-1))


def report(root):
    before = os.environ.get('OPERATOR_AGENT_INSTALLED_PY312')
    try:
        os.environ['OPERATOR_AGENT_INSTALLED_PY312'] = '1'
        return compare(root)
    finally:
        if before is None:
            os.environ.pop('OPERATOR_AGENT_INSTALLED_PY312', None)
        else:
            os.environ['OPERATOR_AGENT_INSTALLED_PY312'] = before


def compare(root):
    pairs = {}
    for task in TASKS + ((CONTROL,) if (root/CONTROL).exists() else ()):
        pair = {arm: inspect(root/task/arm, task, arm) for arm in ARMS}
        for key in ('gpu', 'contract', 'suite'):
            require(pair['generic'][key] == pair['operator'][key], 'Different '+key)
        if task in ('attention', 'matmul'):
            a, b = (pair[arm]['rounds'][0] for arm in ARMS)
            require(a['source'] == b['source'] and a['failed'] == b['failed']
                    and a['primary'].get('first_bad_index') == b['primary'].get('first_bad_index'),
                    'Different starting failures')
        pairs[task] = pair
    totals = {}
    for arm in ARMS:
        rows = [pairs[t][arm] for t in TASKS]
        totals[arm] = {k: sum(r[k] for r in rows) for k in
                       (*PARTS, 'totalTokens', 'calls', 'tool_calls', 'repairs', 'final_pass')}
    return dict(model=MODEL, provider='scnet', effort='low', budget=BUDGET, tasks=TASKS,
                totals=totals, pairs=pairs)
