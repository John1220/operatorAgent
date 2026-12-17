"""Offline evidence checks for the frozen six slots. Never dispatch a model or replace a failed run."""
import argparse
from collections import Counter
from decimal import Decimal
import json
import re
from pathlib import Path

from benchmarks.experiments.v014.audit import task_state, verified_candidate
from benchmarks.experiments.v018 import minimax, performance, results
from benchmarks.experiments.v018.p1 import ROOT, model, read, require, sha
from operator_agent.core.contract import load_dict
from operator_agent.core.run_contract import digest
from operator_agent.execute import host_task_budget as hb, search_identity
from operator_agent.execute.backend_ownership import cleanup_state
from operator_agent.execute.search_policy import change
from . import p1_audit, p3, p3_score

DOCS = ROOT/'docs/v019'
METRICS = (*results.PARTS, 'totalTokens')
STACK = ('driver_version', 'torch_version', 'cuda_version', 'triton_version', 'timing_channel',
         'timing_protocol', 'l2_flush_bytes', 'pair_repeat')


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def tool_trace(events):
    """Retain the tool's proposed edit and dispatch order, excluding replies and kernel bodies."""
    outcomes = {e['callId']:e for e in events if e.get('type') == 'tool_result'}
    step = 1
    trace = []
    for event in events:
        if event.get('phase') == 'step_end':
            step += 1
        if event.get('type') != 'tool_call':
            continue
        opt = event.get('input') or {}
        result = outcomes.get(event['callId'], {})
        row = dict(step=step, tool=event['tool'].split('__')[-1].removeprefix('operator_'),
                   status=result.get('status','missing'))
        for key in ('phase','verification_round','verification_purpose','experiment_id','kind'):
            if key in opt and (isinstance(opt[key],int) or re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',str(opt[key]))):
                row[key] = opt[key]
        if row.get('phase') == 'optimize' and opt.get('change_description'):
            row['proposal'] = opt['change_description']
        if row['status'] != 'completed':
            code = re.search(r'"error"\s*:\s*"([a-z_]{1,64})"',str(result.get('result','')))
            row['error'] = code.group(1) if code else 'unclassified'
            if rejected_directory(event, result):
                row['error'] = 'directory_guard'
            if row['tool'] == 'verify' and opt.get('code'):
                row['rejected_config'] = search_identity.identity(opt['code'], version=1).get('config')
        trace.append(row)
    return trace


def rejected_directory(event, result):
    # A bound host rejects a mistyped task directory before dispatch.
    # Only the exact host refusal qualifies. Never accept a successful foreign call.
    directory = event['input'].get('run_dir')
    rejected = ((event['tool'].endswith('__operator_context') and directory == 'run')
                or (event['tool'] in ('mcp__operator__operator_verify','mcp__operator__operator_status')
                    and isinstance(directory,str)
                    and Path(directory).is_absolute()))
    return (rejected
            and result.get('status') == 'error' and result.get('result') ==
            'Error: 请保留当前任务目录；开始独立的新任务需用户直接输入 /op new。')


def model_cost(work, arm, frozen, gpu, *, prompt=p3.PROMPT, usage_check=minimax.usage):
    run = work/'run'
    if arm == 'C':
        require(not any(p.exists() for p in (work/'requests.jsonl', work/'events', work/'usage.jsonl',
                                             run/hb.MODEL_STATE)), 'Model entered C')
        return dict(calls=0, bound=0, **{k: 0 for k in METRICS}, errors=[], steps=[], invalid=0,
                    reasoning_tokens=0, missing_usage=0, retries=0, tool_calls=0)
    reqs, usage = lines(work/'requests.jsonl'), lines(work/'usage.jsonl')
    require(not (work/'rejected.jsonl').exists()
            and len(reqs) <= frozen['physical_call_limit']
            and (work/'prompt.txt').read_text() == prompt.format(
                run=run, remote=(work/'remote').read_text()), 'Dispatch limit, guard or prompt changed')
    session = results.measure(work, model_id=frozen['model'], effort=frozen['effort'])
    ledger = results.ledger_check(run, session['steps'], provider=frozen['provider'], model_id=frozen['model'])
    checks = usage_check(reqs, usage, session['steps'], effort=frozen['effort'])
    by_call = {u['call']:u for u in usage}
    for i, step in enumerate(session['steps'],1):
        step['reasoning_tokens'] = by_call.get(i,{}).get('reasoning')
    returned = len(reqs)-checks.get('unconfirmed_responses',0)
    require(session['mode'] == 'operator' and session['tools'] == 15
            and session['budget'] == frozen['budget'] and session['gpu'] == gpu
            and ledger <= frozen['budget']['max_model_calls']
            and session['tool_version'] == frozen['versions'][arm]
            and session['preset'] == frozen['runtimes']['1' if arm == 'A' else '2']['preset']
            and checks['returned_models'] == ({frozen.get('returned_model', frozen['model']): returned}
                                               if returned else {}),
            'Wrong arm, provider or cap')
    events = model.harness.session_events(work/'events')
    calls = [e for e in events if e.get('type') == 'tool_call']
    outcomes = {e['callId']:e for e in events if e.get('type')=='tool_result'}
    if calls:
        require(calls[0]['tool'].endswith('__operator_resume') and
                all(e['input'].get('run_dir', str(run)) == str(run)
                    or rejected_directory(e,outcomes.get(e['callId'],{})) for e in calls),
                'Session escaped the frozen directory')
    else:
        # A quota rejection can precede the first operator_resume. It consumed
        # an allocation and an HTTP request, with no bound calls or model output.
        require(ledger == 0 and len(reqs)==1 and checks.get('failed_responses') ==
                [dict(call=1,status=429,totalTokens=None)]
                and len(task_state(run)['records'])==1 and session['missing_usage']==1,
                'No opening resume or verified pre-binding quota rejection')
    explicit = [e for e in calls if e['tool'].endswith('__operator_verify')
                and e['input'].get('verification_purpose') == 'final']
    if any(r['purpose'] == 'final' for r in task_state(run)['records']):
        require(explicit, 'Independent final was not initiated by the model')
    out = {k:session[k] for k in (*METRICS, 'calls', 'steps', 'errors', 'invalid', 'tool_calls',
                                   'stop', 'exit_code', 'elapsed_s', 'missing_usage')}
    out.update(checks, trace=tool_trace(events), bound=ledger, unbound=len(reqs)-ledger, retries=len(reqs)-len(session['steps']),
               final_attempts=len(explicit), truncated=sum(bool(u.get('truncated')) for u in usage))
    return out


def inspect(run, rec, fixture, setup, contract, *, identity_version=1):
    row = dict(n=rec['id'], source=rec['source_hash'], status=rec['status'], purpose=rec['purpose'],
               seconds=round(rec['finished_epoch']-rec['reserved_epoch'], 3))
    if rec['status'] != 'completed':
        require(rec['status'] in ('failed','cancelled'), 'Unfinished verification')
        return row, None
    folder = Path(rec['evidence']).parent
    raw = verified_candidate(folder/'candidate.py')
    bind = raw['binding']
    require(folder == run/f"verify-{raw['round']}" and raw['source_hash'] == row['source']
            and bind['contract_hash'] == raw['contract_hash'] == contract.hash
            and digest(raw['contract']['contract']) == digest(read(run/'contract.json')['contract'])
            and bind['tool_version'] == setup['tool_version'] and raw['backend'] == 'ssh'
            and bind['pinned_target']['host'] == 'h20' and bind['pinned_target']['gpu'] == setup['gpu']
            and rec['gpu_lease_key'] == 'h20|'+setup['gpu'], 'Evidence identity changed')
    verdicts = {v['level']:v['metrics'] for v in raw['verdicts']}
    correctness = verdicts.get('L2',{}).get('correctness',{})
    cases = correctness.get('cases', [])
    row.update(verification_round=raw['round'], passed=rec['full_l2_passed'], levels=raw['levels'],
               device=raw['environment'].get('device') == 'cuda' and raw['environment'].get('name') == 'NVIDIA H20',
               cache=bool(raw.get('cache_hit') or bind.get('cached_from')),
               suite=correctness.get('suite_hash'), cases=dict(Counter(c['verdict'] for c in cases)),
               failed=[c['case_id'] for c in cases if c['verdict'] == 'failed'], kind=raw['route']['kind'])
    identity = search_identity.identity((folder/'candidate.py').read_text(), version=identity_version)
    row['config'] = identity.get('config')
    if rec.get('search'):
        require(identity == rec['search']['identity'], 'Candidate identity differs from reservation')
        row['decision'] = {k:v for k,v in rec['search'].items() if k != 'identity'}
    if rec['full_l2_passed']:
        # P1 checks primary fidelity, all 15 references and the complete L3 projection.
        checked = p1_audit.inspect_round(run, dict(row, n=raw['round']), rec, contract, fixture)
        row.update(checked, n=rec['id'])
        timing = verdicts['L3']
        require(rec['performance']['gpu_uuid'] == setup['gpu']
                and hb._performance_facts(raw) == rec['performance'], 'Timing projection drift')
        row['sample_runs'] = timing['runs']
        row['sample_ms'] = round(timing['avg_time_ms']*timing['runs'], 6)
    return row, identity


def registration(run, row, previous):
    path = run/'experiments'
    found = [e for e in map(read, path.glob('*.json'))
             if e.get('child_verification_round') == row.get('verification_round')
             and e.get('child_source_hash') == row['source']]
    if not found:
        return None
    e, = found
    original = read(run/'contexts'/(e['id']+'.json'))['optimization']['experiment']
    fields = ('id','created_at','parent_source_hash','parent_verification_round','bottleneck_hypothesis',
              'expected_metric_change','change_description')
    require(all(e.get(k) == original.get(k) for k in fields)
            and e['created_at'] <= row['reserved_at'], 'Experiment not registered before verification')
    parent = next(r for r in previous if r.get('verification_round') == e['parent_verification_round'])
    require(parent['source'] == e['parent_source_hash'], 'Parent mismatch')
    return {k: e.get(k) for k in fields if k != 'created_at'}


def audit_slot(work, arm, frozen, gpu, *, prompt=p3.PROMPT, fixture=None, usage_check=minimax.usage):
    run = work/'run'
    setup = read(work/'setup.json')
    if fixture is None:
        fixture = read(DOCS/'p0-evidence.json')['fixtures']['matmul']
    policy = read(run/hb.POLICY)
    contract = load_dict(read(run/'contract.json')['contract'])
    state = task_state(run)
    strict = arm == 'B'
    version = frozen.get('policy_version', 1) if strict else 1
    if strict:
        require(policy.get('search_policy', {}).get('version') == version, 'Search version drift')
    require(setup['gpu'] == gpu and setup['tool_version'] == frozen['versions'][arm]
            and setup['declaration'] == frozen['declaration'] == read(run/'declaration.json')
            and policy['limits'] == dict(frozen['budget'], final_reserve=1)
            and state['policy_hash'] == digest(policy)
            and policy.get('search_policy',{}).get('mode') == ('improve_seed' if strict else None)
            and 'candidate_plan' not in policy and setup['budget'] == frozen['budget']
            and sorted(policy['required_case_ids']) == sorted(fixture['cases'])
            and contract.correctness_suite.digest() == fixture['suite']
            and contract.min_speedup == fixture['min_speedup']
            and contract.hash == fixture['contract'] == frozen['contract'] == policy['contract_hash']
            and sha(work/'seed.py') == sha(run/'seed.py') == frozen['seed'], 'Setup drift')
    band, windows = p1_audit.preflight(work, setup, fixture)
    records = state['records']
    require(1 <= len(records) <= 5 and records[0]['source_hash'] == frozen['seed']
            and sum(r['purpose'] == 'explore' for r in records) <= 4
            and all(r['purpose'] == 'explore' for r in records[:-1]), 'Slot budget changed')
    if arm == 'C':
        require([r['source_hash'] for r in records[1:4]] == frozen['variants'], 'Wrong C sequence')
    cost = model_cost(work, arm, frozen, gpu, prompt=prompt, usage_check=usage_check)
    projection = hb._selection(records, band['pct'], band, strict=strict)
    rows, seen = [], set()
    for item in records:
        if item.get('owner_invocation_id'):
            owner = run/'tool-calls'/item['owner_invocation_id']
            receipt = read(owner/'owned-cleanup.json')
            remote = cleanup_state(owner, item['owner_invocation_id'])
            # A busy pinned device can reject startup before any session exists.
            # Retain the spent verification and never accept positive evidence from it.
            never_started = (remote=='not_started' and not item.get('performance')
                             and not item.get('full_l2_passed') and not any(owner.glob('owned-session-ready-*')))
            require(receipt.get('confirmed') is True or remote=='quiescent' or never_started,
                    'Unconfirmed remote cleanup')
    threshold = max(Decimal('2.5'), Decimal(str(band['pct'])))
    first_gain = None
    for record, choice in zip(records, projection['candidates'], strict=True):
        row, identity = inspect(run, record, fixture, setup, contract, identity_version=version)
        row.update(reserved_at=record['reserved_epoch'], promoted=choice['promoted'], reason=choice['reason'])
        if row['purpose'] == 'explore' and rows and identity:
            row['experiment'] = registration(run, row, rows)
            if strict and row['decision'].get('experiment_id'):
                require(row['experiment']['id'] == row['decision']['experiment_id']
                        and row['decision']['parent_round'] == row['experiment']['parent_verification_round'],
                        'Unmatched experiment ID or parent')
            if p3_score.qualify(row, record, records[0], band):
                if identity['key'] not in seen and choice['reason'] != 'compiled_duplicate':
                    delta = change(rows[0]['ms'], row['ms'])
                    row['vs_seed_pct'] = round(float(delta), 6)
                    seen.add(identity['key'])
                    if delta > threshold and first_gain is None:
                        bound = read(run/hb.MODEL_STATE)['records'] if (run/hb.MODEL_STATE).exists() else []
                        calls = sum(i['reserved_at'] <= record['finished_epoch']*1000 for i in bound)
                        calls += cost.get('unbound', 0)
                        first_gain = dict(n=row['n'], calls=calls,
                            tokens=sum(step['totalTokens'] for step in cost['steps'][:calls]),
                            seconds=round(record['finished_epoch']-state['started_epoch'], 3))
        if not rows:
            seen.add(identity['key'])
        row.pop('reserved_at')
        if choice['delta_vs_best_pct'] is not None:
            row['vs_best_pct'] = round(choice['delta_vs_best_pct'], 6)
        rows.append(row)
    endpoints = p3_score.endpoints(records, rows, band, contract.min_speedup, strict=strict)
    if endpoints['D']:
        selected = state['final_selection']
        delivery = hb._delivery_formal(records, records[-1], band, contract.min_speedup, strict=strict)
        require(state['phase'] == 'final_complete' and selected['policy'] == 'ledger_recommended_default'
                and selected['submitted_source'] is None and not selected['override']
                and selected['actual_source'] == selected['recommended_source'] == rows[-1]['source']
                and selected['recommended_round'] == endpoints['best_round']
                and delivery['baseline_round'] == rows[0]['verification_round'], 'Final selection mismatch')
    captures = performance.profiles(run, dict(rounds=rows, gpu=gpu, contract=contract.hash))
    require(sum(p['kind']=='ncu' for p in captures)<=2 and sum(p['kind']=='nsys' for p in captures)<=1,
            'Profile budget exceeded')
    cost.update(wall_s=read(work/'finished.json')['seconds'],
                preflight_s=read(work/'preflight-cost.json')['seconds'],
                verify_s=round(sum(r['seconds'] for r in rows), 3),
                profile_s=round(sum(p['wall_s'] for p in captures), 3),
                candidate_samples_ms=round(sum(r.get('sample_ms',0) for r in rows), 6))
    return dict(arm=arm, version=setup['tool_version'], policy_hash=state['policy_hash'],
                phase=state['phase'], windows=windows, band_pct=band['pct'], rounds=rows,
                distinct=len(seen)-1, first_gain=first_gain, costs=cost, profiles=captures,
                stack={k:records[0]['performance'][k] for k in STACK}, **endpoints), records, band


def aggregate(items):
    totals = {k:sum(int(item[k]) for item in items) for k in ('D','V','E','G','distinct')}
    costs = {k:round(sum(row['costs'][k] for row in items), 6) for k in (*METRICS, 'reasoning_tokens',
             'calls','bound','missing_usage','retries','tool_calls','invalid','wall_s',
             'preflight_s','verify_s','profile_s','candidate_samples_ms')}
    costs.update(above_requested_budget=sum(row['costs'].get('above_requested_budget', 0) for row in items),
                 max_reasoning_reported=max(row['costs'].get('max_reasoning_reported',0) for row in items))
    totals.update(costs=costs, n=len(items),
        verifications=sum(len(item['rounds']) for item in items),
        attempts=sum(1 for item in items for r in item['rounds'][1:] if r['purpose']=='explore'),
        repair_attempts=sum(1 for item in items for r in item['rounds']
                            if (r.get('decision') or {}).get('repair_of')),
        final_submitted=sum(item['rounds'][-1]['purpose']=='final' for item in items),
        profiles=sum(len(item['profiles']) for item in items),
        reached_exploration_threshold=sum(bool(item['first_gain']) for item in items),
        retained=sum(bool(item['first_gain'] and item['E']) for item in items))
    for key in ('E','G'):
        totals['tokens_per_'+key] = (costs['totalTokens']/totals[key]
                                      if totals[key] and costs['calls'] and not costs['missing_usage'] else None)
    return totals


def audit(root):
    frozen = read(root/'plan.json')
    require(frozen == read(DOCS/'p3-plan.json') == dict(p3.plan(), runtimes=frozen['runtimes']),
            'Frozen plan changed')
    for index, runtime in frozen['runtimes'].items():
        require(p3.tree_hash(root/'runtime'/index) == runtime['tree'], 'Runtime changed')
    pin = read(root/'pin.json')
    slots, records, windows, pairs = {}, {}, {}, []
    last_finished = 0
    for name, arm in p3.sequence():
        work = root/name
        slots[name], records[name], windows[name] = audit_slot(work, arm, frozen, pin['gpu'])
        require(windows[name]['gpu_index'] == pin['index']
                and windows[name]['created_epoch'] >= last_finished-1, 'GPU or slot order changed')
        last_finished = records[name][-1]['finished_epoch']
    require(len({digest(s['stack']) for s in slots.values()}) == 1, 'Different timing stacks')
    for repeat, order in enumerate(frozen['order'], 1):
        a,b,c = (f'{repeat}-{order.index(arm)+1}' for arm in 'ABC')
        pair = p3_score.compare(slots[b], slots[c], records[b], records[c], windows[b], windows[c])
        pair.update(repeat=repeat, A=a, B=b, C=c, B_minus_A_delta_pp=(
            round(slots[b]['delta_pct'] - slots[a]['delta_pct'],6)
            if slots[a]['V'] and slots[b]['V'] else None))
        pairs.append(pair)
    groups = {arm:aggregate([row for row in slots.values() if row['arm']==arm]) for arm in 'ABC'}
    return dict(schema='operator-search-p3-results-v1', plan=digest(frozen), gpu='NVIDIA H20',
                same_gpu=True, stack=slots['1-1']['stack'], groups=groups, pairs=pairs, slots=slots)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    data = audit(args.root.resolve())
    target = DOCS/'p3.json'
    if args.write:
        p3.save(target, data)
    if target.exists():
        require(read(target) == data, 'Published summary differs from sealed data')
    print(json.dumps(dict(groups=data['groups'],pairs=data['pairs']), indent=2))
