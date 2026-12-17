"""Local P4.1 prefix replay. Read sealed receipts, never run kernels or contact a provider."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.experiments.v018.p1 import read, require
from operator_agent.app import host_workflow as hw, hitl_tools
from operator_agent.core.run_contract import code_hash, digest
from operator_agent.execute import host_task_budget as hb, search_identity, search_policy
from . import p3_audit, p4, p4_audit

TARGET = p4.DOCS/'p41.json'


def snapshot(run, policy, state, ledger, step, count, version):
    """Use the model dispatch that issued the call, and only already settled device work."""
    policy = deepcopy(policy)
    records = deepcopy(state['records'][:count])
    if version == 2:
        rules = policy['search_policy']
        rules.update(version=2, seed_identity=search_identity.identity((run/'seed.py').read_text()))
        for row in records:
            meta = row['search']
            meta['identity'] = search_identity.identity((run/f"verify-{row['id']}"/'candidate.py').read_text())
            if meta.get('parent_round'):
                parent = records[meta['parent_round']-1]['search']['identity']
                meta['direction'] = axis(parent, meta['identity'])
    # P4's first request was outside the binding. Never read future usage into a decision.
    prefix = dict(ledger, records=ledger['records'][:step-1])
    now = prefix['records'][-1]['finished_at']/1000
    require(records[-1]['finished_epoch'] <= now, 'Verification not settled at request')
    prefix['state_hash'] = digest({k:v for k,v in prefix.items() if k != 'state_hash'})
    budget = hb.HostTaskBudget(run, policy['contract_hash'])
    view = dict(state, records=records, max_elapsed_s=now-state['started_epoch'])
    original = hb._read
    with patch.object(budget, '_elapsed', return_value=view['max_elapsed_s']), \
         patch.object(hb.time, 'time', return_value=now), \
         patch.object(hb, '_read', lambda path: prefix if path == run/hb.MODEL_STATE else original(path)):
        result = budget._snapshot(policy, view)
    require(result['model_budget']['receipt_verified'] and not result['unfinished'], 'Bad prefix')
    return result, now


def axis(left, right):
    if left['key'] == right['key']:
        return 'same'
    try:
        return search_identity.direction(left, right)
    except ValueError:
        return 'multiple'


def proposal(run, args, budget, policy, plans):
    intent = args.get('verification_purpose', 'explore')
    parent = budget['best_candidate']['round']
    source = (run/f'verify-{parent}'/'candidate.py').read_text()
    code = args.get('code', source)
    changed = axis(search_identity.identity(source), search_identity.identity(code))
    if 'search' not in budget:
        return dict(axis=changed, gate='control')
    try:
        meta = search_policy.authorize(budget, dict(policy, version=budget['search']['version']),
            code_hash(code), code, intent, args.get('experiment_id'), plans.get)
        return dict(axis=changed, gate='admit', reason=meta['reason'])
    except search_policy.SearchError as error:
        return dict(axis=changed, gate=error.code)


def context(run, stage, args, budget, now, plans, profiles, comparisons):
    """Rebuild even refused payloads in a disposable directory. Publish no hypothetical plans."""
    current = stage/'experiments'
    current.mkdir(exist_ok=True)
    for eid, plan in plans.items():
        (current/(eid+'.json')).write_text(json.dumps(plan))
    entries = []
    for profile in profiles:
        directory = 'profile-' + str(profile['id'])
        if not (stage/directory).exists():
            shutil.copytree(run/directory, stage/directory)
        entries.append(dict(profile, receipt=str(stage/directory/'receipt.json')))
    if entries:
        (stage/'profiles.json').write_text(json.dumps(dict(read(run/'profiles.json'), entries=entries)))
    for eid in comparisons:
        for path in (run/'profile-comparisons').glob(eid+'-*.json'):
            dest = stage/'profile-comparisons'
            dest.mkdir(exist_ok=True)
            shutil.copyfile(path, dest/path.name)
    actual_fit = hw._fit_optimization
    sizes = {}
    def measure(payload):
        # Match the original path lengths, independent of the temporary directory.
        payload.update(run_dir=str(run), evidence=str(run/'contexts'/Path(payload['evidence']).name))
        sizes['full'] = hw.reply_size(payload)
        actual_fit(payload)
        sizes['inline'] = hw.reply_size(payload)

    with patch.object(hb.HostTaskBudget, 'snapshot', return_value=budget), \
         patch.object(hb, 'host_task_enabled', return_value=True), \
         patch.object(hw, '_fit_optimization', measure), patch.object(hw.time, 'time', return_value=now):
        try:
            body = hw.context(**dict(args, run_dir=stage))
        except hitl_tools.ToolError as exc:
            return dict(sizes, gate=exc.code)
    mat = body['context']
    opt = mat['optimization']
    exp = opt['experiment']
    source = (run/f"verify-{args['verification_round']}"/'candidate.py').read_text()
    saved = read(stage/'contexts'/(exp['id']+'.json'))
    require(mat['candidate']['source'] == source and exp['parent_source_hash'] == code_hash(source)
            and exp['parent_verification_round'] == args['verification_round']
            and body['host_task'].get('search') == budget.get('search')
            and body['host_task']['remaining_final'] == 1
            and saved['optimization']['experiment'] == exp
            and saved['optimization']['decision'] == opt['decision']
            and all(saved[k] == mat[k] for k in ('rules', 'authoritative', 'material_integrity',
                                                 'verification_policy', 'candidate', 'feedback'))
            and sizes['inline'] <= hw.CONTEXT_REPLY_LIMIT, 'Lost required optimization evidence')
    if 'search' in budget:
        require(exp['after_reservation'] == budget['reserved']
                and exp['search_task_id'] == budget['task_id'], 'Lost experiment binding')
    (current/(exp['id']+'.json')).unlink()
    return dict(sizes, gate='admit')


def recovery_input(task, policy, ledger, stop):
    """P4 did not store finish_reason on reservations. Join the native end event by slot."""
    limits = ledger['limits']
    records = [dict(status=r['status'], max_output_tokens_reserved=r['max_output_tokens_reserved'],
                    usage=r['usage']) for r in ledger['records']]
    last = records[-1]
    last['finish_reason'] = stop
    remaining = limits['total_output_token_reservations'] - sum(r['max_output_tokens_reserved'] for r in records)
    model = dict(records=records, limits=limits, remaining_output_token_reservations=remaining,
                 unfinished=sum(r['status']=='reserved' for r in records),
                 remaining_calls=limits['max_model_calls']-len(records),
                 provider_output_cap_violation=any((r['usage'] or {}).get('outputTokens', 0)
                     > r['max_output_tokens_reserved'] for r in records))
    facts = {k:task.get(k) for k in ('phase','expired','terminal')}
    facts['records'] = [{k:r.get(k) for k in ('role','status','purpose','full_l2_passed')}
                        for r in task['records']]
    rules = policy.get('search_policy')
    left = (task['started_epoch'] + policy['limits']['wall_clock_s'])*1000 - ledger['records'][-1]['finished_at']
    return [dict(rules, version=2) if rules else None, facts, model, left]


def replay_slot(work, stage, slot):
    run = work/'run'
    policy = read(run/hb.POLICY)
    state = p3_audit.task_state(run)
    ledger = read(run/hb.MODEL_STATE)
    require(hb.HostTaskBudget(run, policy['contract_hash'])._model_budget(policy,state)['receipt_verified'],
            'Full model budget failed audit')
    strict = slot['arm'] == 'B'
    for name in ('run.json','contract.json','declaration.json','preflight.json','seed.json','seed.py',hb.POLICY):
        shutil.copyfile(run/name, stage/name)
    events = p3_audit.model.harness.session_events(work/'events')
    calls = [e['input'] for e in events if e.get('type') == 'tool_call']
    trace = slot['costs']['trace']
    original = [read(path) for path in (run/'contexts').glob('*.json')]
    experiments = sorted((v['optimization']['experiment'] for v in original if 'optimization' in v),
                         key=lambda v:v['created_at'])
    registered, profiles, comparisons = {}, [], []
    ctx, proposals = [], []
    count = 1
    shutil.copytree(run/'verify-1', stage/'verify-1')
    for args, row in zip(calls, trace, strict=True):
        tool, step, error = row['tool'], row['step'], row.get('error')
        if tool == 'profile' and not error:
            profiles.append(read(run/'profiles.json')['entries'][len(profiles)])
        if row.get('phase') == 'profile_compare' and not error:
            comparisons.append(args['experiment_id'])
        if tool != 'verify' and row.get('phase') != 'optimize':
            continue
        snap, now = snapshot(run, policy, state, ledger, step, count, 2 if strict else None)
        result = dict(step=step, original=error or 'admit')
        if tool == 'verify':
            purpose = args.get('verification_purpose', 'explore')
            if strict:
                before, _ = snapshot(run, policy, state, ledger, step, count, 1)
                prior = proposal(run, args, before, policy['search_policy'], registered)
                require(prior['gate'] == result['original'], f'Old gate mismatch {step} {prior}')
            after = proposal(run, args, snap, policy.get('search_policy'), registered)
            result.update(purpose=purpose, parent=snap['best_candidate']['round'], **after)
            if purpose == 'final':
                require(snap['can_reserve_final'] and (not strict or after['gate']=='admit'),
                        'Recommended final blocked')
            proposals.append(result)
            if not error:
                count += 1
                folder = f'verify-{count}'
                shutil.copytree(run/folder, stage/folder)
                eid = args.get('experiment_id')
                if eid and eid in registered:
                    plan = read(run/'experiments'/(eid+'.json'))
                    if plan.get('child_verification_round') == count:
                        registered[eid] = plan
            continue
        if error == 'directory_guard':
            require(args['run_dir'] == 'run', 'Directory guard mismatch')
            continue
        result.update(context(run, stage, args, snap, now, registered, profiles, comparisons))
        ctx.append(result)
        if not error:
            plan = experiments.pop(0)
            require(plan['verification_round'] == args['verification_round']
                    and plan['bottleneck_hypothesis'] == args.get('hypothesis'), 'Request order mismatch')
            registered[plan['id']] = plan
    require(not experiments and count == len(state['records']), 'Incomplete prefix replay')
    return (dict(arm=slot['arm'], failure=slot['failure'], calls=len(ledger['records'])+1,
                 verifications=count, contexts=ctx, proposals=proposals),
            recovery_input(state, policy, ledger, slot['costs']['stop']))


def replay(root):
    data = p4_audit.audit(root)
    require(data == read(p4_audit.TARGET), 'Frozen P4 results changed')
    rows, inputs = {}, []
    with patch.dict(os.environ, p4.local_env(p4.ROOT)):
        for name, group in data['tasks'].items():
            for slot, old in group['slots'].items():
                with TemporaryDirectory() as tmp:
                    key = name+'/'+slot
                    rows[key], item = replay_slot(root/key, Path(tmp).resolve(), old)
                    inputs.append(item)
    js = """import {recoveryEligible} from './host-model-ledger.mjs';
        import {readFileSync} from 'node:fs';
        console.log(JSON.stringify(JSON.parse(readFileSync(0,'utf8')).map(args=>recoveryEligible(...args))));"""
    result = subprocess.run(['node','--input-type=module','-e',js], input=json.dumps(inputs), text=True,
                            cwd=p4.ROOT/'integrations/dsh-operator', check=True, capture_output=True)
    for row, eligible in zip(rows.values(), json.loads(result.stdout), strict=True):
        row['recovery_eligible'] = eligible
        require(eligible == (row['arm']=='B' and row['failure']=='output_limit'), 'Recovery mismatch')
    ctx = [c for r in rows.values() for c in r['contexts']]
    props = [c for r in rows.values() for c in r['proposals']]
    for c in ctx:
        expected = 'admit' if c['original']=='context_too_large' else c['original']
        require(c['gate']==expected, f'Context mismatch {c}')
    summary = dict(slots=len(rows), calls=sum(r['calls'] for r in rows.values()),
        verifications=sum(r['verifications'] for r in rows.values()),
        recovery_eligible=sum(r['recovery_eligible'] for r in rows.values()),
        contexts=Counter(c['original'] for c in ctx), after=Counter(c['gate'] for c in ctx),
        max_inline=max(c.get('inline',0) for c in ctx),
        gates=Counter(c['original']+' -> '+c['gate'] for c in props))
    return dict(schema='operator-search-p41-replay-v1', source=digest(data), summary=summary, slots=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    result = replay(args.root.resolve())
    if args.write:
        p4.save(TARGET,result)
    if TARGET.exists():
        require(read(TARGET)==result, 'Replay drift')
    print(json.dumps(result['summary'],indent=2))
