"""P4.3. Replay the P4.2 evidence locally. No dispatches or imputed outcomes."""
import argparse
from collections import Counter
from copy import deepcopy
import inspect
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.experiments.v018.p1 import read, require
from operator_agent.app import host_workflow as hw
from operator_agent.core.run_contract import digest
from operator_agent.execute import host_task_budget as hb, search_policy
from operator_agent.generate import host_context
from . import p3, p3_audit, p4, p41, p42_audit

TARGET = p4.DOCS/'p43.json'


def rebuild(run, stage, args, snapshot, now, plans, profiles, comparisons):
    """Measure the base materials before the host adds experiments and profile evidence."""
    builder = host_context.build_host_context
    stats = {}

    def measured(*pos, **kw):
        body = builder(*pos, **kw)
        stats['base_bytes'] = len(json.dumps(body, ensure_ascii=False, separators=(',', ':')).encode())
        stats['skill_budget'] = body['material_integrity'].get('skill_budget_per_role')
        require(stats['base_bytes'] <= host_context.MAX_CONTEXT_BYTES, 'Oversized base materials')
        return body

    with patch.object(host_context, 'build_host_context', measured):
        result = p41.context(run, stage, args, snapshot, now, plans, profiles, comparisons)
    return dict(result, **stats)


def replay_slot(work, stage, original):
    run = work/'run'
    control = original['arm']=='A'
    policy = read(run/hb.POLICY)
    state = p3_audit.task_state(run)
    records = state['records']
    row = dict(arm=original['arm'], calls=original['costs']['calls'], verifications=len(records),
               failure=original['failure'], contexts=[], proposals=[], evidence_changes=[],
               actual={k:original[k] for k in 'DVEG'})
    if original.get('before_binding'):
        require(len(records)==1 and original['quota_error']==2056 and not original['costs']['trace'],
                'Missing model prefix')
        return row
    ledger = read(run/hb.MODEL_STATE)
    require(original['costs']['unbound']==1, 'Unexpected opening request count')
    updated = deepcopy(policy)
    if not control:
        require(policy['search_policy']['version']==2, 'Unexpected policy')
        updated['search_policy']['version'] = search_policy.VERSION
    # Reconstruct the original timeline. Never advance it with a hypothetical admission.
    for name in ('run.json','contract.json','declaration.json','preflight.json','seed.json','seed.py',hb.POLICY):
        shutil.copyfile(run/name, stage/name)
    inputs = [e['input'] for e in p3_audit.model.harness.session_events(work/'events')
              if e.get('type')=='tool_call']
    stored = [c['optimization']['experiment'] for c in map(read,(run/'contexts').glob('*.json'))
              if 'optimization' in c]
    stored.sort(key=lambda exp:exp['created_at'])
    plans, profiles, comparisons = {}, [], []
    prefix = dict(state, records=[], final_selection=None)
    before = dict(state, final_selection=None)

    def advance():
        rec = deepcopy(records[len(prefix['records'])])
        n = rec['id']
        shutil.copytree(run/f'verify-{n}', stage/f'verify-{n}')
        if not control:
            result = read(stage/f'verify-{n}/result.json')
            options = dict(record=rec,case_ids=policy['required_case_ids'])
            old = search_policy.evidence_kind(result, version=2, **options)
            require(old==rec['search_evidence'], 'Unreproducible v2 classification')
            new = search_policy.evidence_kind(result, version=search_policy.VERSION, **options)
            if new!=old:
                row['evidence_changes'].append(dict(round=n, original=old, revised=new))
                rec['search_evidence'] = new
        prefix['records'].append(rec)

    advance()
    for args, trace in zip(inputs, original['costs']['trace'], strict=True):
        tool, step, error = trace['tool'], trace['step'], trace.get('error')
        if tool=='profile' and not error:
            profiles.append(read(run/'profiles.json')['entries'][len(profiles)])
        if trace.get('phase')=='profile_compare' and not error:
            comparisons.append(args['experiment_id'])
        if tool!='verify' and trace.get('phase')!='optimize':
            continue
        count = len(prefix['records'])
        snap, now = p41.snapshot(run, updated, prefix, ledger, step, count, None)
        summary = dict(step=step, original=error or 'admit', reservations=count)
        if tool=='verify':
            if not control:
                prior, _ = p41.snapshot(run, policy, before, ledger, step, count, None)
                old = p41.proposal(run, args, prior, policy['search_policy'], plans)
                require(old['gate']==summary['original'], 'v2 gate drift')
                revised = p41.proposal(run, args, snap, updated['search_policy'], plans)
                summary.update(purpose=args.get('verification_purpose','explore'),
                               parent=snap['search']['best'], **revised)
                row['proposals'].append(summary)
            if not error:
                advance()
                eid = args.get('experiment_id')
                if eid in plans:
                    plan = read(run/'experiments'/(eid+'.json'))
                    if plan.get('child_verification_round')==count+1:
                        plans[eid] = plan
            continue
        try:
            inspect.signature(hw.context).bind(**args)
        except TypeError:
            # An invalid argument stopped this tool upstream. Do not strip it
            # and count a synthetic optimization request as a success.
            require(error=='unclassified', 'Unexpected host error')
            row['contexts'].append(dict(summary, gate='invalid_arguments'))
            continue
        result = rebuild(run, stage, args, snap, now, plans, profiles, comparisons)
        row['contexts'].append(dict(summary, **result))
        if not error:
            plan = stored.pop(0)
            require(plan['verification_round']==args['verification_round']
                    and plan['bottleneck_hypothesis']==args.get('hypothesis')
                    and plan['created_at']>=now-1, 'Context prefix drift')
            plans[plan['id']] = plan
    require(not stored and len(prefix['records'])==len(records), 'Incomplete prefix replay')
    return row


def replay(root):
    data = p42_audit.audit(root)
    require(data==read(p42_audit.TARGET), 'P4.2 results changed')
    rows = {}
    with patch.dict(os.environ, p4.local_env(p4.ROOT)):
        for task, group in data['tasks'].items():
            for key, slot in group['slots'].items():
                name = task+'/'+key
                with TemporaryDirectory() as tmp:
                    rows[name] = replay_slot(root/name, Path(tmp).resolve(), slot)
    contexts = [c for r in rows.values() for c in r['contexts']]
    proposals = [p for r in rows.values() for p in r['proposals']]
    require(all(c['gate']=={'context_too_large':'admit', 'context_refused':'admit',
                            'unclassified':'invalid_arguments'}.get(c['original'],c['original'])
                for c in contexts), 'Unexpected optimization context decision')
    require(all(p['gate']==p['original'] or (
        p['original']=='search_final' and p['purpose']=='final' and p['gate']=='admit'
        and p['reason']=='verification_limit') for p in proposals), 'Unexpected verification gate')
    summary = dict(slots=len(rows), calls=sum(r['calls'] for r in rows.values()),
                   verifications=sum(r['verifications'] for r in rows.values()),
                   before_binding=sum(r['calls']==1 and r['failure']=='http_429' for r in rows.values()),
                   contexts=Counter(c['original']+' -> '+c['gate'] for c in contexts),
                   gates=Counter(p['original']+' -> '+p['gate'] for p in proposals),
                   max_inline=max(c.get('inline',0) for c in contexts),
                   max_base_bytes=max(c.get('base_bytes',0) for c in contexts))
    return dict(schema='operator-search-p43-replay-v1', source=digest(data),
                version=search_policy.VERSION, summary=summary, slots=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    result = replay(args.root.resolve())
    if args.write:
        p3.save(TARGET,result)
    if TARGET.exists():
        require(read(TARGET)==result, 'Published results differ from replay')
    print(json.dumps(result['summary'],indent=2))
