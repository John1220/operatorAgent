"""Read-only P4.4 audit. Report assigned slots separately from dispatched model sessions."""
import argparse
import json
from pathlib import Path
import re

from benchmarks.experiments.v018.p1 import read, require, sha
from operator_agent.core.run_contract import digest
from operator_agent.execute import host_task_budget as hb
from operator_agent.execute.backend_ownership import cleanup_state
from . import p3, p3_audit, p4, p4_audit, p4_score, p42_audit, p44, p44_devices, p44_rms

TARGET = p4.DOCS/'p44.json'


def device_result(view):
    return (view['status']=='completed' and view['device'] and not view['cache']
            and 'L2' in view['levels'] and view.get('remote_execution')=='quiescent')


def activity(rows):
    """Count reservations separately from H20 work, then count qualifying results."""
    checks = [v for s in rows for v in s['rounds']]
    attempts = [v for s in rows for v in s['rounds'][1:] if v['purpose']=='explore']
    trials = [v for v in attempts if not (v.get('decision') or {}).get('retest_of')]
    results = [v for v in trials if device_result(v)]
    return dict(
        scheduled=len(attempts), retests=len(attempts)-len(trials), new_reserved=len(trials),
        device_results=len(results), full_l2=sum(v['passed'] for v in results),
        comparable=sum(v.get('vs_seed_pct') is not None for v in results),
        sessions_with_exploration=sum(any(v['purpose']=='explore' and device_result(v)
            and not (v.get('decision') or {}).get('retest_of') for v in s['rounds'][1:]) for s in rows),
        no_device=sum(v.get('remote_execution')=='not_started' for v in checks),
        contaminated=sum(v.get('contaminated') is True for v in checks),
        affected_sessions=sum(any(v.get('remote_execution')=='not_started' or v.get('contaminated')
                                  for v in s['rounds']) for s in rows))


def after_resume(run, row, records):
    """A reservation, a real H20 result, and a valid new timing are different observations."""
    recovery = row['recovery']
    costs = row['costs']
    start = recovery['dispatch']
    if not start:
        return
    calls = read(run/hb.MODEL_STATE)['records']
    trace = [t for t in costs['trace'] if t['step'] >= start]
    resume = next((t['step'] for t in trace if t['tool']=='resume' and t['status']=='completed'), None)
    require(bool(resume)==recovery['resumed'], 'Recovery event changed')
    recovery.update(resume_step=resume, calls_after=costs['calls']-start+1,
                    registered_after=0, explored_after=[], completed_after=[],
                    full_l2_after=[], comparable_after=[], final_after_resume=False)
    if not resume:
        return
    # The model call has been settled before the emitted resume tool is run.
    # Only later steps can act on its response.
    step = resume-costs['unbound']-1
    require(step >= 0 and calls[step]['finished_at'] is not None, 'Missing bound resume')
    threshold = calls[step]['finished_at']/1000
    later = [t for t in trace if t['step']>resume]
    registrations = [c['optimization']['experiment'] for c in map(read,(run/'contexts').glob('*.json'))
                     if c.get('phase')=='optimize']
    new = [e for e in registrations if e['created_at'] >= threshold]
    require(len(new)==sum(t.get('phase')=='optimize' and t['status']=='completed' for t in later),
            'Optimization event and saved registration disagree')
    recovery['registered_after'] = len(new)
    for rec, view in zip(records,row['rounds'],strict=True):
        if rec['reserved_epoch'] < threshold:
            continue
        if rec['purpose']=='final':
            recovery['final_after_resume']=True
            continue
        meta = rec['search']
        if rec['role']=='baseline' or meta.get('retest_of'):
            continue
        require(any(t['tool']=='verify' and t.get('experiment_id')==meta.get('experiment_id')
                    for t in later), 'Missing model exploration request after recovery')
        n = rec['id']
        recovery['explored_after'].append(n)
        if device_result(view):
            recovery['completed_after'].append(n)
            if rec['full_l2_passed']:
                recovery['full_l2_after'].append(n)
            if view.get('vs_seed_pct') is not None:
                recovery['comparable_after'].append(n)


def recovery_summary(rows):
    rows = list(rows)
    out = p42_audit.summary(rows)
    rr = [r['recovery'] for r in rows if r['recovery']['dispatch']]
    for k in ('registered_after','explored_after','completed_after','full_l2_after',
              'comparable_after','final_after_resume'):
        out[k] = sum(bool(e[k]) for e in rr)
    out['calls_after'] = sum(r['calls_after'] for r in rr)
    values = [r['tokens_after'] for r in rr]
    out['tokens_after'] = sum(values) if None not in values else None
    return out


def slot(root, task, name, plan, index):
    row, records, band = p42_audit.slot(root, task, name, plan, expected_gpu=index)
    work = root/task/name
    require(band['gpu_index']==index and
            row['policy_version']==(plan['policy_version'] if row['arm']=='B' else None),
            'Changed pin or search version')
    row['gpu_index'] = index
    # warm.deploy_warm copies the frozen Python package and modifies only the remote runner.
    num = '1' if row['arm']=='A' else '2'
    original = root/'pack/runtime'/num/'operator_agent'
    deployed = work.parent/('.runtime-'+name)/'operator_agent'
    require(p3.tree_hash(original)==p3.tree_hash(deployed), 'Deployed package drift')
    after_resume(work/'run',row,records)
    return row, records, band


def deferral(root, plan):
    doc = read(root/'deferral.json')
    work = root/'attention/1-1'
    run = work/'run'
    rec, = p3_audit.task_state(run)['records']
    owner = rec['owner_invocation_id']
    path = run/'tool-calls'/owner
    result = run/'verify-1/result.json'
    receipt = read(result)
    require(doc['plan']==digest(plan) and doc['task']=='attention' and doc['name']=='1-1'
            and doc['arm']=='A' and doc['source_receipt']==sha(result)
            and rec['role']=='baseline' and not rec['full_l2_passed'] and not rec.get('performance')
            and rec['source_hash']==plan['tasks']['attention']['fixture']['seed']
            and cleanup_state(path,owner)=='not_started' and not any(path.glob('owned-session-ready-*'))
            and not any(p.exists() for p in [work/'requests.jsonl',work/'events',run/hb.MODEL_STATE])
            and receipt['levels']==dict(L2=False)
            and 'required GPU selection previously failed' in receipt['verdicts'][-1]['message'],
            'The startup loss must be an unlaunched GPU reservation with no model')
    return dict(doc, preflight_s=read(work/'preflight-cost.json')['seconds'],
                verification_s=round(rec['finished_epoch']-rec['reserved_epoch'],3),
                gpu_index=read(work.parent/'pin.json')['index'])


def preflight_delays(roots):
    delays = []
    for root in roots:
        for file in sorted((root/'preflight-delays').glob('*/*/deferred.json')):
            item = read(file)
            work = file.parent/'work'
            windows = sorted(work.glob('window-*.json'))
            require(not item['allocated'] and len(windows)==3
                    and all(read(p)['action']=='refuse' for p in windows)
                    and item['windows']==[dict(sha256=sha(p),reps=read(p)['reps_completed']) for p in windows]
                    and not any((work/k).exists() for k in ('run/journal.jsonl','run/verify-1','run/'+hb.POLICY,
                                                           'events','requests.jsonl')), 'Allocated slot deferred')
            delays.append(item)
    return delays


def launch_losses(root, capacity, plan):
    losses = []
    for path in sorted(root.parent.glob('p44-startup-*/loss.json')):
        loss = read(path)
        device = read(path.parent/'device.json')
        work = path.parent/loss['task']/loss['name']
        run = work/'run'
        rec, = p3_audit.task_state(run)['records']
        owner = rec['owner_invocation_id']
        control = run/'tool-calls'/owner
        receipt = run/'verify-1/result.json'
        require(loss['capacity']==device['capacity']==digest(capacity)
                and device['gpu_index']==p44_rms.select(device['samples'])==loss['gpu_index']
                and loss['task']=='rmsnorm' and loss['name']==f"{device['pair']}-1"
                and loss['arm']==dict(p4_score.sequence())[loss['name']]
                and rec['role']=='baseline' and not rec['full_l2_passed'] and not rec.get('performance')
                and rec['source_hash']==plan['tasks']['rmsnorm']['fixture']['seed']
                and sha(receipt)==loss['source_receipt']
                and 'required GPU selection previously failed' in read(receipt)['verdicts'][-1]['message']
                and cleanup_state(control,owner)=='not_started' and not any(control.glob('owned-session-ready-*'))
                and not any(p.exists() for p in [work/'requests.jsonl',work/'events',run/hb.MODEL_STATE])
                and loss['verification_reserved']==1 and loss['model_calls']==0,'Unverified device launch loss')
        losses.append(loss)
    return losses


def strict_counts(tasks, losses):
    """Retain the first allocated slot (all endpoints false) for a pre-model startup failure."""
    skipped = {(d['task'],d['name']) for d in losses}
    out = {}
    for arm in 'AB':
        slots = [(t,k,s) for t,task in tasks.items() for k,s in task['slots'].items() if s['arm']==arm]
        observed = [s for t,k,s in slots if (t,k) not in skipped]
        counts = {k:sum(int(s[k]) for s in observed) for k in 'DVEG'}
        out[arm] = dict(n=len(slots), model_sessions=len(observed), **counts,
                        model_calls=sum(s['costs']['calls'] for s in observed),
                        confirmed_tokens=sum(s['costs']['totalTokens'] for s in observed),
                        verifications=sum(len(s['rounds']) for s in observed)+len(slots)-len(observed))
    return out


def groups_present(items):
    groups = {}
    for arm in 'AB':
        rows = [s for s in items if s['arm']==arm]
        if rows:
            groups[arm] = dict(p4_audit.group(rows),activity=activity(rows))
    return groups


def audit(root, *, partial=False):
    additional,plan,amendment = p44_devices.validate(root)
    capacity = read(p44_rms.TARGET)
    require(capacity==p44_rms.correction(root),'RMSNorm memory evidence changed')
    losses = [deferral(root, plan),capacity['loss'],*launch_losses(root,capacity,plan)]
    moves = {}
    for pair in capacity['pairs']:
        if partial and not (p44_rms.location(root,pair)/'device.json').exists():
            break
        moves[pair] = p44_rms.validate(root,pair,capacity)
    other = root.parent/losses[0]['deferred']
    require(p44.frozen_plan(other)==plan and read(root/'attention/pin.json')==
            read(other/'attention/pin.json'), 'Deferral changed plan or device')
    tasks, all_rows, pairs = {}, [], []
    for task in plan['tasks']:
        rows, records = {}, {}
        last = 0
        for name,arm in p4_score.sequence():
            route = amendment['pending'].get(task+'/'+name)
            folder = additional if route else (other if task=='attention' else root)
            index = route['gpu_index'] if route else plan['gpu_index'][task]
            pair = int(name[0])
            if task=='rmsnorm' and pair in capacity['pairs']:
                if pair not in moves:
                    break
                folder,device = moves[pair]
                index = device['gpu_index']
            if partial and not (folder/task/name/'finished.json').is_file():
                break
            row, recs, band = slot(folder,task,name,plan,index)
            require(row['arm']==arm and band['created_epoch']>=last-1, 'Wrong slot order')
            last = recs[-1]['finished_epoch']
            rows[name], records[name] = row, recs
            all_rows.append(row)
        require(len({s['runner'] for s in rows.values()})<=1, 'Transport changed')
        for n in range(1,5):
            if f'{n}-2' in rows:
                left,right = (records[f'{n}-{j}'] for j in (1,2))
                require(left[0]['gpu_lease_key']==right[0]['gpu_lease_key'], 'Device changed within pair')
                comparable = p4_score.matched(left,right)
                pairs.append(p4_score.pair(task,n,rows,comparable))
        tasks[task] = dict(groups=groups_present(list(rows.values())),slots=rows)
    groups = groups_present(all_rows)
    if not partial:
        require(len(pairs)==plan['analysis']['pairs'] and set(groups)==set('AB') and
                all(v['n']==plan['analysis']['per_arm'] for v in groups.values()),'Incomplete schedule')
    recovery = {}
    for name,items in [(t,d['slots'].values()) for t,d in tasks.items()]+[('all',all_rows)]:
        recovery[name]={arm:recovery_summary(s for s in items if s['arm']==arm) for arm in 'AB'}
    summary = dict(schema='operator-search-p44-results-v1',plan=digest(plan),gpu='NVIDIA H20',
        amendment=digest(amendment),capacity=digest(capacity),
        placements={str(k):e for k,(_,e) in moves.items()},
        preflight_delays=preflight_delays([root,other,additional]+[p for p,_ in moves.values()]),
        startup_losses=losses,original_allocations=strict_counts(tasks, losses),
        usage_rule='Groups cover actual model sessions. Unknown usage is excluded from confirmed totals.',
        groups=groups, pairs=pairs, paired=p4_score.tally(pairs), recovery=recovery, tasks=tasks)
    require(not re.search(r'GPU-[a-f0-9]{8}|/(?:Users|home|data3|private|var|tmp)/|Bearer |api_key|kb-[\da-f]{32}|sk-[a-z0-9]{20}',
                          json.dumps(summary), re.I), 'Private metadata in publication')
    return summary


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--partial',action='store_true')
    group.add_argument('--write',action='store_true')
    args = parser.parse_args()
    data = audit(args.root.resolve(),partial=args.partial)
    if args.write:
        p3.save(TARGET,data)
    if TARGET.exists() and not args.partial:
        require(read(TARGET)==data, 'Published results differ from audit')
    print(json.dumps({k:data[k] for k in ('groups','original_allocations','paired','recovery')},indent=2))
