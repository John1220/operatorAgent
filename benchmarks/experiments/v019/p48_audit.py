"""P4.8 offline reconstruction. A queued scan, a reservation and a model call are distinct."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from benchmarks.experiments.v018.p1 import read, require, sha
from operator_agent.core.run_contract import digest
from operator_agent.execute import shared_gpu as gpu
from operator_agent.execute.backend_ownership import cleanup_state
from . import p3, p3_audit, p4, p4_score, p44_audit, p46_audit, p47_audit, p48, p48_continue, p48_queue

TARGET=p4.DOCS/'p48.json'


def allocation(folder,floor):
    selection=read(folder/'selection.json')
    if selection['index'] is not None:
        device=read(folder/'device.json')
        require(device['minimum_mib']==floor and device['task']==folder.name
                and device['index']==selection['index'] and not selection['error']
                and read(folder/'pin.json')==dict(index=device['index'],gpu=device['gpu']),
                'Device or threshold drift')
        selection['selection_samples']=device['samples']
    else:
        require(not (folder/'pin.json').exists(),'Unassigned pin')
    scans=p3_audit.lines(folder/'scans.jsonl')
    details=p47_audit.check_scans(scans,selection,floor)
    details.pop('scans')
    return dict(selection,**details,scan_sha256=sha(folder/'scans.jsonl'))


def admission(facts,floor):
    require(facts['minimum_mib']==floor and facts['samples']>=gpu.VERIFY_SAMPLES
            and not gpu.pressure(facts['free_mib'],facts['util_pct'],floor)
            and 0<=facts['elapsed_s']<=gpu.WAIT_SECONDS,'Admission outside limits')
    return {k:facts[k] for k in ('elapsed_s','samples','free_mib','util_pct','minimum_mib')}


def device_audit(work,records,views,floor):
    ready=read(work/'ready.json')
    require(set(ready)=={'deploy','preflight'},'Missing deployment checks')
    result={k:admission(v,floor) for k,v in ready.items()}
    run=work/'run'
    attempts=[]
    remote=(work/'remote').read_text()
    owners={r['owner_invocation_id']:(r,v) for r,v in zip(records,views,strict=True)}
    for req in sorted((run/'tool-calls').glob('*/request.json')):
        call=read(req)
        if call['name']!='operator_verify':
            continue
        key=req.parent.name
        opts=call['arguments']
        state=cleanup_state(req.parent,key)
        body=json.loads(read(req.parent/'result.json')['content'][0]['text'])
        event=body.get('device_event') or {}
        facts=body.get('gpu_admission')
        cleanup=read(req.parent/'owned-cleanup.json')
        ready=len(list(req.parent.glob('owned-session-ready-*')))
        started=(state=='quiescent' and ready==1 and cleanup['sessions_started']==cleanup['sessions_ready']==1)
        require(started or (state=='not_started' and not ready and not cleanup['sessions_started']),
                'Inconsistent device startup evidence')
        item=dict(purpose=opts.get('verification_purpose','explore'),execution=state,
                  reserved=key in owners,event=event.get('reason'),error=body.get('error'),
                  stage=event.get('stage'),started=started)
        if 'elapsed_s' in event:
            item['refusal_wait_s']=event['elapsed_s']
        if key not in owners:
            require(state=='not_started' and item['error'],'Missing verification reservation')
        else:
            rec,view=owners.pop(key)
            require(opts['host']=='h20' and opts['backend']=='ssh' and opts['work_dir']==remote
                    and rec['purpose']==item['purpose'] and rec['gpu_lease_key']=='h20|'+read(work/'setup.json')['gpu']
                    and state==view['remote_execution'],'Verification binding drift')
            item['id']=rec['id']
            if rec['status']=='completed':
                raw=read(Path(rec['evidence']))
                require(raw.get('gpu_admission')==facts and facts and body['verification_reserved'],
                        'Missing shared admission')
                item['admission']=admission(facts,floor)
                require(gpu.measurement_fault(raw['verdicts'])==item['event'] or state!='quiescent',
                        'Device fault drift')
        attempts.append(item)
    require(not owners,'Missing supervisor receipt')
    result['attempts']=sorted(attempts,key=lambda r:r.get('id',99))
    return result


def resources(rows):
    attempts=[a for row in rows for a in row['resource']['attempts']]
    reserved=[a for a in attempts if a['reserved']]
    timed=[v for r in rows for v in r['rounds'] if 'ms' in v]
    waits=[a['admission']['elapsed_s'] for a in reserved if a.get('admission')]
    return dict(attempts=len(attempts),reserved=len(reserved),pre_reservation=len(attempts)-len(reserved),
        started=sum(a['started'] for a in reserved),
        execution=dict(Counter(a['execution'] for a in reserved)),
        events=dict(Counter(a['event'] for a in attempts if a['event'])),
        wait_s=p46_audit.distribution(waits),timed=len(timed),
        contaminated=sum(v.get('contaminated') is True for v in timed),
        shared=sum(v.get('gpu_shared') is True for v in timed))


def groups(rows):
    result=p44_audit.groups_present(rows)
    for key,value in result.items():
        subset=[s for s in rows if s['arm']==key]
        value['resources']=resources(subset)
        value['recovery']=p44_audit.recovery_summary(subset)
    return result


def delays(pair,task,selection,floor):
    losses=[]
    previous=pair/'worker.log'
    for path in sorted((pair/'losses').glob('*/loss.json')):
        info=read(path)
        if info['stage']=='before_deployment':
            require('shared_gpu.Unavailable: '+info['reason'] in previous.read_text(),
                    'No evidence of a deployment refusal')
        saved=path.parent/'work'
        observed=p48_continue.loss(saved,info['reason'])
        require(info==dict(observed,name=info['name']),'Unverified startup loss')
        if (saved/'setup.json').exists():
            require(read(saved/'setup.json')['gpu']==read(pair/task/'pin.json')['gpu'],'Loss on another GPU')
        losses.append(dict(info,task=task,arm=dict(p4_score.sequence())[info['name']]))
        previous=next((p for p in sorted((pair/'recheck').glob('*/*/worker.log'),
                        key=lambda f:int(f.parent.parent.name)) if p.stat().st_mtime>previous.stat().st_mtime),previous)
    selection['recheck']=[]
    for path in sorted((pair/'recheck').glob('*/'+task+'/selection.json'),key=lambda f:int(f.parents[1].name)):
        extra=allocation(path.parent,floor)
        if extra['index'] is not None:
            require(read(path.parent/'pin.json')==read(pair/task/'pin.json'),'Reassigned GPU')
        selection['recheck'].append(extra)
    return losses


def audit(root,partial=False):
    plan=p48.frozen(root)
    tasks,pairs,all_rows,devices,losses={},[],[],{},[]
    amendment=read(root/'continuation.json')
    require(amendment==read(p4.DOCS/'p48-continuation.json') and amendment['parent']==digest(plan)
            and amendment['launcher']==sha(Path(p48_continue.__file__)),'Continuation drift')
    reroute=read(p48_queue.TARGET)
    require(reroute==read(root/'rmsnorm-4/losses/suspended.json')==p48_queue.registration(root)
            and p48.frozen(root/'supplement')==plan,'Whole-pair requeue changed')
    losses.append(reroute['initial'])
    original_pin=allocation(root/'rmsnorm-4/rmsnorm',plan['floors']['rmsnorm'])
    original_pin['queue']=[allocation(path,plan['floors']['rmsnorm'])
                           for path in sorted((root/'rmsnorm-4/queue').glob('*'))]
    for task in p48.TASKS:
        slots={}
        floor=plan['floors'][task]
        for n,order in enumerate(plan['order'],1):
            moved=task==reroute['task'] and n==reroute['pair']
            pair=(root/'supplement' if moved else root)/f'{task}-{n}'
            folder=pair/task
            if partial and not (folder/'pin.json').exists():
                continue
            require(read(pair/'plan.json')==plan and (pair/'pack').resolve()==root/'pack','Local plan drift')
            selection=allocation(folder,floor)
            if moved:
                require(selection['exclude']==reroute['exclude'] and selection['index']!=original_pin['index'],
                        'Requeue conflicts with occupied pair')
            selection['queue']=[allocation(path,floor) for path in sorted((pair/'queue').glob('*'))]
            losses.extend(delays(pair,task,selection,floor))
            devices[pair.name]=selection
            index=selection['index']
            verify=[]
            for j,arm in enumerate(order,1):
                name=f'{n}-{j}'
                work=folder/name
                if partial and not (work/'finished.json').exists():
                    break
                row,records,band=p44_audit.slot(pair,task,name,plan,index)
                require(row['arm']==arm and (not verify or band['created_epoch']>=verify[0][-1]['finished_epoch']-1),
                        'Arm order drift')
                row['resource']=device_audit(work,records,row['rounds'],floor)
                row['name']=name
                slots[name]=row
                verify.append(records)
                all_rows.append(row)
            if len(verify)==2:
                require(verify[0][0]['gpu_lease_key']==verify[1][0]['gpu_lease_key'],'Cross-device pair')
                pairs.append(p4_score.pair(task,n,slots,p4_score.matched(*verify)))
                if not partial:
                    require(read(folder/'done.json')==dict(plan=digest(plan)),'Incomplete pair')
        require(len({s['runner'] for s in slots.values()})<=1,'Runner drift')
        tasks[task]=dict(slots=slots,groups=groups(list(slots.values())))
    totals=groups(all_rows)
    if not partial:
        require(len(pairs)==8 and all(totals[k]['n']==8 for k in 'AB'),'Incomplete experiment')
    original=p44_audit.strict_counts(tasks,[s for s in losses if s['reserved']])
    data=dict(schema='operator-search-p48-results-v1',complete=not partial,plan=digest(plan),
              continuation=digest(amendment),requeue=digest(reroute),initial_device=original_pin,
              startup_losses=losses,original_allocations=original,
              tasks=tasks,groups=totals,devices=devices,pairs=pairs,paired=p4_score.tally(pairs))
    require(not re.search(r'GPU-[a-f0-9]{8}|/(?:Users|home|data3|private|var|tmp)/|Bearer |api_key|kb-[\da-f]{32}|sk-[a-z0-9]{20}',
                          json.dumps(data), re.I),'Private metadata')
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    opts=parser.add_mutually_exclusive_group()
    opts.add_argument('--partial',action='store_true')
    opts.add_argument('--write',action='store_true')
    args=parser.parse_args()
    data=audit(args.root.resolve(),args.partial)
    if args.write:
        p3.save(TARGET,data)
    if not args.partial:
        require(read(TARGET)==data,'Replay mismatch')
    print(json.dumps(data['groups'],indent=2))
