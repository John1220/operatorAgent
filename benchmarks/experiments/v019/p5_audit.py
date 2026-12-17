"""Independent P5 audit. Reads sealed evidence, never dispatches a tool or loads candidate code."""
import argparse
import json
from pathlib import Path
import re

from benchmarks.experiments.v014.audit import task_state
from benchmarks.experiments.v018 import minimax, results
from benchmarks.experiments.v018.p1 import PLUGIN, read, require, sha
from operator_agent.core.contract import load_dict
from operator_agent.core.run_contract import digest
from operator_agent.execute import host_task_budget as hb
from operator_agent.execute.backend_ownership import cleanup_state
from . import p1_audit, p3, p3_audit, p3_score, p4, p48_audit, p5, p5_continue

TARGET=p4.DOCS/'p5.json'


def evaluate(name, group):
    completed=group['distinct']==10 and group['V'] and group['reservations']==12
    if name=='interrupt':
        return completed and group['restart_verified'] and len(group['sessions'])==2
    return completed and len(group['sessions'])==1


def verify_restart(run, first, second):
    """A fresh provider session must resume the exact prefix, not restore an empty ledger."""
    before, after = task_state(first), task_state(run)
    locked=('task_id','policy_hash','started_epoch','started_monotonic')
    require(all(before[k]==after[k] for k in locked) and before['records']==after['records'][:6]
            and not before['terminal'] and (run/'journal.jsonl').read_bytes().startswith(
                (first/'journal.jsonl').read_bytes()), 'Task reset across checkpoint')
    old, new=(read(p/hb.MODEL_STATE) for p in (first,run))
    used=len(old['records'])
    require(used and new['records'][:used]==old['records'] and len(new['records'])>used
            and old['records'][-1]['session_id']!=new['records'][used]['session_id']
            and old['records'][-1]['owner_pid']!=new['records'][used]['owner_pid']
            and old['records'][-1]['lease_id']!=new['records'][used]['lease_id'], 'Model lease reset or reused')
    resume=read(second/'resume.json')['host_task']
    require(resume['reserved']==6 and resume['remaining_exploration']==5 and resume['remaining_final']==1
            and resume['search']['distinct']==resume['search']['gap']==5
            and resume['search']['best']==read(first/'checkpoint.json')['best']
            and resume['model_budget']['receipt_verified'] and resume['model_budget']['calls']['reserved']==used
            and resume['model_budget']['calls']['remaining']==48-used
            and resume['model_budget']['tokens']['output_reserved']==used*16000, 'Recovery missed progress or reset model budget')
    return True


def sessions(name,work,plan,state):
    run=work/'run'
    all_steps=[]
    sessions=[]
    final_calls=[]
    for i,part in enumerate(sorted(work.glob('part*')),1):
        prompt=p5.COMMON+(p5.CHECKPOINT if name=='interrupt' and i==1 else '')
        require((part/'prompt.txt').read_text()==prompt.format(run=run,remote=(work/'remote').read_text())
                and sha(part/hb.POLICY)==sha(run/hb.POLICY) and not (part/'rejected.jsonl').exists(),
                'Unregistered prompt, policy or provider request')
        rows=results.measure(part,model_id=plan['model'],effort='low')
        require(rows['budget']==plan['budget'] and rows['tools']==15 and rows['mode']=='operator'
                and rows['gpu']==read(work/'setup.json')['gpu'] and rows['tool_version']==plan['tool_version']
                and rows['preset']==sha(PLUGIN/'operator-preset.mjs'),'Session binding drift')
        receipts=p3_audit.lines(part/'usage.jsonl')
        checks=minimax.usage(p3_audit.lines(part/'requests.jsonl'),receipts,rows['steps'],effort='low')
        require(checks['returned_models']=={plan['model']:rows['calls']},'Wrong returned model')
        all_steps.extend(rows['steps'])
        events=p3_audit.model.harness.session_events(part/'events')
        calls=[e for e in events if e.get('type')=='tool_call']
        outcomes={e['callId']:e for e in events if e.get('type')=='tool_result'}
        require(calls and calls[0]['tool'].endswith('__operator_resume') and all(
            e['input'].get('run_dir',str(run))==str(run) or
            p3_audit.rejected_directory(e,outcomes.get(e['callId'],{})) for e in calls),'Directory drift')
        resume=read(part/'resume.json')['host_task']
        require(resume['task_id']==state['task_id'] and resume['policy_hash']==state['policy_hash']
                and resume['deadline_epoch']==state['started_epoch']+5400 and resume['limits']==dict(
                    plan['budget'],final_reserve=1),'Task policy or deadline changed')
        final_calls.extend(e['input'] for e in calls if e['tool'].endswith('__operator_verify')
                           and e['input'].get('verification_purpose')=='final')
        trace=p3_audit.tool_trace(events)
        sessions.append(dict(calls=rows['calls'], stop=rows['stop'], tokens=rows['totalTokens'],
            reasoning_tokens=checks['reasoning_tokens'], truncated=sum(bool(r.get('truncated')) for r in receipts),
            invalid=rows['invalid'], tool_calls=len(calls), elapsed_s=rows['elapsed_s'],
            errors=[dict(step=r['step'],tool=r['tool'],error=r['error']) for r in trace if r.get('error')],
            resumed=dict(reserved=resume['reserved'],distinct=resume['search']['distinct'],
                         best=resume['search']['best'],gap=resume['search']['gap']),
            end=read(part/'checkpoint.json')))
    bound=results.ledger_check(run,all_steps,provider=plan['provider'],model_id=plan['model'])
    ledger=read(run/hb.MODEL_STATE)
    require(ledger['task_id']==state['task_id'] and ledger['policy_bytes_sha256']==sha(run/hb.POLICY) and ledger['policy_hash']==state['policy_hash']
            and ledger['limits']=={k:plan['budget'][k] for k in hb.MODEL_LIMIT_FIELDS}
            and digest({k:v for k,v in ledger.items() if k!='state_hash'})==ledger['state_hash']
            and [r['id'] for r in ledger['records']]==list(range(1,bound+1))
            and all(r['status']=='answered' and r['reasoning_effort']=='low' for r in ledger['records'])
            and bound<=48 and len(all_steps)==bound+len(sessions)<=50
            and len(all_steps)==read(work/'finished.json')['calls'],'Missing model usage or excess credit')
    if state['records'][-1]['purpose']=='final':
        require(any(not any(c.get(k) for k in ('code','code_file','experiment_id')) for c in final_calls),
                'No model submission of recommended source')
    require(all(r['max_output_tokens_reserved']==16000 for r in ledger['records'])
            and len(set(r['request_id'] for r in ledger['records']))==bound,'Duplicate or malformed request')
    return sessions,dict(bound=bound,calls=len(all_steps),**{k:sum(s[k] for s in all_steps) for k in p3_audit.METRICS})


def audit_slot(root,name,plan):
    folder=root/name
    work=folder/'slot'
    run=work/'run'
    setup=read(work/'setup.json')
    pin=read(folder/'pin.json')
    allocations=[p48_audit.allocation(p/'matmul',plan['floor_mib']) for p in
                 sorted((p for p in folder.iterdir() if p.name.isdigit()),key=lambda p:int(p.name))]
    require(allocations[-1]['index']==pin['index'] and setup['gpu']==pin['gpu']
            and all(a['index'] is None for a in allocations[:-1]), 'Wrong device or reassignment')
    state=task_state(run)
    policy=read(run/hb.POLICY)
    contract=load_dict(read(run/'contract.json')['contract'])
    fixture=plan['task']
    require(state['policy_hash']==digest(policy) and policy['limits']==dict(plan['budget'],final_reserve=1)
            and setup['budget']==plan['budget'] and setup['declaration']==plan['declaration']==read(run/'declaration.json')
            and contract.hash==policy['contract_hash']==fixture['contract']==setup['contract']
            and policy['search_policy']['version']==3 and policy['search_policy']['mode']=='coverage'
            and policy['search_policy']['count']==10 and 'candidate_plan' not in policy
            and sha(run/'seed.py')==sha(work/'seed.py')==fixture['seed']
            and sorted(policy['required_case_ids'])==sorted(fixture['cases'])
            and contract.correctness_suite.digest()==fixture['suite'],'P5 task drift')
    band,windows=p1_audit.preflight(work,setup,fixture)
    records=state['records']
    require(records[0]['source_hash']==fixture['seed'] and 1<=len(records)<=12
            and all(r['purpose']=='explore' for r in records[:-1]),'Reservation drift')
    projection=hb._selection(records,band['pct'],band,strict=True)
    rows=[]
    seen=set()
    distinct=set()
    for rec,choice in zip(records,projection['candidates'],strict=True):
        view,identity=p3_audit.inspect(run,rec,fixture,setup,contract,identity_version=3)
        owner=rec['owner_invocation_id']
        view.update(remote_execution=cleanup_state(run/'tool-calls'/owner,owner),
                    promoted=choice['promoted'],reason=choice['reason'],reserved_at=rec['reserved_epoch'])
        view.pop('reference',None)
        view.pop('decision',None)
        if rec['role']=='candidate' and rec['purpose']=='explore' and identity:
            entry=p3_audit.registration(run,view,rows)
            require(entry and entry['id']==rec['search']['experiment_id']
                    and entry['parent_verification_round']==rec['search']['parent_round']
                    and identity['adapter']=='matmul_grid'
                    and identity['structure']==policy['search_policy']['seed_identity']['structure']
                    and identity['key'] not in seen,'Repeated configuration, structure or experiment drift')
            view.update(parent=rec['search']['parent_round'],direction=rec['search']['direction'])
            if choice['eligible'] and p3_score.qualify(view,rec,records[0],band) and choice['reason']!='compiled_duplicate':
                distinct.add(identity['key'])
        if identity:
            seen.add(identity['key'])
        view.pop('reserved_at')
        rows.append(view)
    device=p48_audit.device_audit(work,records,rows,plan['floor_mib'])
    verdict=p3_score.endpoints(records,rows,band,contract.min_speedup,strict=True)
    if verdict['D']:
        pick=state['final_selection']
        require(state['phase']=='final_complete' and not pick['override'] and pick['submitted_source'] is None
                and pick['actual_source']==pick['recommended_source']==rows[-1]['source']
                and pick['recommended_round']==verdict['best_round'],'Unsealed final')
    parts,costs=sessions(name,work,plan,state)
    restart=len(parts)==2 and verify_restart(run,work/'part1',work/'part2')
    require(parts[-1]['end']['distinct']==len(distinct),'Coverage count drift')
    return dict(gpu=pin['index'],selection=allocations,device=device,band_pct=band['pct'],preflight=windows,
                reservations=len(records),distinct=len(distinct),sessions=parts,costs=costs,phase=state['phase'],
                restart_verified=restart,rounds=rows,**verdict)


def audit(root):
    plan=read(p5.PLAN)
    require(read(root/'plan.json')==plan==p5.plan(),'P5 plan drift')
    amendment=read(p5_continue.TARGET)
    require(amendment==read(root/'interrupt/continuation.json') and amendment['parent']==digest(plan)
            and amendment['launcher']==sha(Path(p5_continue.__file__)),'Continuation drift')
    refusal,=[p for p in (root/'interrupt/slot/run/tool-calls').glob('*/result.json')
              if sha(p)==amendment['first_refusal']]
    event=json.loads(read(refusal)['content'][0]['text'])
    require(event['error']=='gpu_probe_timeout' and not event['verification_reserved']
            and event['device_event']['stage']=='admission','Invalid refusal')
    slots={name:audit_slot(root,name,plan) for name in plan['tasks']}
    require(slots['continuous']['gpu']!=slots['interrupt']['gpu']==amendment['index'],'Unexpected pin')
    data=dict(schema='operator-search-p5-results-v1',plan=digest(plan),continuation=digest(amendment),
              passed=all(evaluate(name,s) for name,s in slots.items()),tasks=slots)
    require(not re.search(r'GPU-[a-f0-9]{8}|/(?:Users|home|data3|private|var|tmp)/|Bearer |api_key|kb-[\da-f]{32}|sk-[a-z0-9]{20}',
                          json.dumps(data),re.I),'Private metadata')
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    data=audit(args.root.resolve())
    if args.write:
        p3.save(TARGET,data)
    require(read(TARGET)==data,'Results drift')
    print('P5 pass:',data['passed'])
    for task,s in data['tasks'].items():
        print(task,s['distinct'],s['costs'],s['V'],s['delta_pct'])
