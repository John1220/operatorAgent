"""Offline P4.9. Replay P4.8 journal prefixes. Never import or execute candidate code."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median

from benchmarks.experiments.v018.p1 import read, require, sha
from operator_agent.core.run_contract import code_hash, digest
from operator_agent.execute import host_task_budget as hb, search_identity, search_policy
from . import p3, p3_audit, p4, p41, p48, p48_audit, p48_queue

TARGET = p4.DOCS/'p49.json'
NCU_FIELDS = ('registers_per_thread', 'shared_memory_bytes_per_block', 'registers_limit_blocks_per_sm',
              'shared_memory_limit_blocks_per_sm', 'occupancy_limit_blocks_per_sm', 'warps_pct',
              'sm_throughput_pct', 'tensor_active_pct', 'dram_throughput_pct', 'l2_hit_pct',
              'long_scoreboard_pct', 'local_load_sectors', 'local_store_sectors', 'duration_ms')


def classify(view, device, band):
    """No launch or unusable timing can establish a bad search direction."""
    if not device['reserved']:
        return 'admission_refused' if device['stage']=='admission' else 'tool_refused'
    if device['execution']=='not_started':
        return 'no_launch' if not device['started'] and device['stage']=='launch' else 'unknown'
    if not device['started'] or view['status']!='completed':
        return 'unknown'
    if not view.get('passed'):
        return view.get('evidence') if view.get('evidence') in ('numeric','compile','resource') else 'unknown'
    if view.get('contaminated'):
        return 'contaminated'
    if view.get('cache') or not view.get('usable') or view.get('validity')!='valid':
        return 'unknown'
    if view['purpose']=='final':
        return 'confirmation'
    if view['n']==1:
        return 'seed'
    if view.get('vs_seed_pct') is None or view.get('vs_best_pct') is None:
        return 'unknown'
    if view['promoted']:
        return 'promoted'
    return 'slower' if view['vs_best_pct'] < -band else 'inside_band'


def first_gain(rows):
    return next((x for x in rows if x['kind']=='promoted' and x['after']['gain']),None)


def checkpoint(selection):
    formal=selection['formal']
    best=selection['best']
    return dict(best=formal['best_round'], gain=bool(formal['gain'] and not formal['pending']),
                met=bool(best and best['performance']['l3_passed']))


def prefix_states(run, strict):
    states=[st for e in p3_audit.lines(run/'journal.jsonl')
            if (st:=e.get('budget',{}).get('host_task')) is not None
            and not any(r['status']=='reserved' for r in st['records'])]
    band=hb._noise_band(run)
    require([len(st['records']) for st in states]==list(range(len(states))), 'Missing settled prefix')
    decisions=[]
    for idx,state in enumerate(states):
        records=state['records']
        if idx:
            require(states[idx-1]['records']==records[:-1], 'Prior outcome changed')
        decisions.append(checkpoint(hb._selection(records,band['pct'],band,strict=strict)))
    return states,decisions


def gate(run, policy, ledger, state, step, args):
    # P4.8 has one unbound opening request. p41.snapshot truncates model usage
    # at the request issuing this tool and sets the historical clock.
    budget, now=p41.snapshot(run,policy,state,ledger,step,len(state['records']),None)
    best=budget['best_candidate']
    require(best and not state.get('final_selection'), 'No valid prefix for this decision')
    result=dict(best=best['round'],can_finalize=budget['can_reserve_final'],
                exploration_left=budget['remaining_exploration'])
    if 'search_policy' not in policy:
        return result
    search=budget['search']
    result.update(action=search['action'],reason=search['reason'],feedback=search['result'],
                  early=search['early_final_allowed'],calls_left=search['calls_left'])
    if args is None:
        return result
    exp=args.get('experiment_id')
    plans={}
    if exp:
        require(re.fullmatch('[0-9a-f]{32}',exp), 'Unexpected experiment id')
        entry=read(run/'contexts'/(exp+'.json'))['optimization']['experiment']
        require(entry['created_at']<=now, 'Future registration')
        plans[exp]=entry
    code=args.get('code') or (run/f"verify-{best['round']}"/'candidate.py').read_text()
    try:
        auth=search_policy.authorize(budget,policy['search_policy'],code_hash(code),code,
                                     args['verification_purpose'],exp,plans.get)
    except search_policy.SearchError as error:
        result['gate']=error.code
    else:
        result.update(gate='admit',authorized=auth['reason'],direction=auth['direction'])
    return result


def profile(run, receipt, rows):
    path=run/f"profile-{receipt['id']}"/'receipt.json'
    info=read(path)
    n=receipt['verification_round']
    kernel,=info['launches']
    require(sha(path)==receipt['receipt'] and info['source_hash']==rows[n-1]['source']
            and info['verification_round']==n and not kernel['invalid_metrics']
            and kernel['kernel']=='_attn_fwd', 'Unbound NCU profile')
    return dict(n=n,receipt=receipt['receipt'],**{k:kernel[k] for k in NCU_FIELDS})


def slot(work, row):
    run=work/'run'
    strict=row['arm']=='B'
    policy=read(run/hb.POLICY)
    ledger=read(run/hb.MODEL_STATE)
    states,choices=prefix_states(run,strict)
    require(len(states)==len(row['rounds'])+1 and row['costs']['unbound']==1
            and choices[-1]['best']==row['best_round'], 'Receipt count or selected source changed')
    attempts=row['resource']['attempts']
    devices={a['id']:a for a in attempts if a['reserved']}
    rejected=[a for a in attempts if not a['reserved']]
    events=p3_audit.model.harness.session_events(work/'events')
    tools=[e['input'] for e in events if e.get('type')=='tool_call']
    steps=row['costs']['steps']
    trail=[]
    count=1
    step_for={1:0}
    for args,trace in zip(tools,row['costs']['trace'],strict=True):
        if trace['tool']!='verify':
            continue
        step=trace['step']
        error=trace.get('error')
        before=gate(run,policy,ledger,states[count],step,args)
        require(before['best']==choices[count]['best'], 'Prefix best mismatch')
        pending=devices.get(count+1)
        entry=dict(step=step,before=count,purpose=args['verification_purpose'],error=error,**before)
        if error=='directory_guard':
            entry['outcome']='host_refused'
        elif rejected and error==rejected[0]['error']:
            entry['outcome']=classify(None,rejected.pop(0),None)
            if strict and entry['outcome']=='admission_refused':
                require(before['gate']=='admit','Device refusal masked a policy denial')
            if strict and error.startswith('search_'):
                require(before['gate']==error,'Incorrect gate replay')
        else:
            require(pending and pending['purpose']==entry['purpose'] and pending['error']==error,
                    'Unmatched verification request')
            count+=1
            rec=states[count]['records'][-1]
            code=args.get('code') or (run/f"verify-{before['best']}"/'candidate.py').read_text()
            require(code_hash(code)==rec['source_hash'], 'Tool source drift')
            if strict:
                meta=rec['search']
                require(before['gate']=='admit' and before['authorized']==meta['reason']
                        and before['direction']==meta['direction'] and before['calls_left']==meta['calls_left']
                        and before['feedback']==meta['previous_result'] and before['best']==meta['parent_round']
                        and before['exploration_left']==meta['slots_left'], 'V3 replay drift')
            entry['reservation']=count
            step_for[count]=step
        trail.append(entry)
    require(not rejected and count==len(row['rounds']), 'Omitted tool result')
    require(all(step_for[i]<step_for[i+1] for i in range(1,count)), 'Overlapping validation requests')
    rows=[]
    for view in row['rounds']:
        i=view['n']
        record=states[i]['records'][-1]
        kind=classify(view,devices[i],row['band_pct'])
        require(kind!='unknown', 'Unclassified evidence')
        out=dict(n=i,step=step_for[i],source=view['source'],kind=kind,
                 before=choices[i-1],after=choices[i],device_event=devices[i]['event'])
        if i>1 and kind!='confirmation' and step_for[i]<len(steps):
            # The first request after settling this result. No subsequent tool or final is needed.
            out['next']=gate(run,policy,ledger,states[i],step_for[i]+1,None)
        if view.get('ms') is not None:
            out.update(ms=view['ms'],reference_ms=view['reference_ms'],vs_best_pct=view.get('vs_best_pct'),
                       vs_seed_pct=view.get('vs_seed_pct'),speedup=view['speedup'])
        if record['status']=='completed':
            source=(run/f"verify-{view['verification_round']}"/'candidate.py').read_text()
        else:
            source=read(run/'tool-calls'/record['owner_invocation_id']/'request.json')['arguments']['code']
        require(code_hash(source)==view['source']==record['source_hash'],'Source drift')
        identity=search_identity.identity(source,version=3)
        out.update(key=identity['key'],structure=identity.get('structure'),config=identity.get('config'))
        if strict:
            require(record['search']['identity']==identity,'Candidate identity drift')
        if row['task']=='attention' and 'ms' in out:
            out['warp_specialize']='warp_specialize=True' in source
        rows.append(out)
    for attempt in trail:
        if 'reservation' in attempt:
            attempt['outcome']=rows[attempt['reservation']-1]['kind']
    gain=first_gain(rows)
    require((gain or {}).get('n')==(row['first_gain'] or {}).get('n'),'Gain trigger mismatch')
    finish=next((x['step'] for x in rows if x['kind']=='confirmation'),None)
    require((finish is not None)==row['V'],'Unconfirmed independent timing')
    profiles=[profile(run,r,rows) for r in row['profiles']] if row['task']=='attention' else []
    return dict(arm=row['arm'],gpu=row['gpu_index'],band_pct=row['band_pct'],
                rows=rows,verify_tools=trail,profiles=profiles,first_gain=gain and gain['n'],
                final_step=finish,cut=row['recovery']['cut_requests'],resumed=row['recovery']['resumed'],
                explore_after=row['recovery']['explore_after'],
                context_errors=sum(t.get('error')=='context_too_large' for t in row['costs']['trace']),
                tokens=row['costs']['totalTokens'],calls=len(steps),failure=row['failure'],
                between_tokens=sum(s['totalTokens'] for s in steps[gain['step']:finish-1 if finish else None])
                    if gain else 0,**{k:row[k] for k in 'DVEG'})


def arm_summary(group):
    cuts=[s for s in group if s['cut']]
    gains=[s for s in group if s['first_gain']]
    return dict(sessions=len(group),calls=sum(s['calls'] for s in group),tokens=sum(s['tokens'] for s in group),
                context_errors=sum(s['context_errors'] for s in group),cut_sessions=len(cuts),
                resumed=sum(s['resumed'] for s in cuts),explored_after_cut=sum(s['explore_after']>0 for s in cuts),
                cut_V=sum(s['V'] for s in cuts),uncut_V=sum(s['V'] for s in group if not s['cut']),
                gains=len(gains),gain_V=sum(s['V'] for s in gains),
                **{k:sum(s[k] for s in group) for k in 'DVEG'})


def follow_up(group):
    # Trigger on the first settled gain only. Use the suffix to score it, never to select it.
    eligible=[s for s in group if s['first_gain']]
    first=[s['rows'][s['first_gain']-1] for s in eligible]
    later=[r for s in eligible for r in s['rows'][s['first_gain']:] if r['kind']!='confirmation']
    return dict(gains=len(first),can_finalize_next=sum(r['next']['can_finalize'] for r in first),
                first_exploration=sum(r['n']==2 for r in first),
                reached_target=sum(r['after']['met'] for r in first),
                later=dict(Counter(r['kind'] for r in later)),
                between_tokens=sum(s['between_tokens'] for s in eligible),
                missed=sum(not s['V'] for s in eligible))


def spread(values):
    return [round(f(values),6) for f in (min,median,max)]


def attention_summary(group):
    candidates=[r for s in group for r in s['rows'] if r['kind'] in ('promoted','slower','inside_band')]
    winners=[s['rows'][s['first_gain']-1] for s in group if s['first_gain']]
    finals=[s['rows'][-1] for s in group if s['V']]
    require(all(r['kind']=='confirmation' for r in finals),'Missing independent final')
    profiles=[(s['rows'][p['n']-1],p) for s in group for p in s['profiles']]
    on_gain=[p for r,p in profiles if r in winners]
    configs={}
    for r in candidates:
        key=json.dumps(r['config'],sort_keys=True)
        bucket=configs.setdefault(key,dict(config=r['config'],outcomes=Counter(),warp_specialize=0))
        bucket['outcomes'][r['kind']]+=1
        bucket['warp_specialize']+=r['warp_specialize']
    return dict(measured=len(candidates),configs=list(configs.values()),
                first_gain_configs=len({json.dumps(r['config'],sort_keys=True) for r in winners}),
                first_gain_sources=len({r['source'] for r in winners}),
                identities=dict(Counter(r['key'] for r in winners)),
                first_ms=spread([r['ms'] for r in winners]),
                reference_ms=spread([r['reference_ms'] for r in winners]),
                remaining_pct=spread([100*(1-r['reference_ms']/r['ms']) for r in winners]),
                final_speedups=spread([r['speedup'] for r in finals]),
                profiles=len(profiles),gain_profiles=len(on_gain),
                gain_profile_ranges={k:spread([p[k] for p in on_gain]) for k in NCU_FIELDS})


def comparisons(tasks, pairs):
    output=[]
    for pair in pairs:
        task,n=pair['task'],pair['repeat']
        rows={s['arm']:s for name,s in tasks[task].items() if name.startswith(f'{n}-')}
        a,b=rows['A'],rows['B']
        require(a['gpu']==b['gpu'],'Unpaired devices')
        entry=dict(task=task,repeat=n,order=pair['order'],V=[k for k in 'AB' if rows[k]['V']],
                   comparable=pair['comparable'],B_vs_A_ms_pct=None)
        if pair['comparable']:
            require(a['V'] and b['V'],'Missing matched final')
            entry['B_vs_A_ms_pct']=round(100*(b['rows'][-1]['ms']/a['rows'][-1]['ms']-1),6)
        output.append(entry)
    return output


def summarize(tasks):
    slots=[s for group in tasks.values() for s in group.values()]
    reservations=[r for s in slots for r in s['rows']]
    explore=[r for r in reservations if r['kind'] not in ('seed','confirmation')]
    tools=[a for s in slots for a in s['verify_tools']]
    require(len(reservations)==len(slots)+sum('reservation' in a for a in tools),'Budget mismatch')
    repeats=sum(r['kind']=='no_launch' and prev['kind']=='no_launch' and r['source']==prev['source']
                for s in slots for prev,r in zip(s['rows'],s['rows'][1:]))
    return dict(arms={k:arm_summary([s for s in slots if s['arm']==k]) for k in 'AB'},
                verify_requests=len(tools),reservations=len(reservations),
                refused=dict(Counter(a['outcome'] for a in tools if 'reservation' not in a)),
                exploration=dict(Counter(r['kind'] for r in explore)),
                slower_over_2_5=sum(r['kind']=='slower' and r['vs_best_pct'] < -2.5 for r in explore),
                repeat_no_launch=repeats,
                after_gain={t:follow_up(list(g.values())) for t,g in tasks.items()},
                attention=attention_summary(list(tasks['attention'].values())))


def replay(root):
    from .p410 import frozen_runtime
    with frozen_runtime(root):
        archive=p48_audit.audit(root)
    plan=read(p48.TARGET)
    require(archive==read(p48_audit.TARGET) and archive['complete'] and archive['plan']==digest(plan)
            and plan['policy_version']==3 and plan['floors']==dict(rmsnorm=12288,attention=8192),
            'Frozen P4.8 evidence changed')
    reroute=read(p48_queue.TARGET)
    tasks={}
    for task,group in archive['tasks'].items():
        tasks[task]={}
        for name,row in group['slots'].items():
            n=int(name.split('-')[0])
            moved=task==reroute['task'] and n==reroute['pair']
            work=(root/'supplement' if moved else root)/f'{task}-{n}'/task/name
            tasks[task][name]=slot(work,row)
    data=dict(schema='operator-search-p49-replay-v1',archive=digest(archive),plan=digest(plan),
              policy_version=plan['policy_version'],floors_mib=plan['floors'],
              pre_model_reservations=sum(s['reserved'] for s in archive['startup_losses']),
              summary=summarize(tasks),pairs=comparisons(tasks,archive['pairs']),tasks=tasks)
    require(not re.search(r'GPU-[a-f0-9]{8}|/(?:Users|home|data3|private|var|tmp)/|Bearer |api_key|kb-[\da-f]{32}|sk-[a-z0-9]{20}',
                          json.dumps(data),re.I),'Private metadata')
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    data=replay(args.root.resolve())
    if args.write:
        p3.save(TARGET,data)
    require(read(TARGET)==data,'Replay mismatch')
    print(json.dumps(data['summary'],indent=2))
