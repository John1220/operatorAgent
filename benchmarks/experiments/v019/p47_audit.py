"""Offline P4.7 audit. Keep waiting failures and separate exact allocator peaks from snapshots."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from benchmarks.experiments.v018.p1 import read, require, sha
from operator_agent.core.run_contract import digest
from operator_agent.execute import shared_gpu as gpu
from . import p3, p3_audit, p4, p46_audit, p47, p47_devices

TARGET = p4.DOCS/'p47.json'
MIB = 1024**2
LARGE = 320*MIB


def check_scans(log, selected, floor):
    require(log and all(b['epoch']>a['epoch'] for a,b in zip(log,log[1:])), 'Missing scan order')
    prior = {}
    for n,event in enumerate(log):
        require(0 <= event['timeout_s'] <= 5 and event['timeout_s']==min(5,event['left_s'])
                and event['elapsed_s']>=0, 'Invalid scan deadline')
        if event.get('error'):
            require(not event['rows'] and n==len(log)-1 and event['error']==selected['error'],
                    'Unbound probe error')
            continue
        rows = event['rows']
        require(rows and len({r['index'] for r in rows})==len(rows),'Duplicate GPU')
        for r in rows:
            i,free,util = r['index'],r['free_mib'],r['util_pct']
            require(type(free) is int and free>=0 and type(util) is int and 0<=util<=100,
                    'Invalid telemetry')
            expected = (['excluded'] if i in selected['exclude'] else [])
            if 'model' in r['reasons']:
                expected.append('model')
            if free<floor:
                expected.append('memory')
            if util>5:
                expected.append('busy')
            streak = 0 if expected else 1+(0 if r['identity_changed'] else prior.get(i,0))
            require(expected==r['reasons'] and streak==r['streak'],'Resource history drift')
        prior = {r['index']:r['streak'] for r in rows}
        candidates = []
        for i,s in prior.items():
            if s<gpu.PAIR_SAMPLES:
                continue
            pool = [next(v for v in e['rows'] if v['index']==i)
                    for e in log[n+1-gpu.PAIR_SAMPLES:n+1]]
            candidates.append((-min(v['free_mib'] for v in pool), max(v['util_pct'] for v in pool),
                               sum(v['util_pct'] for v in pool),i))
        order = [x[-1] for x in sorted(candidates)]
        held = event['held']
        require(order==event['ranked'] and held==order[:len(held)],'Selection order drift')
        if order[len(held):]:
            require(n==len(log)-1 and (selected['index']==order[len(held)] or
                    (selected['error']=='gpu_no_window' and event['elapsed_s']>=event['left_s']-.001)),
                    'Unexpected dispatch')
    index = selected['index']
    if index is not None:
        require(index in log[-1]['ranked'] and index not in log[-1]['held'],'Ineligible window')
        recent = [next(r for r in e['rows'] if r['index']==index) for e in log[-gpu.PAIR_SAMPLES:]]
        require(selected['selection_samples']==[[r['free_mib'],r['util_pct']] for r in recent],
                'Selection sample drift')
    else:
        require(selected['error']==log[-1].get('error','gpu_no_window'),'Incorrect failure attribution')
    return dict(samples=len(log), cards=p47_devices.summarize(log),
                last_probe_s=log[-1]['elapsed_s'],last_timeout_s=log[-1]['timeout_s'],
                scans=log)


def verify_memory(records, verdict, seed):
    main = verdict['input_fidelity_readings'][0]['input_fidelity']
    cases = verdict['correctness']['cases']
    expected = [('primary',False,main)]
    for case in cases:
        require(case['determinism']=='passed','Missing determinism check')
        for field in ('metrics','repeat_metrics'):
            expected.append((case['case_id'],field=='repeat_metrics',case[field]['input_fidelity']))
    require(len(expected)==len(records)==35 and len({k for k,_,_ in expected})==18,
            'Need one primary and all 17 cases including deterministic repeats')
    rows = []
    for rec,(case,repeat,proof) in zip(records,expected):
        inputs = {k:v['value_digest'] for k,v in proof['observed'].items()}
        require(rec['ok'] and rec['source']==seed and rec['inputs']==inputs and set(inputs)=={'X','weight'},
                'Source or input identity changed')
        require(rec['allocator']=='native' and 0<rec['peak_allocated']<=rec['peak_reserved']
                and 0<=rec['before_reserved']<=rec['peak_reserved']
                and 0<=rec['after_reserved']<=rec['peak_reserved']
                and (rec['process_mib'] is None or rec['process_mib']>0)
                and min(rec['free_before'],rec['free_after'])>=0,'Invalid CUDA memory statistics')
        rows.append(dict(case=case,repeat=repeat,**{k:rec[k] for k in ('peak_allocated','peak_reserved',
            'before_reserved','after_reserved','process_mib','free_before','free_after')}))
    return rows


def preload(events, large_sha, index):
    require(events[0]['action']=='preload' and sum(r['action']=='preload' for r in events)==1
            and all(r['index']==index for r in events),
            'Unexpected runner identity')
    manifests = [e for e in events if e['action']=='begin']
    require(all(type(e['missing_bytes']) is int and e['missing_bytes']>=0 for e in manifests),
            'Invalid upload receipt')
    return dict(large_present=events[0]['blobs'].get(large_sha)==LARGE,
                first_manifest=manifests[0]['manifest'] if manifests else None,
                requests=len(manifests),missing_bytes=sum(m['missing_bytes'] for m in manifests),
                misses=sum(m['missing_bytes']>0 for m in manifests))


def inspect_work(work, row, cfg, large_sha):
    server=(p4.ROOT/'remote_scripts/runner_server.py').read_text()
    marker='_INPUTS = SessionInputs()'
    expected=sha256(server.replace(marker,marker+p47.capture()).encode()).hexdigest()
    require((work/'runner.sha256').read_text()==expected==sha(
        work.parent/'.runtime-trial/remote_scripts/runner_server.py'),'Unexpected deployed observer')
    row['runner_sha256']=expected
    events=p3_audit.lines(work/'measurements.jsonl')
    sessions={}
    for e in events:
        sessions.setdefault(e['session'],[]).append(e)
    require(len(sessions)==1+sum(c['started'] for c in row['calls']),'Unexpected session count')
    first,*others=list(sessions)
    pre=sessions[first]
    row['preload']=preload(pre,large_sha,row['index'])
    if row['preflight']=='start':
        require([e['action'] for e in pre]==['preload']+['begin','benchmark_with_baselines']*5
                and row['preload']['requests']==5 and all(e['ok'] and e['source']==cfg['fixture']['seed']
                for e in pre if e['action']=='benchmark_with_baselines'),'Preflight RPC drift')
    row['measurement_digest']=sha(work/'measurements.jsonl')
    for n,call in enumerate(row['calls'],1):
        if not call['started']:
            continue
        session=others.pop(0)
        trace=sessions[session]
        call['preload']=preload(trace,large_sha,row['index'])
        if not call.get('l2'):
            continue
        raw=read(work/'run'/f'verify-{n}'/'result.json')
        m={v['level']:v['metrics'] for v in raw['verdicts']}
        transfers=[c[k]['input_transfer'] for c in m['L2']['correctness']['cases']
                   for k in ('metrics','repeat_metrics') if c[k].get('input_transfer')]+[m['L3']['input_transfer']]
        require(all(t['session_id']==session and t['content_verified'] for t in transfers),
                'Session not bound to sealed inputs')
        begins=[e for e in trace if e['action']=='begin']
        primary=transfers[-1]['manifest_hash']
        require([e['action'] for e in trace if e['action']!='begin']==
                ['preload']+['verify']*35+['benchmark_with_baselines']
                and [e['manifest'] for e in begins]==[primary]+[t['manifest_hash'] for t in transfers]
                and all(e['manifest']==primary for e in pre if e['action']=='begin')
                and trace[1]['action']=='begin' and trace[-2]['action']=='begin'
                and trace[-1]['action']=='benchmark_with_baselines' and trace[-1]['ok']
                and trace[-1]['source']==cfg['fixture']['seed']
                and transfers[-1]['storage_bytes']==LARGE+4096
                and all(e['missing_bytes']==t['uploaded_bytes'] for e,t in zip(begins[1:],transfers)),
                'Unexpected input transfers')
        measurements=[e for e in trace if e['action']=='verify']
        call['memory']=verify_memory(measurements,m['L2'],cfg['fixture']['seed'])
        call['l3_extra_bytes']={k:m['L3'].get(k+'_peak_memory_bytes') for k in ('candidate','baseline')}
        call['peak_reserved']=max(v['peak_reserved'] for v in call['memory'])
        call['peak_allocated']=max(v['peak_allocated'] for v in call['memory'])


def memory_summary(rows):
    calls=[c for w in rows for c in w['calls'] if c.get('memory')]
    sessions=[w['preload'] for w in rows if w.get('preload')]+[
        c['preload'] for w in rows for c in w['calls'] if c.get('preload')]
    cases = {}
    for c in calls:
        for r in c['memory']:
            cases.setdefault(r['case'],[]).append(r)
    by_case = {}
    for name, entries in cases.items():
        by_case[name] = dict(n=len(entries),
            **{k:max(r[k] for r in entries) for k in ('peak_allocated','peak_reserved')},
            sampled_process_mib=max((r['process_mib'] for r in entries if r['process_mib'] is not None),default=None),
            min_free_after=min(r['free_after'] for r in entries))
    primary={c['preload']['first_manifest'] for c in calls}
    require(len(primary)<=1,'Primary input manifest changed')
    return dict(complete_checks=len(calls), measurements=sum(len(c['memory']) for c in calls),
                process_snapshots=sum(r['process_mib'] is not None for c in calls for r in c['memory']),
                sessions=len(sessions),
                requests=sum(e['requests'] for e in sessions),
                preload_hits=sum(e['large_present'] and e['requests']>0 and e['first_manifest'] in primary and e['misses']==0
                                 for e in sessions),
                missing_bytes=sum(e['missing_bytes'] for e in sessions),
                peak_allocated=max((c['peak_allocated'] for c in calls),default=None),
                peak_reserved=max((c['peak_reserved'] for c in calls),default=None),
                sampled_process_mib=max((r['process_mib'] for c in calls for r in c['memory']
                                         if r['process_mib'] is not None),default=None),
                by_case=by_case)


def capacity(rows, memory, floor):
    admitted=[c['free_mib'] for w in rows for c in w['calls'] if c.get('memory')]
    observed=memory['sampled_process_mib']
    scans=[s for w in rows for s in w['availability']['scans']]
    samples=[r for s in scans for r in s['rows']]
    quiet_low=[r['free_mib'] for r in samples if r['reasons']==['memory']]
    best=max(quiet_low,default=None)
    # Admission is invariant in this campaign. A snapshot margin cannot certify a lower floor.
    require(all(v>=floor for v in admitted),'Unexpected sub-threshold dispatch')
    return dict(floor_mib=floor, scans=len(scans), card_samples=len(samples),
                quiet_low_samples=len(quiet_low), highest_quiet_low_mib=best,
                min_admission_mib=min(admitted,default=None),
                below_floor_checks=sum(v<floor for v in admitted),
                nominal_floor_margin_mib=None if observed is None else floor-observed,
                nominal_quiet_margin_mib=None if best is None or observed is None else best-observed,
                process_peak_bounded=False)


def window(folder, plan, large_sha):
    cfg=plan['controls'][p47.TASK]
    row=p46_audit.slot(folder,cfg,plan['acceptance'],p46_supplement=False)
    log=p3_audit.lines(folder/'scans.jsonl')
    row['availability']=check_scans(log,row,plan['minimum_free_mib'])
    if row['index'] is not None:
        inspect_work(folder/'trial',row,cfg,large_sha)
    return row


def input_hash():
    with (p4.ROOT/p4.CAPTURES/'81920x2048.bf16').open('rb') as f:
        hasher=sha256()
        for _ in range(LARGE//MIB):
            block=f.read(MIB)
            require(len(block)==MIB,'Incomplete BF16 input')
            hasher.update(block)
        require(len(f.read(4097))==4096,'Unexpected scale vector')
        return hasher.hexdigest()


def audit(root, *, partial=False):
    plan=read(p47.PLAN)
    require(plan==read(root/'plan.json')==p47.plan(),'Frozen registration drift')
    if not partial:
        require(read(root/'complete.json')==dict(plan=digest(plan)),'Incomplete run')
    rows=[]
    large_sha=input_hash()
    for n in range(1,plan['windows']+1):
        folder=root/str(n)/p47.TASK
        if partial and (not (folder/'selection.json').exists() or
                        (read(folder/'selection.json')['index'] is not None and not (folder/'trial/measurements.jsonl').exists())):
            break
        rows.append(window(folder,plan,large_sha))
    times=[w['availability']['scans'][0]['epoch'] for w in rows]
    require(all(b-a>=plan['min_start_spacing_s']-.1 for a,b in zip(times,times[1:])),'Window spacing drift')
    summary=p46_audit.assess(rows,plan['acceptance'])
    memory=memory_summary(rows)
    bounds=capacity(rows,memory,plan['minimum_free_mib'])
    result=dict(schema='operator-search-p47-results-v1', plan=digest(plan), model_calls=0, tokens=0,
        stability=summary, memory=memory, capacity=bounds, windows=rows,
        complete=not partial, lower_threshold_supported=bool(summary['passed'] and
            bounds['below_floor_checks'] and bounds['process_peak_bounded']))
    require(not re.search(r'GPU-[a-f0-9]{8}|/(?:Users|home|data3|private|var|tmp)/|Bearer |api_key|kb-[\da-f]{32}',
                          json.dumps(result),re.I),'Private metadata')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    opts=parser.add_mutually_exclusive_group()
    opts.add_argument('--partial',action='store_true')
    opts.add_argument('--write',action='store_true')
    args=parser.parse_args()
    data=audit(args.root.resolve(),partial=args.partial)
    if args.write:
        p3.save(TARGET,data)
    if not args.partial:
        require(read(TARGET)==data,'Replay mismatch')
    print(json.dumps({k:v for k,v in data.items() if k!='windows'},indent=2))
