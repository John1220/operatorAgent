"""Offline P4.6 evidence audit. Never call SSH from the report path."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

from benchmarks.experiments.v018.p1 import read, require, sha
from operator_agent.core.contract import load_dict
from operator_agent.core.run_contract import digest
from operator_agent.execute import host_task_budget as hb, shared_gpu as gpu
from operator_agent.execute.backend_ownership import cleanup_state
from . import p1_audit, p3, p3_audit, p4, p46

TARGET = p4.DOCS/'p46.json'


def distribution(values):
    return dict(n=len(values), minimum=min(values), median=round(median(values),10),
                maximum=max(values)) if values else None


def rate(n, d):
    return dict(n=n, total=d, pct=round(100*n/d,4) if d else None)


def assess(rows, gates):
    calls = [c for r in rows for c in r['calls']]
    reserved = [c for c in calls if c['reserved']]
    timed = [c for c in reserved if 'ms' in c]
    clean = [c for c in timed if c['usable']]
    pairs = [r for r in rows if r.get('comparable')]
    delta = [abs(r['delta_pct']) for r in pairs]
    waits = [c['wait_s'] for c in calls if c.get('wait_s') is not None]
    selected = [r for r in rows if r['index'] is not None]
    starts = sum(c['started'] for c in reserved)
    dirty = sum(c['contaminated'] for c in timed)
    gains = sum(r.get('formal_gain', False) for r in rows)
    checks = dict(selection=bool(rows) and len(selected)*100 >= gates['selection_min_pct']*len(rows),
                  admission=bool(waits) and len(waits)==len(calls)
                  and median(waits)<=gates['admission_max_median_s'],
                  startup=bool(reserved) and starts*100 >= gates['start_min_pct']*len(reserved),
                  contamination=bool(timed) and dirty*100 <= gates['max_contamination_pct']*len(timed),
                  stability=len(pairs)>=gates['min_comparable_per_task']
                  and all(r['within_cutoff'] for r in pairs),
                  no_false_gain=gains<=gates['max_false_gains'])
    return dict(selection=rate(len(selected),len(rows)),
                selection_s=distribution([r['seconds'] for r in rows]),
                successful_selection_s=distribution([r['seconds'] for r in selected]),
                selection_failures=dict(Counter(r['error'] for r in rows if r.get('error'))),
                preflight=rate(sum(r.get('preflight')=='start' for r in rows),len(selected)),
                admission_s=distribution(waits), attempts=len(calls), reserved=len(reserved),
                started=rate(starts,len(reserved)), end_to_end_start=rate(starts,len(calls)),
                contaminated=rate(dirty,len(timed)), usable=rate(len(clean),len(reserved)),
                shared=sum(c['shared'] for c in timed), median_ms=distribution([c['ms'] for c in clean]),
                comparable=rate(len(pairs),len(rows)), abs_delta_pct=distribution(delta),
                within_band=sum(r['within_band'] for r in pairs), false_gains=gains,
                events=dict(Counter(c['event'] for c in calls if c.get('event'))),
                checks=checks,passed=all(checks.values()))


def comparison(records, calls, band, cutoff):
    if len(records)!=2 or not all(c.get('usable') for c in calls):
        return dict(comparable=False)
    pair = hb._pair_evidence(*records, band)
    if not pair['comparable'] or not pair['formal_clean']:
        return dict(comparable=False, pair=pair)
    a,b = [Decimal(str(c['ms'])) for c in calls]
    delta = 100*(b-a)/a
    return dict(comparable=True, pair=pair, delta_pct=round(float(delta),8),
                within_band=abs(delta)<=Decimal(str(band['pct'])),
                within_cutoff=abs(delta)<=Decimal(str(cutoff)))


def audit_call(work, purpose, setup, fixture, contract, record, pin):
    run = work/'run'
    attempt = read(work/(purpose+'.json'))
    owner = attempt['invocation']
    path = run/'tool-calls'/owner
    req = read(path/'request.json')
    opts = req['arguments']
    body = json.loads(read(path/'result.json')['content'][0]['text'])
    require(req['name']=='operator_verify' and opts['verification_purpose']==purpose
            and opts['backend']=='ssh' and opts['host']=='h20' and opts['stop_after']=='L3'
            and opts['persistent'] and opts['timeout']==480
            and body['invocation_id']==owner and body.get('error')==attempt['error']
            and ('code_file' not in opts) and (opts.get('code')==(work/'seed.py').read_text()
                     if purpose=='explore' else 'code' not in opts), 'Dispatch mismatch')
    state = cleanup_state(path,owner)
    cleanup = read(path/'owned-cleanup.json')
    ready = list(path.glob('owned-session-ready-*'))
    require(state!='not_started' or not ready, 'Contradictory cleanup')
    event = body.get('device_event') or {}
    admission = body.get('gpu_admission') or event
    row = dict(purpose=purpose, seconds=attempt['seconds'], reserved=bool(record),
               execution=state, started=bool(state=='quiescent' and len(ready)==1
                            and cleanup['sessions_started']==cleanup['sessions_ready']==1),
               event=event.get('reason') or body.get('error'), wait_s=admission.get('elapsed_s'),
               samples=admission.get('samples'), util_pct=admission.get('util_pct'),
               free_mib=admission.get('free_mib'), usable=False)
    if not record:
        require(state=='not_started' and body.get('verification_reserved') is False
                and body.get('error'), 'Unaccounted dispatch')
        return row
    require(record['owner_invocation_id']==owner and body['verification_reserved']
            and record['source_hash']==fixture['seed'] and record['purpose']==purpose,
            'Wrong reservation')
    result,_ = p3_audit.inspect(run,record,fixture,setup,contract,identity_version=3)
    if result['status']!='completed':
        return row
    raw = read(run/f"verify-{result['verification_round']}"/'result.json')
    require(raw.get('gpu_admission')==admission and admission['samples']>=gpu.VERIFY_SAMPLES
            and admission['minimum_mib']==gpu.minimum_mib(work.parent.name)
            and not gpu.pressure(row['free_mib'],row['util_pct'],admission['minimum_mib'])
            and row['wait_s'] <= gpu.WAIT_SECONDS and not result['cache'], 'Bad admission')
    row.update(l2=result['passed'], cases=result['cases'], evidence=digest(raw))
    if 'ms' in result:
        perf = record['performance']
        require(perf['selected_gpu']==pin['index'] and type(result['contaminated']) is bool,
                'Unknown device or contamination flag')
        timing = next(v['metrics'] for v in raw['verdicts'] if v['level']=='L3')
        require(timing['gpu_util_samples'] and min(timing['gpu_util_samples'])==timing['gpu_util_pct']
                and timing['gpu_shared_with_others']==perf['gpu_shared_with_others'],
                'Missing pre-timing utilization samples')
        row.update(ms=result['ms'], reference_ms=result['reference_ms'],
                   timing_util_pct=timing['gpu_util_samples'],
                   intruder_suspected=timing.get('measurement_intruder_suspected'),
                   contaminated=result['contaminated'], shared=perf['gpu_shared_with_others'],
                   clocks_mhz=result['clocks_mhz'], target_met=result['target_met'],
                   validity=result['validity'], usable=bool(row['started'] and result['usable']
                       and result['validity']=='valid' and not result['contaminated']))
    return row


def slot(folder, cfg, gates, *, p46_supplement=True):
    selection = read(folder/'selection.json')
    row = dict(selection, wave=int(folder.parent.name), calls=[])
    if selection['index'] is None:
        require(selection['error'] and not (folder/'trial').exists(), 'Unexpected unassigned run')
        return row
    device = read(folder/'device.json')
    pin = read(folder/'pin.json')
    floor = gpu.minimum_mib(folder.name)
    samples = device['samples']
    require(device['task']==folder.name and device['minimum_mib']==floor and not selection['error']
            and len(samples)==gpu.PAIR_SAMPLES and all(not gpu.pressure(f,u,floor) for f,u in samples)
            and pin==dict(index=device['index'],gpu=device['gpu']) and pin['index']==selection['index']
            and pin['index'] not in selection['exclude'], 'Selection drift')
    row.update(selection_samples=samples, selection_free_min=min(f for f,_ in samples), selection_util_max=max(u for _,u in samples))
    work = folder/'trial'
    setup = read(work/'setup.json')
    fixture = cfg['fixture']
    run = work/'run'
    if p46_supplement and row['wave']==1 and folder.name=='rmsnorm':
        extra = read(work/'preload.json')
        source = p4.ROOT/p4.CAPTURES/'81920x2048.bf16'
        # The BF16 file stores X followed by the 2048-element scale vector.
        size = 81920*2048*2
        with source.open('rb') as stream:
            require(extra['size']==size and source.stat().st_size==size+4096
                    and extra['sha256']==sha256(stream.read(size)).hexdigest(),
                    'Supplement changed the capture')
        row['supplement_s'] = round(extra['done']-extra['start'],3)
        row['supplement_bytes'] = extra['size']
    require(read(folder/'exit.json')['rc']==0 and setup['gpu']==pin['gpu']
            and setup['budget']==cfg['budget'] and setup['tool_version']==38
            and setup['declaration']==p4.material(folder.name)[0]
            and sha(work/'seed.py')==fixture['seed'] and not any(p.exists() for p in (
                work/'events',work/'requests.jsonl',work/'usage.jsonl',run/hb.MODEL_STATE)),
            'Setup or zero-model scope changed')
    w = read(work/'window-0.json')
    pre, = (run/'owned-worker').iterdir()
    state = cleanup_state(pre,pre.name)
    row.update(preflight=w['action'], preflight_execution=state, preflight_ms=w['costs_ms'],
               preflight_s=read(work/'preflight-cost.json')['seconds'])
    if w['action']!='start' or state!='quiescent':
        require(not (run/hb.POLICY).exists(),'Dispatch after preflight failure')
        return row
    band, _ = p1_audit.preflight(work,setup,fixture)
    contract = load_dict(read(run/'contract.json')['contract'])
    policy = read(run/hb.POLICY)
    state = p3_audit.task_state(run)
    records = state['records']
    require(policy['limits']==dict(cfg['budget'],final_reserve=1) and 'search_policy' not in policy
            and state['policy_hash']==digest(policy) and policy['stop_after']=='L3'
            and band['gpu_index']==pin['index'] and read(run/'declaration.json')==setup['declaration']
            and contract.hash==fixture['contract']==policy['contract_hash']==setup['contract']
            and contract.correctness_suite.digest()==fixture['suite']
            and sha(run/'seed.py')==fixture['seed'] and len(records)<=2,'Task drift')
    row['band_pct'] = band['pct']
    purposes = ['explore']+(['final'] if (work/'final.json').exists() else [])
    require(len(list((run/'tool-calls').iterdir()))==len(purposes)
            and [r['purpose'] for r in records]==purposes[:len(records)],'Extra calls')
    for i, purpose in enumerate(purposes):
        record = records[i] if i<len(records) else None
        row['calls'].append(audit_call(work,purpose,setup,fixture,contract,record,pin))
    if len(records)==2:
        final = state['final_selection']
        require(final['recommended_round']==1 and not final['override'] and final['submitted_source'] is None
                and final['actual_source']==final['recommended_source']==fixture['seed']
                and records[0]['finished_epoch']<=records[1]['reserved_epoch'],'Final selection drift')
        row['formal_gain'] = hb._delivery_formal(records,records[1],band,contract.min_speedup)['gain']
    row.update(comparison(records,row['calls'],band,gates['max_abs_delta_pct']))
    return row


def audit(root, *, partial=False):
    plan = read(p46.PLAN)
    require(plan==read(root/'plan.json') and read(p46.AMENDMENT)==p46.amendment()
            and sha(root/'first-launch.py')==plan['code']['benchmarks/experiments/v019/p46.py'],
            'Registration drift')
    if not partial:
        require(read(root/'complete.json')==dict(plan=digest(p46.plan()))
                and read(root/'preload-plan.json')==read(p46.AMENDMENT),'Incomplete campaign')
    groups = {task:[] for task in p46.TASKS}
    for n, order in enumerate(plan['order'],1):
        occupied = []
        for task in order:
            folder = root/str(n)/task
            if partial and not (folder/'selection.json').is_file():
                continue
            selection = read(folder/'selection.json')
            require(selection['exclude']==occupied,'Pair exclusion drift')
            if selection['index'] is not None:
                occupied.append(selection['index'])
                if partial and not (folder/'exit.json').is_file():
                    continue
            groups[task].append(slot(folder,plan['controls'][task],plan['acceptance']))
    summary = {task:assess(rows,plan['acceptance']) for task,rows in groups.items()}
    result = dict(schema='operator-search-p46-results-v1',plan=digest(plan),model_calls=0,tokens=0,
                  amendment=digest(read(p46.AMENDMENT)), summary=summary, windows=groups, passed=not partial and all(v['passed'] for v in summary.values()))
    require(not re.search(r'GPU-[a-f0-9]{8}|/(?:Users|home|data3|private|var|tmp)/|Bearer |api_key|kb-[\da-f]{32}',
                          json.dumps(result), re.I),'Private metadata')
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--write',action='store_true')
    flags.add_argument('--partial',action='store_true')
    args = parser.parse_args()
    data = audit(args.root.resolve(),partial=args.partial)
    if args.write:
        p3.save(TARGET,data)
    if not args.partial:
        require(data==read(TARGET),'P4.6 replay drift')
    print(json.dumps(data['summary'],indent=2))
