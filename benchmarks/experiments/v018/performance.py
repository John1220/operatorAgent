"""Offline performance and restart audit for P4 and P5."""
import os
from collections import Counter

from benchmarks.experiments.v014.audit import task_state
from operator_agent.app.host_workflow import (
    _profile_evidence, _verification_materials, comparison_review, prepared_task,
)
from operator_agent.decide.profile_comparison import compare_profiles
from operator_agent.execute.host_task_budget import HostTaskBudget, _selection
from . import p4, study, sweep
from .p1 import ROOT, read, require, sha
from .results import PARTS, evidence, ledger_check, measure


def profiles(history, row):
    data = []
    if not (history/'profiles.json').exists():
        return data
    sources = {r.get('verification_round'):r['source'] for r in row['rounds']}
    for entry in read(history/'profiles.json')['entries']:
        info = dict(id=entry['id'], kind=entry['kind'], status=entry['status'], wall_s=round(entry.get('wall_s') or 0, 2))
        if entry['status']=='completed':
            path = history.parent/'run' if history.name=='resume' else history
            folder = path/f"profile-{entry['id']}"
            receipt = read(folder/'receipt.json')
            require(receipt['range_ok'] and receipt['gpu']['uuid']==row['gpu']
                    and receipt['contract_hash']==row['contract'] and entry['kind'] in ('ncu','nsys')
                    and receipt['source_hash']==sources[receipt['verification_round']]
                    and receipt['hashes'] and all(sha(folder/file)==value for file,value in receipt['hashes'].items()),
                    'Invalid profile receipt')
            info.update(verification_round=receipt['verification_round'], totals=receipt.get('totals'),
                        receipt=sha(folder/'receipt.json'))
        data.append(info)
    return data


def paired_counters(run, captures, e):
    # Re-evaluate matching parent and child NCU receipts, even when the
    # session didn't ask the host to publish a comparison. Never write one.
    if not e.get('metric_prediction'):
        return None
    pair = []
    for role in ('parent', 'child'):
        n = e[role+'_verification_round']
        options = [p for p in captures if p['kind']=='ncu' and p.get('verification_round')==n]
        if len(options)!=1:
            return None
        _, _, contract = prepared_task(run)
        _, material, _ = _verification_materials(run, contract, 'ssh', n)
        reports, refused = _profile_evidence(run, contract, material, options[0]['id'])
        require(material['source_hash']==e[role+'_source_hash'] and len(reports)==1 and not refused,
                'Counter pair refused')
        pair.append(reports[0])
    result = compare_profiles(*pair, e['metric_prediction'])
    return dict(hypothesis=result['hypothesis'],
                delta=result.get('delta',{}).get(e['metric_prediction']['metric']))


def experiments(run, history, captures):
    rows = sorted((read(f) for f in history.glob('experiments/*.json')), key=lambda e:e['created_at'])
    for e in rows:
        part = {k:e.get(k) for k in ('status','parent_verification_round','child_verification_round',
                    'metric_prediction','change_description','l3_comparison')}
        if e['status']=='verified':
            status, _ = comparison_review(run, e) if history==run else ('not_observed',None)
            part.update(counter_evidence=status, offline_pair=paired_counters(run,captures,e))
        yield part


def checkpoint(part, band, budget):
    state = task_state(part)
    rows = state['records']
    selection = _selection(rows, band['pct'], band)
    last = rows[-1]
    return dict(reservations=len(rows), completed_explores=sum(r['purpose']=='explore'
                and r['status']=='completed' for r in rows), best=selection['formal'].get('best_round'),
                previous_pass=last.get('full_l2_passed'), previous_ms=(last.get('performance') or {}).get('median_time_ms'),
                verifications_left=budget['max_verifications']-len(rows),
                model_calls_left=budget['max_model_calls']-len(read(part/'host-model-budget.json')['records']))


def context(session):
    sizes = [sum(s[k] for k in PARTS[:-1]) for s in session['steps'] if s['totalTokens'] is not None]
    return dict(first=sizes[0], peak=max(sizes), last=sizes[-1]) if sizes else None


def outcomes(row, snapshot):
    rounds = row['rounds']
    candidates = rounds[1:-1] if rounds[-1]['purpose']=='final' else rounds[1:]
    qualified = {c['id']:c for c in snapshot['candidates'] if c['eligible']}
    band = snapshot['noise_band']['pct']
    initial = rounds[0]['source']
    seen = {initial}
    completed = {initial}
    errors = set()
    best = qualified.get(1)
    stats = Counter(dict(duplicates=0, failed=0, repeated_failures=0, regressions=0, avoided=0,
                         eligible=0, improved=0, invalid=0, measured=0))
    for r in candidates:
        dup = r['source'] in seen
        stats['duplicates'] += dup
        seen.add(r['source'])
        retest = r['source'] in completed
        if r['status']=='completed':
            completed.add(r['source'])
        if not r['passed']:
            signature = (r['kind'], tuple(sorted(r.get('failed', {}))))
            stats['failed'] += 1
            stats['repeated_failures'] += signature in errors
            errors.add(signature)
        stats['measured'] += 'timing' in r
        c = qualified.get(r['n'])
        if retest or not c or not best or c['window_group']!=best['window_group']:
            stats['invalid'] += 1
            if c and c['source_hash']==initial and (not best or c['window_group']!=best['window_group']):
                best = c
            continue
        stats['eligible'] += 1
        delta = 100*(1-c['median_time_ms']/best['median_time_ms'])
        r['delta_vs_incumbent_pct'] = round(delta, 4)
        if delta > band:
            stats['improved'] += 1
        if delta < -band:
            stats['regressions'] += 1
            stats['avoided'] += row['final'] and rounds[-1]['source'] != r['source']
        if c['promoted']:
            best = c
    stats.update(attempts=len(candidates), distinct=len(completed)-1)
    return dict(stats)


def session_result(work, phase, *, original=False):
    run = work/'run'
    config = read(work/'setup.json')
    budget = config['budget']
    expected = (study.policy(48, 12, 5400) if phase==5 else
                study.policy(22,5,3600, **({'attention_experiments':True} if work.parent.name=='attention' else {})))
    require(budget==expected, 'Unexpected budget')
    history = work/'resume' if original else run
    snap = read(history/'prior.json') if original else HostTaskBudget(
        run,read(run/'contract.json')['hash']).snapshot(readonly=True)
    parts = [work] if phase==4 else sorted(work.glob('part[0-9]'))
    if not original and (work/'resume/meta.json').exists():
        parts.append(work/'resume')
    sessions = []
    for part in parts:
        s = measure(part)
        require(s['gpu']==config['gpu'] and s['mode']==work.name and s['budget']==budget, 'Mode drift')
        s['context'] = context(s)
        if phase==5:
            s['checkpoint'] = checkpoint(part, snap['noise_band'], budget)
        sessions.append(s)
    steps = [s for m in sessions for s in m['steps']]
    bound = ledger_check(history, steps)
    sums = {k:sum(m[k] for m in sessions) for k in (*PARTS,'totalTokens','calls','invalid','tool_calls','missing_usage')}
    row = dict(**sums, sessions=sessions, bound=bound, gpu=config['gpu'], **evidence(run,config,history))
    rounds = row['rounds']
    require(rounds[0]['source']==sha(work/'seed.py')==sha(run/'seed.py') and rounds[0]['passed']
            and len(snap['records'])==len(rounds) and bound<=budget['max_model_calls']
            and len(rounds)<=budget['max_verifications'], 'Budget/seed mismatch')
    preflight = read(sorted(work.glob('window-*.json'))[-1])
    require(preflight['action']=='start' and preflight['identity']['source_hash']==rounds[0]['source']
            and preflight['identity']['device']['uuid']==config['gpu'], 'Window mismatch')
    captures = profiles(history, row)
    experiments_log = list(experiments(run,history,captures))
    row.update(profiles=captures, experiments=experiments_log,
               unverified_plans=sum(e['status']!='verified' for e in experiments_log),
               ptx_duplicates=len(snap['ptx_duplicates']), selection_review=snap['selection'],
               delivery=snap['formal_delivery'], optimization=outcomes(row,snap),
               verify_wall_s=round(sum(r['seconds'] for r in rounds),2),
               profile_wall_s=round(sum(r['wall_s'] for r in captures),2),
               preflight_ms=preflight['costs_ms'],
               candidate_samples_ms=round(sum(r.get('timing',{}).get('candidate_samples_ms',0) for r in rounds),4),
               l3_pass=bool(row['final'] and rounds[-1].get('timing',{}).get('l3_passed')),
               formal_gain=bool(row['final'] and snap['formal_delivery']['gain']))
    if phase == 5:
        row['coverage_complete'] = row['optimization']['distinct'] >= 10 and row['optimization']['measured'] >= 10
        row['finished'] = row['coverage_complete'] and row['final']
        if (work/'01.py').exists():
            from operator_agent.core.run_contract import code_hash
            expected = [code_hash(sweep.variant(*cfg)) for cfg in sweep.CONFIGS]
            seen = [r['source'] for r in rounds[1:] if r['purpose']=='explore']
            row['fixed_order'] = seen==expected
            row['file_order'] = [expected.index(h)+1 if h in expected else None for h in seen]
            if (work/'manifest.json').exists():
                require(read(work/'manifest.json')=={f'{i:02}.py':v for i,v in enumerate(expected,1)},
                        'Changed coverage manifest')
                log = work/'refusals.jsonl'
                row['gate_refusals'] = len(log.read_text().splitlines()) if log.exists() else 0
    if (work/'resume/meta.json').exists() and not original:
        initial = session_result(work, phase, original=True)
        initial['after_resume'] = row
        return initial
    return row


def report(root, phase, only=None):
    os.environ.update(OPERATOR_AGENT_QWEN_CASES=str(ROOT/'debug/v012/repair-cases'),
                      OPERATOR_AGENT_INSTALLED_PY312='1')
    tasks = {}
    for task in (('matmul',) if phase==5 else (only,) if only else p4.TASKS):
        folder = root if phase==5 else root/task
        rows = {arm: session_result(folder/arm, phase) for arm in p4.ARMS}
        for key in ('gpu','contract'):
            require(len({r[key] for r in rows.values()})==1, 'Unpaired '+key)
        require(len({r['rounds'][0]['source'] for r in rows.values()})==1, 'Unequal starting code')
        tasks[task] = rows
    return dict(tasks=tasks)
