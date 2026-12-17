"""P4 evidence extraction and review. Only reads finished slots. No remote access."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re

from benchmarks.experiments.v018 import minimax
from benchmarks.experiments.v018.p1 import read, require, sha
from operator_agent.core.contract import load_dict
from operator_agent.core.run_contract import code_hash, digest
from operator_agent.execute import host_task_budget as hb, search_identity
from . import p3, p3_audit, p4, p4_score

DOCS = p4.DOCS
TARGET = DOCS/'p4.json'


def usage(requests, receipts, steps, *, effort):
    """Keep a failed HTTP dispatch with unknown usage. Never impute a zero or a response model."""
    by_call = {u['call']:u for u in receipts}
    require(len(requests)==len(steps) and len(by_call)==len(receipts)
            and set(by_call)<=set(range(1,len(steps)+1)), 'Inconsistent dispatch numbers')
    failed = []
    ok = []
    for i, (req,step) in enumerate(zip(requests,steps,strict=True),1):
        require(req['provider']==minimax.PROVIDER and req['model']==minimax.MODEL
                and req['origin']==minimax.ORIGIN and req['path']=='/anthropic/v1/messages'
                and req['thinking']=='enabled' and req['effort']==effort=='low'
                and req['thinking_budget']==2048, 'Dispatch configuration changed')
        receipt = by_call.get(i,{})
        if step['totalTokens'] is None:
            require(receipt.get('total_tokens') is None and not receipt.get('complete'),
                    'Usage disagreement requires manual review')
            failed.append(dict(call=i,status=receipt.get('status'),totalTokens=None))
        else:
            ok.append((req,dict(receipt,call=len(ok)+1),step))
    result = (minimax.usage(*zip(*ok),effort=effort) if ok else
              dict(returned_models={}, reasoning_tokens=0, reasoning_receipts=0,
                   above_requested_budget=0, max_reasoning_reported=0))
    return dict(result,unconfirmed_responses=len(failed),failed_responses=failed)


def diagnostic_direction(parent, code, *, version=1):
    """An offline sensitivity check. Never changes the dispatch or endpoint score."""
    def without_docstrings(source):
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(node) is not None:
                node.body.pop(0)
        return ast.unparse(tree)

    def axis(left, right):
        a = search_identity.identity(left, version=version)
        b = search_identity.identity(right, version=version)
        if a['key'] == b['key']:
            return 'same'
        try:
            return search_identity.direction(a,b,version=version)
        except ValueError:
            return 'multiple'

    try:
        return axis(parent,code), axis(without_docstrings(parent),without_docstrings(code))
    except (ValueError, SyntaxError, RecursionError):
        return 'unknown','unknown'


def proposal_review(work, trace, *, version=1):
    run = work/'run'
    events = p3_audit.model.harness.session_events(work/'events')
    attempts = []
    for call, line in zip((e for e in events if e.get('type')=='tool_call'),trace,strict=True):
        if line['tool'] != 'verify' or line.get('verification_purpose','explore') != 'explore':
            continue
        args = call.get('input') or {}
        code = args.get('code')
        exp = line.get('experiment_id','')
        if not code or not re.fullmatch(r'[a-f0-9]{32}',exp):
            continue
        path = run/'experiments'/(exp+'.json')
        if not path.is_file():
            continue
        registration = read(path)
        n = registration['parent_verification_round']
        parent = (run/f'verify-{n}'/'candidate.py').read_text()
        require(code_hash(parent)==registration['parent_source_hash'], 'Wrong parent in replay')
        original, normalized = diagnostic_direction(parent, code, version=version)
        attempts.append(dict(step=line['step'], parent=n, experiment=exp, source=code_hash(code),
                             error=line.get('error'), original=original, without_docstrings=normalized))
    return attempts


def failure_reason(work, cost):
    if cost['failed_responses']:
        status = cost['failed_responses'][-1]['status']
        return f'http_{status}' if status else 'missing_receipt'
    if cost['stop']=='max-tokens':
        return 'output_limit'
    events = p3_audit.model.harness.session_events(work/'events')
    for event in events:
        if event.get('phase')=='turn_end':
            error = (event.get('reason') or {}).get('error') or {}
            if isinstance(error,dict) and error.get('code')=='TRANSPORT':
                if 'without a stop reason' in error.get('message',''):
                    return 'missing_stop_reason'
                return 'transport'
    return 'no_delivery'


def frozen_plan(root):
    plan = read(root/'plan.json')
    frozen = root/'pack/runtime/2/operator_agent/execute/search_policy.py'
    require(plan == read(DOCS/'p4-plan.json') == dict(p4.plan(), trees=plan['trees'],
                                                      search=sha(frozen)), 'Plan drift')
    require(digest(read(root/'pack/plan.json')) == plan['p3'], 'P3 runtime drift')
    for num, tree in plan['trees'].items():
        path = root/'pack/runtime'/num
        require(p3.tree_hash(path) == tree, 'Frozen tree drift')
    return plan


def slot(root, task, name, plan, *, usage_check=usage):
    arm = dict(p4_score.sequence())[name]
    work = root/task/name
    run = work/'run'
    cfg = plan['tasks'][task]
    fixture = cfg['fixture']
    pin = read(work.parent/'pin.json')
    require((work/'finished.json').is_file(), 'Not settled')
    info = dict(plan, budget=cfg['budget'], declaration=cfg['declaration'],
                contract=fixture['contract'], seed=fixture['seed'])
    row, records, band = p3_audit.audit_slot(work, arm, info, pin['gpu'],
                                            prompt=p4.prompt(task), fixture=fixture,usage_check=usage_check)
    contract = load_dict(read(run/'contract.json')['contract'])
    require(band['gpu_index'] == pin['index'] and band['identity']['capture_sha256'] ==
            contract.cases[0].capture_sha256 and bool(contract.cases[0].capture_sha256) == (task=='rmsnorm'),
            'Input capture or device drift')
    if task != 'matmul':
        server = work.parent/('.runtime-'+name)/'remote_scripts/runner_server.py'
        require((work/'runner.sha256').read_text() == sha(server), 'Warm transport drift')
        row['runner'] = sha(server)
    cost = row['costs']
    cost['setup_and_other_s'] = round(cost['wall_s']-cost['preflight_s']-
                                      row['rounds'][0]['seconds']-cost['elapsed_s'],3)
    cost['complete'] = (cost['calls'] > 0 and cost['bound'] <= 22 and cost['calls'] <= 23 and
                        not cost['missing_usage'] and cost['totalTokens'] == sum(
                            cost[k] for k in p3_audit.results.PARTS))
    row['task'] = task
    row['failure'] = None if row['D'] else failure_reason(work,cost)
    row['proposal_review'] = proposal_review(work, cost['trace'],
        version=plan.get('policy_version', 1) if arm=='B' else 1)
    row['refused_finals'] = []
    for event in cost['trace']:
        if event.get('error') != 'search_final':
            continue
        # Multiple refused final attempts can share a task, but each model
        # step has its own already-charged reservation.
        receipts = []
        for path in (run/'tool-calls').glob('*/result.json'):
            receipt = read(path)
            if receipt.get('isError'):
                body = json.loads(receipt['content'][0]['text'])
                if (body.get('error')=='search_final' and
                        body['host_task']['model_budget']['calls']['reserved']==event['step']-cost['unbound']):
                    receipts.append(body)
        require(len(receipts)==1, 'Missing or ambiguous refusal evidence')
        body, = receipts
        snapshot = body['host_task']
        row['refused_finals'].append(dict(step=event['step'], allowed=snapshot['can_reserve_final'],
            **{k:snapshot['search'][k] for k in ('calls_left','seconds_left','slots_left','action','reason','best')}))
    row['eligible'] = False
    repeated = set()
    checks = []
    for rec, view in zip(records,row['rounds'],strict=True):
        perf = rec.get('performance') or {}
        view['evidence'] = rec.get('search_evidence')
        if rec['status']=='completed' and not rec['full_l2_passed']:
            raw = read(Path(rec['evidence']))
            verdict = next((v for v in raw['verdicts'] if v['level']=='L2'),{})
            metrics = verdict.get('metrics',{})
            cases = metrics.get('correctness',{}).get('cases',[])
            exception = re.search(r'\b(\w+Error):',verdict.get('message') or '')
            view['primary_exception'] = exception.group(1) if exception else None
            view['primary_bad_elements'] = metrics.get('bad_elements')
            view['primary_compared'] = metrics.get('compared_elements')
            view['not_run'] = [c['case_id'] for c in cases if c['verdict']=='not_run']
            view['unknown'] = [c['case_id'] for c in cases if c['verdict']=='unknown']
            view['execution_errors'] = [c['case_id'] for c in cases
                                        if '远程执行失败' in c.get('reason','')]
            view['compile_failure'] = bool(metrics.get('candidate_compile_failure'))
            require('L3' not in view['levels'] and not perf and not view['promoted'],
                    'An unqualified candidate was timed or promoted')
        if perf:
            view.update(intruder_suspected=perf.get('measurement_intruder_suspected'),
                        gpu_shared=perf.get('gpu_shared_with_others'))
        if rec['purpose'] == 'explore':
            prefix = hb._selection(records[:rec['id']], band['pct'], band, strict=arm=='B')
            row['eligible'] |= prefix['best'] is not None
            if arm == 'B':
                meta = rec['search']
                key = meta['identity']['key']
                if key in repeated and not meta.get('retest_of'):
                    checks.append('duplicate')
                if rec['status']=='completed':
                    repeated.add(key)
                if rec['id'] > 1:
                    best = hb._selection(records[:rec['id']-1],band['pct'],band,strict=True)['best']
                    if not best or best['source_hash'] != meta['parent_source_hash']:
                        checks.append('wrong_parent')
                    if meta['slots_left'] < 1 or meta['calls_left'] < 2:
                        checks.append('final_reserve')
        elif rec['purpose'] == 'final':
            if not row['D'] and rec['full_l2_passed'] and rec['status']=='completed':
                checks.append('unconfirmed')
            if row['D'] and (view['source']!=row['rounds'][row['best_round']-1]['source']
                             or view['cache'] or view['cases']!={'passed':len(fixture['cases'])}):
                checks.append('wrong_delivery')
    if row['eligible'] and not any(r['purpose']=='final' for r in records):
        checks.append('missed_final')
    # Old Harness repairs can reuse an experiment ID. Link by actual tool payloads,
    # since the experiment's child pointer then only names the last attempt.
    links = {p['source']:p['experiment'] for p in row['proposal_review'] if not p['error']}
    for prev, cur in zip(row['rounds'],row['rounds'][1:]):
        if (arm=='A' and prev.get('passed') is False and cur['purpose']=='explore'
                and links.get(prev['source']) and links[prev['source']]==links.get(cur['source'])):
            cur['repair_of'] = prev['n']
    row['violations'] = sorted(set(checks))
    if row['V']:
        row['final_regression'] = row['delta_pct'] < -row['band_pct']
    return row, records, band


def group(items):
    result = p3_audit.aggregate(items)
    result['repair_attempts'] += sum('repair_of' in r for s in items for r in s['rounds'])
    result['eligible'] = sum(row['eligible'] for row in items)
    result['violations'] = dict(Counter(v for row in items for v in row['violations']))
    result['errors'] = dict(Counter(t['error'] for row in items for t in row['costs']['trace'] if 'error' in t))
    result['final_regressions'] = sum(bool(row.get('final_regression')) for row in items)
    result['costs']['setup_and_other_s'] = round(sum(r['costs']['setup_and_other_s'] for r in items),3)
    result['costs']['truncated'] = sum(r['costs']['truncated'] for r in items)
    result['costs']['reasoning_receipts'] = sum(r['costs']['reasoning_receipts'] for r in items)
    result['costs']['known_only'] = any(not r['costs']['complete'] for r in items)
    result['undelivered'] = dict(Counter(r['failure'] for r in items if not r['D']))
    return result


def totals(rows):
    return {arm:group([s for s in rows if s['arm']==arm]) for arm in 'AB'}


def audit(root):
    return paired_audit(root, frozen_plan(root), slot, 'operator-search-p4-results-v1')


def paired_audit(root, plan, inspect_slot, schema, *, pending=()):
    tasks, pairs, all_slots = {}, [], []
    for task in p4_score.TASKS:
        slots, records = {}, {}
        last = 0
        for name, arm in p4_score.sequence():
            if (task, int(name[0])) in pending:
                continue
            slots[name], records[name], window = inspect_slot(root, task, name, plan)
            require(window['created_epoch'] >= last-1, 'Wrong slot order')
            last = records[name][-1]['finished_epoch']
            all_slots.append(slots[name])
        require(len({s.get('runner') for s in slots.values()})==1, 'Different transport')
        for n in range(1,5):
            if (task,n) in pending:
                continue
            left,right = (records[f'{n}-{i}'] for i in (1,2))
            pair = p4_score.pair(task,n,slots,p4_score.matched(left,right))
            pairs.append(pair)
        tasks[task] = dict(groups=totals(slots.values()),slots=slots)
    groups = totals(all_slots)
    verdict = None
    if not pending:
        verdict = p4_score.verdict(groups,pairs,hard_checks=not bool(groups['B']['violations']),
                                   complete_costs=all(row['costs']['complete'] for row in all_slots))
    data = dict(schema=schema, plan=digest(plan), gpu='NVIDIA H20',
                usage_rule='Token sums include confirmed usage only. Null receipts have unknown cost.',
                verdict=verdict, groups=groups, pairs=pairs, tasks=tasks)
    require(not re.search(r'GPU-[a-f0-9]{8}|/(?:Users|home|data3|private|var|tmp)/|Bearer |api_key|kb-[\da-f]{32}',
                          json.dumps(data), re.I), 'Private metadata in publication')
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    data = audit(args.root.resolve())
    if args.write:
        p3.save(TARGET,data)
    if TARGET.exists():
        require(read(TARGET)==data, 'Published summary differs from raw evidence')
    print(json.dumps(dict(groups=data['groups'],verdict=data['verdict']),indent=2))
