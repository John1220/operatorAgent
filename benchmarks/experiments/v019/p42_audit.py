"""Read-only P4.2 audit. Recovery is observable only on the original, charged native session."""
import argparse
from functools import partial
import importlib.util
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

from benchmarks.experiments.v018 import natural35
from benchmarks.experiments.v018.p1 import ROOT, read, require, sha
from operator_agent.app import host_workflow as hw
from operator_agent.core.run_contract import digest, stable_task_id
from operator_agent.execute import host_task_budget as hb
from operator_agent.execute.backend_ownership import cleanup_state
from . import p3, p3_audit, p4, p4_audit, p4_score, p42

TARGET = p4.DOCS/'p42.json'
CHECKPOINT = p4.DOCS/'p42-checkpoint.json'


def recovery(row, calls, receipts, records, turns, limits):
    """Relate the provider cutoff to a paid recovery request, tool result and independent final."""
    costs = row['costs']
    offset = costs['unbound']
    cuts = sorted(u['call'] for u in receipts if u.get('truncated'))
    resumed = [c for c in calls if 'recovery_of' in c]
    require(len(resumed) <= 1 and (not resumed or row['arm']=='B'), 'Unexpected recovery')
    require(len(calls)+offset == costs['calls'] and offset >= 1 and len(calls)<=limits['max_model_calls']
            and sum(c['max_output_tokens_reserved'] for c in calls)<=limits['total_output_token_reservations'],
            'Bound budget drift')
    for i, call in enumerate(calls, 1):
        step = costs['steps'][offset+i-1]
        require(call['id']==i and call['status']!='reserved'
                and call['max_output_tokens_reserved']==limits['max_output_tokens_per_call']
                and (call.get('usage') or {}).get('totalTokens')==step['totalTokens'],
                'Reservation not settled in dispatch order')
        if row['arm']=='B':
            require((call.get('finish_reason')=='max-tokens') == (i+offset in cuts),
                    'Host cutoff and provider disagree')
    detail = dict(cut_requests=cuts, turn_ends=turns, dispatch=None, resumed=False,
                  explore_after=0, final_after=False, tokens_after=None)
    if not resumed:
        return detail
    nxt, = resumed
    require(1 <= nxt['recovery_of'] == nxt['id']-1, 'Nonadjacent recovery')
    prev = calls[nxt['recovery_of']-1]
    start = offset + nxt['id']
    require(cuts and start == cuts[0]+1 and prev['finish_reason']=='max-tokens'
            and prev['status']=='failed' and prev['usage']['outputTokens']>0
            and prev['finished_at'] <= nxt['reserved_at']
            and all(prev[k]==nxt[k] for k in ('lease_id','session_id','model','provider',
                                               'reasoning_effort','max_output_tokens_reserved'))
            and prev['reasoning_effort']=='low' and 'max-tokens' in turns
            and limits['max_model_calls']-nxt['id']>=2, 'Recovery scope or credit mismatch')
    later = [r for r in records if r['reserved_epoch']*1000 >= nxt['reserved_at']]
    require(not any(r['purpose']=='final' for r in records if r not in later), 'Recovered after final')
    after = costs['steps'][start-1:]
    detail.update(dispatch=start, status=nxt['status'],
        resumed=any(t['step']>=start and t['tool']=='resume' and t['status']=='completed'
                    for t in costs['trace']),
        explore_after=sum(r['purpose']=='explore' for r in later),
        final_after=any(r['purpose']=='final' for r in later),
        tokens_after=sum(s['totalTokens'] for s in after) if all(s['totalTokens'] for s in after) else None)
    return detail


def anywhere_usage(requests, receipts, steps, *, effort):
    """Validate low on the OpenAI wire. It has no Anthropic thinking budget."""
    require(effort=='low', 'Unexpected effort')
    result = natural35.check_usage(requests, receipts, steps, effort=effort)
    by_call = {u['call']:u for u in receipts}
    failed = [dict(call=i,status=by_call.get(i,{}).get('status'),totalTokens=None)
              for i, step in enumerate(steps,1) if step['totalTokens'] is None]
    return dict(result, unconfirmed_responses=len(failed), failed_responses=failed,
                max_reasoning_reported=max((u.get('reasoning',0) for u in receipts),default=0))


def context_sizes(run, parent, tree):
    """Observe the frozen builder's UTF-8 checks, before profile attachment or MCP projection."""
    builder = tree/'operator_agent/generate/host_context.py'
    require(sha(builder)=='3ad961bfe0abfddef8155e49a38de9bc56c1a03ae3988bbe60c1622aadce4e5f',
            'Context builder drift')
    spec = importlib.util.spec_from_file_location('operator_agent.generate._p42_context',builder)
    host_context = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host_context)
    sizes = []
    encode = json.dumps

    def observe(value, *args, **kwargs):
        text = encode(value, *args, **kwargs)
        if (isinstance(value,dict) and value.get('phase')=='optimize' and 'hash' in value
                and 'candidate' in value and kwargs.get('separators')==(',', ':')):
            sizes.append(len(text.encode('utf-8')))
        return text

    with patch.dict(os.environ, OPERATOR_AGENT_INSTALLED_PY312='1', LAB_LARGE_RMS='1',
                    OPERATOR_AGENT_QWEN_CASES=str(ROOT/p4.CAPTURES)):
        _, task, contract = hw.prepared_task(run)
        source, verification, _ = hw._verification_materials(run,contract,'ssh',parent)
        with patch.object(json,'dumps',observe):
            try:
                host_context.build_host_context(task, contract, backend='ssh', phase='optimize',
                    source=source, verification=verification, task_id=stable_task_id(run),
                    observed_hardware=hw.observed_hardware(run))
            except ValueError as error:
                require(str(error)=='host context byte limit exceeded', 'Unexpected rejection')
            else:
                raise ValueError('Failed to reproduce context refusal')
    limit = host_context.MAX_CONTEXT_BYTES
    require(sizes and sizes[-1]>limit, 'Expected a measured overflow')
    return dict(parent=parent, source_bytes=len(source.encode()), limit_bytes=limit,
                attempts_bytes=sizes, excess_bytes=sizes[-1]-limit)


def slot(root, task, name, plan, *, transition=None, expected_gpu=None):
    usage = p4_audit.usage
    key = task+'/'+name
    if transition and key in transition['slots']:
        require(transition['effort']==plan['effort'] and
                transition['slots'][key]==dict(p4_score.sequence())[name], 'Assignment drift')
        plan = dict(plan, provider=transition['provider'], model=transition['model'],
                    returned_model=transition['returned_model'], meter=transition['meter'],
                    thinking_budget=None)
        usage = anywhere_usage
    row, records, band = p4_audit.slot(root, task, name, plan, usage_check=usage)
    work = root/task/name
    run = work/'run'
    policy = read(run/hb.POLICY)
    require(band['gpu_index']==(p42.SUBJECT[task] if expected_gpu is None else expected_gpu),
            'Different device index')
    state = p3_audit.task_state(run)
    calls = []
    if (run/hb.MODEL_STATE).exists():
        budget = hb.HostTaskBudget(run, policy['contract_hash'])._model_budget(policy,state)
        require(budget['receipt_verified'], 'Model budget digest mismatch')
        calls = read(run/hb.MODEL_STATE)['records']
    receipts = p3_audit.lines(work/'usage.jsonl')
    ends = [e['reason'] for e in p3_audit.model.harness.session_events(work/'events')
            if e.get('phase')=='turn_end']
    turns = [e['kind'] for e in ends]
    if row['failure']=='http_429':
        err = ends[-1].get('error') or {}
        if err.get('code')=='RATE_LIMIT' and '(2056)' in err.get('message',''):
            row['quota_error'] = 2056
            row['before_binding'] = not calls
    row['recovery'] = recovery(row, calls, receipts, records, turns, policy['limits'])
    row['policy_version'] = policy.get('search_policy',{}).get('version')
    if usage is anywhere_usage:
        rejected = [e for e in row['costs']['trace'] if e.get('phase')=='optimize'
                    and e.get('error')=='context_refused']
        if rejected:
            tree = root/'pack/runtime'/('1' if row['arm']=='A' else '2')
            row['context_replay'] = [dict(context_sizes(run,n,tree),
                steps=[e['step'] for e in rejected if e['verification_round']==n])
                for n in sorted({e['verification_round'] for e in rejected})]
    # Supplement the online classification for diagnosis. Keep recorded search
    # evidence, endpoint scoring and the full denominator untouched.
    for view, rec in zip(row['rounds'], records, strict=True):
        owner = rec.get('owner_invocation_id')
        if owner:
            view['remote_execution'] = cleanup_state(run/'tool-calls'/owner, owner)
        if rec['status']=='completed' and not rec['full_l2_passed']:
            messages = [v.get('message') or '' for v in read(Path(rec['evidence']))['verdicts']]
            shared = re.search(r'out of resource: shared memory, Required: (\d+), Hardware limit: (\d+)',
                               '\n'.join(messages), flags=re.I)
            if shared:
                view['shared_memory_bytes'] = dict(required=int(shared[1]), limit=int(shared[2]))
    if row['recovery']['dispatch']:
        recovered = calls[row['recovery']['dispatch']-row['costs']['unbound']-1]
        left = state['started_epoch'] + policy['limits']['wall_clock_s'] - recovered['reserved_at']/1000
        require(left>=720 and all(c['session_id']==recovered['session_id'] for c in calls),
                'Recovery changed session or used time reserved for final')
        row['recovery']['seconds_left'] = round(left,3)
    return row, records, band


def continuation(root):
    from . import p42_continue
    data = read(p42_continue.TARGET)
    require(data==read(root/'transition.json')==p42_continue.transition(), 'Wrong provider amendment')
    # Compare every billed response with the first observed build, including
    # the other arm. The model alias alone does not identify a build.
    receipts = p3_audit.lines(root/'rmsnorm/4-1/usage.jsonl')
    name = receipts[0].get('model','')
    require(re.fullmatch(r'deepseek-[a-z0-9-]+-flash-[0-9]+',name), 'Unexpected DeepSeek build')
    return dict(data, returned_model=name)


def summary(rows):
    rows = list(rows)
    dispatched = [s for s in rows if s['recovery']['dispatch']]
    return dict(truncated_slots=sum(bool(s['recovery']['cut_requests']) for s in rows),
                dispatched=len(dispatched),
                resumed=sum(s['recovery']['resumed'] for s in dispatched),
                final=sum(s['recovery']['final_after'] for s in dispatched),
                **{k:sum(s[k] for s in dispatched) for k in ('D','V','E','G')})


def frozen_plan(root):
    """Audit the original runtime trees even when the development checkout has moved on."""
    data = read(p42.TARGET)
    trees = {n:p3.tree_hash(root/'pack/runtime'/n) for n in ('1','2')}
    require(data == read(root/'plan.json') and data['trees']==trees, 'P4.2 runtime drift')
    base = read(root/'pack/plan.json')
    frozen = root/'pack/runtime/2'
    treatment = {path:sha(frozen/path) for path in p42.V2}
    require(data==dict(p42.plan(), trees=trees, runtimes=base['runtimes'], pack=digest(base),
                       treatment=treatment, search=treatment['operator_agent/execute/search_policy.py']),
            'P4.2 plan drift')
    return data


def audit(root, *, checkpoint=False):
    plan = frozen_plan(root)
    if checkpoint:
        data = p4_audit.paired_audit(root, plan, slot, 'operator-search-p42-checkpoint-v1',
                                     pending=(('rmsnorm',4),))
        data['pending'] = ['rmsnorm/4-1','rmsnorm/4-2']
    else:
        change = continuation(root)
        data = p4_audit.paired_audit(root, plan, partial(slot,transition=change),
                                     'operator-search-p42-results-v1')
        prior = read(CHECKPOINT)
        require(prior['plan']==data['plan'] and all(
            data['tasks'][task]['slots'][key]==s for task, group in prior['tasks'].items()
            for key,s in group['slots'].items()), 'Earlier slots changed after quota pause')
        changed = [data['tasks'][task]['slots'][key] for task,key in
                   (path.split('/') for path in change['slots'])]
        data['transition'] = digest(read(root/'transition.json'))
        data['providers'] = {plan['provider']:prior['groups'], change['provider']:p4_audit.totals(changed)}
    rows = [s for t in data['tasks'].values() for s in t['slots'].values()]
    for task in [*data['tasks'], 'all']:
        source = rows if task=='all' else data['tasks'][task]['slots'].values()
        data.setdefault('recovery',{})[task] = {arm:summary(s for s in source if s['arm']==arm)
                                               for arm in 'AB'}
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--checkpoint', action='store_true', help='Audit the first 11 pairs without scoring the gate')
    args = parser.parse_args()
    result = audit(args.root.resolve(), checkpoint=args.checkpoint)
    target = CHECKPOINT if args.checkpoint else TARGET
    if args.write:
        p3.save(target, result)
    if target.exists():
        require(read(target)==result, 'Published P4.2 results differ')
    print(json.dumps({k:result[k] for k in ('groups','verdict','recovery')},indent=2))
