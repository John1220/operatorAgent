"""Contract 34 P2 crossover. Only --execute starts new DSH/SCNet/H20 sessions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import time

from benchmarks.experiments.v014.audit import task_state
from operator_agent.app.mcp_server import TOOL_VERSION
from . import performance, results, study
from .audit import tokens
from .p1 import MODEL, PLUGIN, model, read, require, sha

TOOLS = dict(standard=43, compact=19, operator=15)
# Offline audit must be stable across plugin upgrades. Pin the actual campaign file.
MANIFEST34 = 'db0416044e673f158b16f4db952ffa18b183d229f9ee5c57e900d6a800286dc2'
PRESET34 = '1344288b9665fbb8d584cb3d11dbfcba7f4bacc2298ea3d13b6902e51075b80c'


def plan(gpus):
    require(set(gpus) == set(study.TASKS) and len(set(gpus.values())) == len(study.TASKS)
            and all(type(i) is int and i >= 0 for i in gpus.values()), 'Use four distinct H20 cards')
    return dict(tool_version=34, model=MODEL, gpus=gpus, budget=study.policy(),
                preset=PRESET34, manifest=MANIFEST34,
                start=time.time())


def run_task(root, name, gpu):
    # Each task needs its own process because the SSH runner pin is process-wide.
    for key, mode in study.sequence(name):
        work = root/'p2'/name/key
        for _ in range(90):
            line = subprocess.check_output(['ssh', '-o', 'ConnectTimeout=10', 'h20',
                f'nvidia-smi -i {gpu} --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits'],
                text=True)
            free, util = map(int, line.strip().split(','))
            if free >= 1024 and 0 <= util <= 5:
                break
            time.sleep(10)
        else:
            raise RuntimeError(f'H20 GPU {gpu} unavailable before {name}/{key}')
        print('start', name, key, 'H20', gpu, flush=True)
        study.trial(work, name, mode, gpu)


def execute(root, gpus):
    require(TOOL_VERSION == read(PLUGIN/'manifest.json')['tool_version'] == 34
            and sha(PLUGIN/'manifest.json') == MANIFEST34
            and sha(PLUGIN/'operator-preset.mjs') == PRESET34, 'Contract 34 required')
    config = plan(gpus)
    root.mkdir(mode=0o700, parents=True)
    (root/'setup.json').write_text(json.dumps(config, indent=2))
    with ProcessPoolExecutor(max_workers=len(gpus)) as pool:
        jobs = [pool.submit(run_task, root, name, gpu) for name, gpu in gpus.items()]
        for job in jobs:
            job.result()


def check_prompt(work, task):
    text, seed = study.p2_input(task)
    text += study.target(work, (work/'remote').read_text()) + '只做正确性到 L2，不做性能测量。请交付经过独立终评的源码和结果。'
    if seed:
        require((work/'seed.py').read_text() == seed, 'Fused seed changed')
        text += f'原稿位于 {work/"seed.py"}，内容如下。\n'+seed
    require((work/'prompt.txt').read_text() == text, 'P2 natural prompt changed')


def native_turn(work):
    """Keep order and workflow notice counts only. No transcript in the published report."""
    session, = work.glob('profiles/sessions/**/session.v4.jsonl.zstd')
    turn, notices = {}, Counter()
    for line in subprocess.check_output(['zstd', '-dcq', session]).splitlines():
        entry = json.loads(line)
        if entry['type'] in ('turn/start', 'turn/end'):
            key = entry['type'].split('/')[1]
            require(key not in turn, 'Unexpected extra turn')
            turn[key] = entry['time']
        elif entry['type'] == 'user/message':
            data = entry['data']
            message = data.get('message', data)
            source = message.get('source', {})
            if source.get('kind') == 'operator-workflow':
                notices[source['summary']] += 1
                if any('独立终评已完成。直接依据本回执报告' in b.get('text', '') for b in message['content']):
                    notices['direct_report'] += 1
    require(turn['start'] <= turn['end'], 'Incomplete turn')
    return turn, dict(notices)


def bound_usage(row, records, prepare_step):
    """A reservation can precede rejection at the provider boundary; usage starts at dispatch."""
    bound = row['calls'] - prepare_step
    extra = len(records) - bound
    require(1 <= prepare_step <= row['calls'] and row['bound'] == len(records)
            and extra in (0, 1), 'Bad request count')
    if extra:
        require(row['at_dispatch_cap'] and row['stop'] == 'error'
                and records[-1]['status'] == 'failed' and not records[-1].get('usage'),
                'Unexplained reservation without a dispatch')
    for rec, step in zip(records[:bound], row['steps'][prepare_step:], strict=True):
        if (rec.get('usage') or {}).get('totalTokens'):
            require(all(step.get(k) == v for k,v in tokens(rec['usage']).items()), 'Bound usage differs')
        else:
            require(step['totalTokens'] is None, 'Unmatched bound request')
    return dict(bound=bound, bound_reservations=len(records), blocked_before_send=extra)


def check_budget(work, row, events):
    path = work/'run/host-model-budget.json'
    if not path.exists():
        require(not row['bound'] and not row['rounds'], 'Missing task budget')
        return dict(bound=0, bound_reservations=0, blocked_before_send=0)
    ledger = read(path)
    state = task_state(work/'run')
    require(ledger['contract_hash'] == row['contract'] and ledger['task_id'] == state['task_id']
            and ledger['policy_hash'] == state['policy_hash'], 'Incorrect task binding')
    completed = {e['callId'] for e in events if e.get('type') == 'tool_result' and e['status'] == 'completed'}
    for e in events:
        if e.get('phase') == 'step_start':
            step = e['step']
        if (e.get('type') == 'tool_call' and e['tool'] == 'mcp__operator__operator_prepare'
                and e['callId'] in completed):
            return bound_usage(row, ledger['records'], step)
    raise ValueError('Missing successful prepare')


def delivery(row):
    """Separate eligibility, a final reservation, execution and successful delivery."""
    rounds = row['rounds']
    eligible = any(x['purpose'] == 'explore' and x['passed'] for x in rounds)
    submitted = [x for x in rounds if x['purpose'] == 'final']
    require(len(submitted) <= 1 and (not submitted) == row['missing_final'], 'Wrong final count')
    require(row['missed_eligible_final'] == (eligible and not submitted), 'Eligibility mismatch')
    require(not row['final'] or (eligible and submitted and submitted[0]['passed']
            and not submitted[0]['cache']), 'Invalid final success')
    return dict(eligible=eligible, eligible_not_delivered=eligible and not row['final'],
                final_reserved=bool(submitted),
                sealed_final=bool(row['final'] and row['selection'].get('reason') == 'sealed_ledger_source'),
                with_l3=any('L3' in r.get('levels', {}) for r in rounds))


def tool_counts(row):
    tools = Counter(t for step in row['steps'] for t in step['tools'])
    errors = Counter(t for t,_ in row['errors'])
    split = row['calls'] - row['bound']
    return dict(explicit_repair=tools['context/repair'], status_reads=tools['status'],
                unbound_tokens=sum(s['totalTokens'] or 0 for s in row['steps'][:split]),
                bound_tokens=sum(s['totalTokens'] or 0 for s in row['steps'][split:]),
                final_calls=tools['verify/final'], final_errors=errors['verify/final'],
                automatic_repair=bool(row['injected']),
                rejected_by_guard=sum(kind == 'guard' for _,kind in row['errors']))


def verify_inputs(events):
    outputs = {e['callId']: e for e in events if e.get('type') == 'tool_result'}
    rejected, unknown_keys, semantic = 0, 0, 0
    for event in events:
        if event.get('type') != 'tool_call' or event['tool'] != 'mcp__operator__operator_prepare':
            continue
        response = outputs.get(event['callId'], {})
        if response.get('status') == 'completed':
            continue
        rejected += 1
        error = str(response.get('result', ''))
        unknown_keys += '不认识的键' in error
        args = event['input']
        # All semantic rejections in this campaign concern the residual profile.
        # Count the original v34 markers, not a retrospective verdict by the live parser.
        if '内建 profile 不适用于' in error and args.get('operator') == 'fused_layernorm_residual':
            semantic += bool(re.search(r'\b(?:eps|epsilon)\s*[:=]|\baffine\b', args['request'], re.I))
    calls = [e['input'] for e in events if e.get('type') == 'tool_call'
             and e['tool'] == 'mcp__operator__operator_verify']
    finals = [a for a in calls if a.get('verification_purpose') == 'final']
    return dict(prepare_errors=rejected, unknown_keys=unknown_keys, unresolved_semantic_errors=semantic,
                final_omitted_source=sum(not a.get('code') and not a.get('code_file') for a in finals),
                omitted_stop_after=sum('stop_after' not in a for a in calls),
                explicit_l3=sum(a.get('stop_after') == 'L3' for a in calls))


def outcome(events, row):
    errors = [(e.get('reason') or {}).get('error', {}) for e in events if e.get('phase') == 'turn_end']
    quota = any(err.get('code') == 'RATE_LIMIT' and 'Token Plan quota has been exceeded' in err.get('message', '')
                for err in errors if err)
    stage = None
    if quota:
        require(row['missing_usage'] == 1 and row['steps'][-1]['totalTokens'] is None,
                'Unexpected quota response accounting')
        stage = ('after_final' if row['final'] else
                 'after_eligible_explore' if row['missed_eligible_final'] else
                 'before_prepare' if not row.get('contract') else 'before_eligible_explore')
    reported = row['stop'] == 'completed' and any(e.get('type') == 'final' and e.get('text') for e in events)
    return dict(quota_rejected=quota, quota_stage=stage, final_and_report=bool(row['final'] and reported))


def audit_row(work, task, row, config, *, version=34, prompt_check=check_prompt):
    prompt_check(work, task)
    require(row['tool_version'] == config['tool_version'] == version and row['preset'] == config['preset']
            and row['tools'] == TOOLS[row['mode']] and not row['enhanced'], 'Preset or tools changed')
    events = model.harness.session_events(work/'events')
    row.update(check_budget(work, row, events))
    if row.get('contract'):
        c = read(work/'run/contract.json')['contract']
        if task == 'matmul':
            require(c['dtype_semantics']['tf32'] is False, 'TF32 enabled')
        if task == 'attention':
            cases = c['correctness_suite']['cases']
            require({case['inputs']['scalars']['causal'] for case in cases} == {False, True},
                    'Missing causal mode')
    turn, notices = native_turn(work)
    require(row['mode'] == 'operator' or (not notices and not row['injected']), 'Preset leaked into plugin')
    row.update(turn_ms=turn, notices=notices, context=performance.context(row), **outcome(events, row),
               unbound=row['calls']-row['bound'], **delivery(row), **tool_counts(row), **verify_inputs(events))
    require(row['totalTokens'] == row['bound_tokens'] + row['unbound_tokens'], 'Unallocated usage')
    require(row['prepare_errors'] == sum(name == 'prepare' for name, _ in row['errors']),
            'Unmatched prepare failures')


def group(rows):
    extra = ('bound', 'unbound', 'bound_reservations', 'blocked_before_send',
             'eligible', 'eligible_not_delivered', 'final_reserved', 'sealed_final',
             'with_l3', 'explicit_repair', 'automatic_repair', 'status_reads', 'final_calls', 'final_errors',
             'rejected_by_guard', 'seed_reproduced', 'unbound_tokens', 'bound_tokens',
             'omitted_stop_after', 'explicit_l3', 'final_omitted_source', 'prepare_errors',
             'unknown_keys', 'unresolved_semantic_errors', 'quota_rejected', 'final_and_report')
    contexts = [r['context'] for r in rows if r['context'] is not None]
    return dict(**results.aggregate(rows), **{k: sum(r[k] for r in rows) for k in extra},
                context_sessions=len(contexts),
                first_input_mean=sum(c['first'] for c in contexts)/len(contexts) if contexts else None,
                peak_input_max=max((c['peak'] for c in contexts), default=None),
                direct_reports=sum(r['notices'].get('direct_report', 0) for r in rows))


def matched_groups(tasks, *, aggregate=None):
    """Drop the entire task/repetition when a provider usage receipt is missing.

    Keep failures before binding and runs that hit the common dispatch limit.
    """
    complete, successful = [], []
    for name, rows in tasks.items():
        for repeat in (1, 2):
            key = f'{name}/{repeat}'
            group_rows = {a: rows[f'{repeat}-{a}'] for a in study.MODES}
            if any(r['missing_usage'] for r in group_rows.values()):
                continue
            complete.append((key, group_rows))
            if all(r['final'] for r in group_rows.values()):
                successful.append((key, group_rows))

    def summary(items):
        return dict(blocks=[name for name,_ in items],
                    totals={arm: (aggregate or group)([rows[arm] for _, rows in items]) for arm in study.MODES})
    return dict(complete_usage=summary(complete), all_succeeded=summary(successful))


def paired_success(tasks, baseline):
    """Restricted to both arms succeeding in the same task and repetition."""
    pairs = [(rows[f'{i}-{baseline}'], rows[f'{i}-operator']) for rows in tasks.values() for i in (1, 2)]
    paired = [(a,b) for a,b in pairs if a['final'] and b['final'] and not a['missing_usage'] and not b['missing_usage']]
    return dict(pairs=len(paired), operator_lower=sum(b['totalTokens'] < a['totalTokens'] for a,b in paired),
                baseline_tokens=sum(a['totalTokens'] for a,_ in paired),
                operator_tokens=sum(b['totalTokens'] for _,b in paired))


def report(root):
    config = read(root/'setup.json')
    require(config['model'] == MODEL and config['tool_version'] == 34 and config['budget'] == study.policy()
            and config['manifest'] == MANIFEST34 and config['preset'] == PRESET34, 'Campaign mismatch')
    return crossover(root, config, 'scnet', audit_row, group)


def crossover(root, config, provider, audit, aggregate):
    """Same pairing, ordering, and success denominators across natural campaigns."""
    tasks = results.paired(root/'p2', 2, provider=provider, model_id=config['model'])['tasks']
    by_task, totals = {}, {}
    for task, rows in tasks.items():
        last = config['start']*1000
        for key, _ in study.sequence(task):
            row = rows[key]
            audit(root/'p2'/task/key, task, row, config)
            require(row['turn_ms']['start'] > last, 'Crossover order or overlap')
            last = row['turn_ms']['end']
        by_task[task] = {a: aggregate([r for r in rows.values() if r['mode'] == a]) for a in study.MODES}
    require(len({next(iter(rows.values()))['gpu'] for rows in tasks.values()}) == len(tasks),
            'Task cards overlap')
    for arm in study.MODES:
        totals[arm] = aggregate([r for rows in tasks.values() for r in rows.values() if r['mode'] == arm])
    return dict(phase='natural'+str(config['tool_version']), provider=provider, model=config['model'],
                effort='low', tool_version=config['tool_version'],
                gpu_index=config['gpus'], totals=totals, by_task=by_task,
                matched=matched_groups(tasks, aggregate=aggregate),
                paired_success={a: paired_success(tasks, a) for a in ('standard','compact')}, tasks=tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--execute', nargs=4, type=int, metavar=('SOFTMAX', 'MATMUL', 'FUSED', 'ATTENTION'))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.execute is not None:
        execute(root, dict(zip(study.TASKS, args.execute, strict=True)))
    else:
        print(json.dumps(report(root), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
