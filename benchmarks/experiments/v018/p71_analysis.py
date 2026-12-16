"""Recompute the P7.1–P7.4 paired contrasts from published sessions, without DSH or GPU."""
import argparse
import json
from pathlib import Path

from . import minimax, p71
from .p7_analysis import contrast, no_device, saving


def paired(blocks):
    if not blocks:
        return None
    totals = {arm: p71.group([b[arm] for b in blocks]) for arm in p71.ARMS}
    a, b = (totals[key] for key in p71.ARMS)
    return dict(contrast(blocks, *p71.ARMS),
                lower_total_tokens=sum(p['auto']['totalTokens'] < p['manual']['totalTokens'] for p in blocks),
                calls_avoided=a['calls']-b['calls'], repairs_avoided=a['repairs']-b['repairs'],
                manual_reads_avoided=a['explicit_repair']-b['explicit_repair'],
                after_seed_saved_pct=saving(a['after_seed_tokens'], b['after_seed_tokens']),
                total_saved_pct=saving(a['totalTokens'], b['totalTokens']))


def call_breakdown(blocks):
    """Post-hoc accounting only. Request count itself is affected by the intervention."""
    counts = {}
    for block in blocks:
        a, b = block['manual'], block['auto']
        if not (a['final'] and b['final']):
            continue
        key = 'same' if a['calls']==b['calls'] else ('fewer' if b['calls'] < a['calls'] else 'more')
        counts.setdefault(key, []).append(block)
    return {key: dict(n=len(rows), **{arm: sum(row[arm]['totalTokens'] for row in rows)
                                      for arm in p71.ARMS}) for key, rows in counts.items()}


def receipt_summary(task, rounds, size):
    """Count sealed L2 primary and case receipts separately from GPU availability."""
    result = dict(rounds=0, device=0, required=0, verified=0, primary=0, cases=0)
    for r in rounds:
        result['rounds'] += 1
        result['device'] += bool(r.get('device'))
        if task != 'layernorm':
            p71.require(r.get('reference') == 'not_required' or r['status'] != 'completed',
                        'Unexpected reference for CPU oracle')
            continue
        result['required'] += 1
        if r.get('reference') == 'passed':
            p71.require(r['device'] and r.get('primary_receipts') == 1 and r.get('case_receipts') == size,
                        'Partial reference receipts')
            result['verified'] += 1
            result['primary'] += r['primary_receipts']
            result['cases'] += r['case_receipts']
        else:
            p71.require(not r['passed'] and not r.get('cases', {}).get('failed'), 'Missing measured receipts')
    return result


def p72_details(data, spec, blocks):
    # Descriptive only. Choosing to read repair is a post-assignment action.
    receipts = {}
    for task, sessions in data['tasks'].items():
        ref = data['preflight'][task]
        receipts[task] = {
            'controls': receipt_summary(task, [ref['check'], *ref['controls'].values()], spec.SIZES[task]),
            'sessions': receipt_summary(task, (v for r in sessions.values() for v in r['rounds']), spec.SIZES[task])}
    reads = {}
    for name, value in (('read', True), ('skipped', False), ('unobserved', None)):
        items = [b for b in blocks if b['manual']['first_manual_read'] is value]
        if items:
            reads[name] = dict(n=len(items), **{arm: sum(b[arm]['totalTokens'] for b in items)
                                                for arm in p71.ARMS})
    return dict(receipts=receipts, by_manual_read_before_first_fix=reads)


def cohort(blocks, spec):
    rows = {arm: [b[arm] for b in blocks] for arm in p71.ARMS}
    return dict(contrast=paired(blocks), totals={arm: p71.group(items) for arm, items in rows.items()},
                diagnostics={arm: spec.summarize(items) for arm, items in rows.items()})


def analyze(data):
    config = data['config']
    phase = config['phase']
    spec = p71.series(phase)
    expected = p71.plan(config['gpus'], phase, before_switch='transition' in config)
    if phase=='p7.3' and 'transition' in config:
        expected['transition'] = minimax.transition()
    p71.require(config == expected and config['effort']=='low' and set(data['tasks'])==set(spec.TASKS),
                'Not a complete paired series')
    tasks, blocks, excluded, measured = {}, [], [], []
    matched, crossed, matched_by_task = [], [], {}
    named_pairs, compile_blocks = {}, []
    for task, sessions in data['tasks'].items():
        order = dict(p71.order(task, phase))
        p71.require(set(sessions) == set(order) and config['order'][task] == order, 'Missing or reordered assignment')
        task_blocks = [{}, {}, {}, {}]
        ref = data['preflight'][task]
        controls = dict(ref['controls'], both=ref['check'])
        p71.validate_controls(task, controls, phase)
        for key, arm in order.items():
            row = sessions[key]
            assignment = minimax.assignment(config, key)
            if phase in ('p7.3', 'p7.4'):
                p71.require((row['provider'], row['model']) == (assignment['provider'], assignment['model']),
                            'Provider or model assignment changed')
            p71.require(row['arm']==arm and row['effort']=='low' and row['mode']=='operator'
                        and row['tools']==15 and row['preset']==config['presets'][arm]
                        and row['gpu']==ref['gpu'] and row['budget']==config['budget']
                        and row['returned_models']=={assignment['returned_model']:row['calls']}, 'Arm or model drift')
            p71.require(not row['missing_usage'] and row['reasoning_tokens'] <= row['outputTokens']
                        and row['totalTokens']==row['inputTokens']+row['cacheReadTokens']+row['cacheWriteTokens']+row['outputTokens']
                        and row['calls']==len(row['steps']) and row['totalTokens']==sum(s['totalTokens'] for s in row['steps']),
                        'Invalid metering')
            p71.require(all(row[k]==v for k,v in p71.repair_steps(row).items()), 'Repair timing drift')
            if row['seed_reproduced']:
                first = p71.p7.seed_round(row)
                p71.require(row['contract']==ref['contract'] and first['source']==ref['check']['source']
                            and first['suite']==ref['check']['suite'] and set(first['failed'])==set(ref['check']['failed']),
                            'Seed mismatch')
            if phase in ('p7.3', 'p7.4'):
                spec.check_session(task, row, ref)
            if arm=='manual':
                p71.require(not row['injected'] and not any(i['automatic'] for i in row['repair_facts']),
                            'Automatic evidence in manual arm')
            task_blocks[int(key.split('-')[0])-1][arm] = row
        for arm in p71.ARMS:
            p71.require(p71.group([b[arm] for b in task_blocks]) == data['by_task'][task][arm],
                        'Per-task aggregate changed')
        for i,b in enumerate(task_blocks,1):
            if no_device(b):
                excluded.append(f'{task}/{i}')
            else:
                measured.append(b)
        if 'transition' in config:
            same = [b for b in task_blocks if all(r['provider']==minimax.PROVIDER for r in b.values())]
            mixed = [b for b in task_blocks if len({r['provider'] for r in b.values()}) > 1]
            p71.require(len(same)==3 and len(mixed)==1, 'Unexpected provider crossover')
            matched.extend(same)
            crossed.extend(mixed)
            matched_by_task[task] = cohort(same, spec)
        tasks[task] = paired(task_blocks)
        if phase == 'p7.4':
            named_pairs.update({f'{task}/{i}': b for i,b in enumerate(task_blocks, 1)})
            if task in spec.EXPECTED:
                compile_blocks.extend(task_blocks)
        blocks.extend(task_blocks)
    for arm in p71.ARMS:
        p71.require(p71.group([b[arm] for b in blocks]) == data['totals'][arm], 'Total changed')
    report = dict(by_task=tasks, overall=paired(blocks), sensitivity=dict(excluded=excluded, paired=paired(measured)),
                  paired_success_by_auto_request_count=call_breakdown(blocks))
    if phase == 'p7.2':
        report.update(p72_details(data, spec, blocks))
    if phase in ('p7.3', 'p7.4'):
        report['diagnostics'] = {arm: spec.summarize([b[arm] for b in blocks]) for arm in p71.ARMS}
    if phase == 'p7.4':
        # Keep every attempt in the primary estimate, including tool failures
        # before the first dispatch to the GPU. Drop entire pairs only here.
        def sensitivity(affected):
            excluded = [k for k,b in named_pairs.items() if any(affected(r) for r in b.values())]
            return dict(excluded=excluded, paired=paired([b for k,b in named_pairs.items() if k not in excluded]))
        report['without_failed_reservations'] = sensitivity(
            lambda r: any(v['kind']=='tool_failure' for v in r['rounds']))
        report['without_tool_errors'] = sensitivity(lambda r: bool(r['errors']))
        report['compile_starts'] = cohort(compile_blocks, spec)
    if 'transition' in config:
        report['minimax_pairs'] = dict(cohort(matched, spec), by_task=matched_by_task)
        report['cross_provider_pairs'] = cohort(crossed, spec)
        report['provider_costs'] = {name: p71.group([r for b in blocks for r in b.values() if r['provider']==name])
                                    for name in (config['provider'], minimax.PROVIDER)}
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    print(json.dumps(analyze(p71.read(parser.parse_args().report)), indent=2, allow_nan=False))
