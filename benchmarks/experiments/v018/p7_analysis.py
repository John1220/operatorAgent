"""Within-task P7 comparisons. Accepts the published JSON, never launches inference."""
import argparse
import json
from pathlib import Path

from .p7 import ARMS, TASKS, group, order, read, require


def saving(base, new):
    if base is None or new is None or not base:
        return None
    return 100 * (1 - new/base)


def per_success(total, key):
    return total[key]/total['final'] if total['final'] else None


def contrast(blocks, before, after):
    """Positive differences favor the second arm. Keep all costs in the denominator."""
    pairs = [(b[before], b[after]) for b in blocks]
    base, new = (group(list(rows)) for rows in zip(*pairs, strict=True))
    paired = [(a, b) for a, b in pairs if a['final'] and b['final']]
    return dict(n=len(pairs), final_pp=100*(new['final']-base['final'])/len(pairs),
                first_pp=100*(new['first']-base['first'])/len(pairs),
                tokens_saved_pct=saving(per_success(base, 'totalTokens'), per_success(new, 'totalTokens')),
                calls_saved_pct=saving(base['calls'], new['calls']),
                elapsed_saved_pct=saving(per_success(base, 'elapsed_s'), per_success(new, 'elapsed_s')),
                paired_successes=len(paired),
                cheaper_when_both_pass=sum(b['totalTokens'] < a['totalTokens'] for a, b in paired),
                first_gained=sum(b['first'] and not a['first'] for a, b in pairs),
                first_lost=sum(a['first'] and not b['first'] for a, b in pairs))


def comparisons(blocks):
    low, high = (contrast(blocks, e+'-compact', e+'-operator') for e in ('low', 'high'))
    return dict(operator_at_low=low, operator_at_high=high,
                high_in_compact=contrast(blocks, 'low-compact', 'high-compact'),
                high_in_operator=contrast(blocks, 'low-operator', 'high-operator'),
                low_operator_vs_high_compact=contrast(blocks, 'high-compact', 'low-operator'),
                interaction_high_minus_low={
                    key: high[key]-low[key] if None not in (low[key], high[key]) else None
                    for key in ('first_pp', 'final_pp', 'tokens_saved_pct')})


def no_device(block):
    return any(item['kind'] == 'no_device' for row in block.values() for item in row['rounds'])


def analyze(data):
    all_blocks, tasks, clean, excluded = [], {}, [], []
    require(set(data['tasks']) == set(TASKS), 'Missing tasks')
    for task, sessions in data['tasks'].items():
        blocks = [{}, {}, {}]
        require(set(sessions) == set(dict(order(task))), 'Missing or extra sessions')
        for key, arm in order(task):
            row = sessions[key]
            require(row['arm'] == arm and row['effort']+'-'+row['mode'] == arm, 'Wrong arm')
            require(row['totalTokens'] == row['cacheReadTokens']+row['inputTokens']+row['outputTokens']
                    and row['reasoning_tokens'] <= row['outputTokens'] and not row['missing_usage'],
                    'Usage mismatch')
            blocks[int(key[0])-1][arm] = row
        for arm in ARMS:
            require(group([b[arm] for b in blocks]) == data['by_task'][task][arm], 'Task total mismatch')
        tasks[task] = comparisons(blocks)
        all_blocks.extend(blocks)
        # Exclude a whole four-way block only for missing device evidence.
        # Failed numeric or compile verdicts remain in both comparisons.
        for rep, block in enumerate(blocks, 1):
            if no_device(block):
                excluded.append(f'{task}/{rep}')
            else:
                clean.append(block)
    for arm in ARMS:
        require(group([b[arm] for b in all_blocks]) == data['totals'][arm], 'Arm total mismatch')
    return dict(by_task=tasks, overall=comparisons(all_blocks),
                sensitivity=dict(excluded=excluded,
                                 totals={a: group([b[a] for b in clean]) for a in ARMS} if clean else {},
                                 comparisons=comparisons(clean) if clean else None))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('report', type=Path)
    print(json.dumps(analyze(read(p.parse_args().report)), indent=2, allow_nan=False))
