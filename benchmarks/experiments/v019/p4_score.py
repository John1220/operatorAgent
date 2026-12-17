"""P4 paired analysis. Freeze the denominators before launching either arm."""
from collections import Counter

from benchmarks.experiments.v018.p1 import require
from . import p3_score

TASKS = ('matmul', 'attention', 'rmsnorm')
ORDER = ('AB', 'BA', 'BA', 'AB')
OUTCOMES = ('B_only', 'both', 'neither', 'A_only')


def sequence():
    for r, order in enumerate(ORDER, 1):
        for i, arm in enumerate(order, 1):
            yield f'{r}-{i}', arm


def outcome(left, right):
    return {(False, True): 'B_only', (True, True): 'both',
            (False, False): 'neither', (True, False): 'A_only'}[left, right]


def pair(task, n, slots, comparable):
    order = ORDER[n-1]
    a, b = (slots[f'{n}-{order.index(arm)+1}'] for arm in 'AB')
    require(a['arm'] == 'A' and b['arm'] == 'B', 'Arm mismatch')
    match = bool(comparable and a['V'] and b['V'])
    return dict(task=task, repeat=n, order=order, comparable=match,
                E=outcome(a['E'], b['E']), G=outcome(a['G'], b['G']),
                B_minus_A_delta_pp=round(b['delta_pct']-a['delta_pct'], 6) if match else None)


def matched(left, right):
    return all(p3_score.clean(a, b, {}) for a in (left[0], left[-1]) for b in (right[0], right[-1]))


def tally(pairs):
    out = {}
    for key in ('E', 'G'):
        counts = Counter(p[key] for p in pairs)
        out[key] = dict(**{k: counts[k] for k in OUTCOMES}, net=counts['B_only']-counts['A_only'])
    return out


def verdict(groups, pairs, *, hard_checks, complete_costs):
    a, b = (groups[arm] for arm in 'AB')
    require(a['n'] == b['n'] == 12 and len(pairs) == 12 and
            {(p['task'], p['repeat'], p['order']) for p in pairs} ==
            {(t, n, order) for t in TASKS for n, order in enumerate(ORDER, 1)}, 'Missing pair')
    by_task = {t: tally([p for p in pairs if p['task']==t]) for t in TASKS}
    total = tally(pairs)
    for key in ('E', 'G'):
        require(total[key]['net'] == b[key]-a[key], 'Verdict tally differs')
        total[key]['positive_tasks'] = sum(s[key]['net']>0 for s in by_task.values())
    delivery = b['D'] >= max(11, a['D']) and b['V'] >= 10 and hard_checks
    search = total['E']['net'] >= 2 and total['E']['positive_tasks'] >= 2 and b['G'] >= a['G']
    cost = bool(complete_costs and a['costs']['totalTokens'] > 0 and
                5*b['costs']['totalTokens'] <= 6*a['costs']['totalTokens'])
    formal = total['G']['net'] >= 2 and total['G']['positive_tasks'] >= 2
    return dict(by_task=by_task, total=total, hard_checks=hard_checks, complete_costs=complete_costs,
                delivery=delivery, search=search, cost=cost, formal_expansion=bool(
                    delivery and search and cost and formal), passed=bool(delivery and search and cost))
