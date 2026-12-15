"""Only the repair and revision prompts and the observation window can evolve."""
import json

from benchmarks.experiments.v014.audit import require
from operator_agent.core.run_contract import digest
from .replay import DEV

BASE = dict(repair='Identify the cause from the observations and source. Make minimal correct edits.',
            review='Look for transferable causes of failed or expensive repairs.',
            examples=4, controls=2)


def parse_policy(raw):
    def unique(items):
        require(len(dict(items)) == len(items), 'Repeated policy field')
        return dict(items)

    p = json.loads(raw.strip().removeprefix('```json').removesuffix('```'), object_pairs_hook=unique)
    require(type(p) is dict and p.keys() == BASE.keys(), 'Unexpected policy fields')
    for key, maximum in [('repair', 800), ('review', 400)]:
        require(type(p[key]) is str and 0 < len(p[key].strip()) <= maximum
                and all(c.isprintable() or c == '\n' for c in p[key]), 'Invalid guidance')
    for key, minimum, maximum in [('examples', 1, 8), ('controls', 0, 4)]:
        require(type(p[key]) is int and minimum <= p[key] <= maximum, 'Invalid evidence window')
    return p


def repair_prompt(policy, fixture, observation):
    view = dict(observation)
    for k in ('examples', 'controls'):
        if k in view:
            view[k] = view[k][:policy[k]]
    precision = fixture.case['declaration']['precision'].upper()
    return (f'Repair this {precision} H20 Triton kernel. Keep reasoning brief. Preserve the public ABI, math, '
            'FP32 accumulation, arbitrary tails and strides. No library fallback or special casing tests. '
            'Return ONLY a JSON array of exact substring edits [["old","new"]]. '
            'All occurrences replaced sequentially. No markdown.\n'
            'Task: ' + fixture.case['declaration']['request'] + '\nTolerance: '
            + json.dumps(fixture.contract.tolerance, sort_keys=True)
            + '\nObservations: ' + json.dumps(view, sort_keys=True)
            + '\nRepair guidance: ' + policy['repair'] + '\nSource:\n' + fixture.source)


def revision_prompt(parent, history, observations):
    require(set(observations) == set(DEV) and history and history[-1]['decision'] == parent,
            'Incorrect revision context')
    traces = []
    for trial in history:
        require(set(trial['results']) == set(DEV), 'Expected development tasks only')
        traces.append(dict(policy=trial['policy'], selected=trial['decision'] == digest(trial['policy']),
                           results={name: {k: result[k] for k in ('status', 'tokens', 'evidence')}
                                    for name, result in trial['results'].items()}))
    current = next(t['policy'] for t in traces if digest(t['policy']) == parent)
    return ('Improve your own reusable Triton repair policy for future tasks. '
            'First maximize independent full-suite passes without losing solved tasks. '
            'At equal nonzero passes aim to save at least 10% total repair tokens. '
            'Use the parent review guidance to update BOTH repair guidance and how future generations '
            'review this policy. Avoid task names, variable names, specific shapes, case IDs and literal patches. '
            'No changes to the grader, ABI, tools, or budget. No code. Reply ONLY with a JSON object '
            'with four keys: repair (1-800 characters), review (1-400 characters), examples '
            '(integer 1-8 failed cases to show), controls (integer 0-4 passed cases to show). '
            'Keep both instructions concise. Change the behavior used by the repair model.\n'
            'Parent: ' + json.dumps(current, sort_keys=True)
            + '\nInitial failures: ' + json.dumps(observations, sort_keys=True)
            + '\nDevelopment history: ' + json.dumps(traces, sort_keys=True))


def promote(prior, candidate, *, tasks=DEV):
    """A regression on even one solved development task vetoes promotion."""
    def score(results):
        require(tasks and set(results) == set(tasks), 'Incomplete development set')
        solved = set()
        for name, row in results.items():
            require(row['status'] in ('passed', 'failed', 'invalid_patch', 'output_limit')
                    and type(row['tokens']) is int and row['tokens'] > 0, 'Unscorable result')
            if row['status'] == 'passed':
                solved.add(name)
        return solved, sum(r['tokens'] for r in results.values())

    old, cost = score(prior)
    new, spend = score(candidate)
    if not old <= new:
        return False, 'regression'
    if old < new:
        return True, 'more_repairs'
    if new and spend * 10 <= cost * 9:
        return True, 'lower_cost'
    return False, 'insufficient_gain'
