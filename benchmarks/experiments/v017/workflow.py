"""A single decision between two bounded submissions. Never execute model actions as code."""
from collections import Counter
from dataclasses import replace
from difflib import unified_diff
import json

from benchmarks.experiments.v014.audit import require
from benchmarks.experiments.v016.ablation import apply_edits
from operator_agent.core.run_contract import code_hash, digest
from .diagnostic_rule import facts
from .policy import BASE, repair_prompt
from .traces import transitions

ARMS = ('fixed', 'adaptive')
PAGES = ('examples', 'groups', 'pairs', 'changes')


def pages(f, child, before, after, feedback):
    """Expose only measurements of this candidate and its parent, never fixture annotations."""
    suite = f.contract.correctness_suite
    data = transitions(suite, before, after)
    changes = ''.join(unified_diff(f.source.splitlines(True), child.splitlines(True), n=1))
    result = dict(examples=feedback, changes=changes, groups=data['groups'])
    if after and all(r['verdict'] in ('passed', 'failed') for r in after):
        flags = facts(f, child, after)
        pairs = []
        for row in after:
            if row['verdict'] != 'failed' or row['layout'] != 'strided':
                continue
            def identity(r):
                inputs = r['metrics']['input_fidelity_expected']
                return digest([r['pattern'], {k: [v['shape'], v['dtype'], v['value_digest']]
                                              for k, v in inputs.items()}])
            for control in after:
                if control['layout'] == 'contiguous' and identity(row) == identity(control):
                    def sample(r):
                        m = r['metrics']
                        return dict(case=r['case_id'], verdict=r['verdict'], bad=m['bad_elements'],
                                    strides_bytes={k: v['strides'] for k, v in m['input_fidelity_expected'].items()})
                    pairs.append([sample(row), sample(control)])
        result['pairs'] = dict(matches=pairs, all_failed_nonunit_have_passing_controls=flags['paired_pass'])
    counts = Counter(row['verdict'] for row in after)
    summary = dict(counts=dict(counts), changes=dict(Counter(r['change'] for r in data['cases'].values())))
    return summary, result


def view(feedback):
    return {k: v[:BASE[k]] if k in ('examples', 'controls') else v for k, v in feedback.items()}


def review_prompt(f, source, summary, feedback, available, arm):
    require(arm in ARMS, 'Unknown arm')
    common = ('Review the first repair of a FP16 Triton kernel on H20. It failed verification. '
              'One more submission remains. Preserve ABI, FP32 accumulation, reference math, arbitrary '
              'tails and layouts. No library fallback or test specialization. Respond with JSON only. '
              'State a concise testable hypothesis (1-350 characters, no code). ')
    if arm == 'fixed':
        action = ('The host will always give the next repair session the latest failed examples and controls. '
                  'Reply {"action":"read","page":"examples","hypothesis":"..."}.')
    else:
        action = ('Choose one action. Request one evidence page for the final repair call via '
                  '{"action":"read","page":"...","hypothesis":"..."}. Available pages: '
                  + ', '.join(available) + '. examples = latest failures and controls, groups = outcome '
                  'transitions by width and layout, pairs = same-value strided/contiguous comparisons, '
                  'changes = prior edits. Or request replay of the sealed failed suite (no rerun) via '
                  '{"action":"reproduce","hypothesis":"..."}. If confident, submit immediately via '
                  '{"action":"submit","edits":[["old","new"]],"hypothesis":"..."} with exact sequential '
                  'replace-all edits. If there is no viable repair stop via {"action":"stop","hypothesis":"..."}.')
    return (common + action + '\nTask: ' + f.case['declaration']['request']
            + '\nTolerance: ' + json.dumps(f.contract.tolerance, sort_keys=True)
            + '\nLatest: ' + json.dumps(view(feedback), sort_keys=True)
            + '\nChanges in verification: ' + json.dumps(summary, sort_keys=True)
            + '\nCurrent source:\n' + source)


def parse_action(answer, arm, available, *, allowed_pages=PAGES):
    def unique(items):
        require(len(dict(items)) == len(items), 'Duplicate action field')
        return dict(items)
    obj = json.loads(answer.strip().removeprefix('```json').removesuffix('```'), object_pairs_hook=unique)
    require(type(obj) is dict and arm in ARMS, 'Invalid action')
    action = obj.get('action')
    require(type(action) is str and action in ('read', 'reproduce', 'submit', 'stop'), 'Unsupported action')
    keys = {'action', 'hypothesis'}
    if action == 'read':
        keys.add('page')
        require(obj.get('page') in allowed_pages and obj['page'] in available, 'Unavailable page')
    if action == 'submit':
        keys.add('edits')
        require(type(obj.get('edits')) is list, 'Expected edits')
    note = obj.get('hypothesis')
    require(obj.keys() == keys and type(note) is str and 0 < len(note.strip()) <= len(note) <= 350
            and note.isprintable(), 'Invalid hypothesis or fields')
    require(arm != 'fixed' or (action == 'read' and obj['page'] == 'examples'), 'Fixed route drift')
    return obj


def patch_prompt(f, source, feedback, decision, evidence):
    current = replace(f, source=source)
    payload = dict(latest=view(feedback), hypothesis=decision['hypothesis'],
                   page=decision.get('page', decision['action']), evidence=evidence)
    return repair_prompt(BASE, current, payload)


def edit(source, answer, seen):
    if answer is None:
        return None, 'output_limit'
    try:
        candidate = apply_edits(source, answer)
    except (ValueError, TypeError, SyntaxError):
        return None, 'invalid_patch'
    if code_hash(candidate) in seen:
        return None, 'duplicate'
    return candidate, 'submitted'
