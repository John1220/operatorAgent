"""Bounded observations for a sealed repair round. Never parse candidate or log prose."""
from collections import Counter

from ...core.run_contract import digest
from ...decide.failure_route import candidate_compile_event
from ...decide.measurement import TRANSPORT_ANSWERED, TRANSPORT_KEY


def _cases(metrics, suite):
    """Account for every declared case, including those that did not run."""
    check = metrics.get('correctness')
    if (suite is None or not isinstance(check, dict) or check.get('verdict') != 'failed'
            or check.get('suite_hash') != suite.digest()
            or check.get('declared_cases') != len(suite.cases)
            or not isinstance(check.get('cases'), list)
            or len(check['cases']) != len(suite.cases)):
        return None
    expected = {c.case_id: c for c in suite.cases}
    rows = {}
    for r in check['cases']:
        if not isinstance(r, dict) or type(r.get('case_id')) is not str:
            return None
        c = expected.pop(r['case_id'], None)
        if c is None or r.get('verdict') not in ('passed', 'failed', 'not_run'):
            return None
        if r['verdict'] != 'not_run' and (
                r.get('layout') != c.layout or r.get('pattern') != c.pattern
                or r.get('shape_key') != c.inputs.key()
                or r.get('dtypes') != {t.name: t.dtype for t in c.inputs.tensors}):
            return None
        rows[c.case_id] = r
    return rows


def _numeric(metrics, suite):
    """Only full, known input comparisons can support a numerical contrast."""
    if (metrics.get('input_fidelity_verified', True) is not True
            or metrics.get('reference_identity_unknown') or metrics.get('reference_error')
            or metrics.get('correctness_primary_verdict') == 'unknown'
            or metrics.get(TRANSPORT_KEY, TRANSPORT_ANSWERED) != TRANSPORT_ANSWERED):
        return None
    rows = _cases(metrics, suite)
    if not rows:
        return None
    for row in rows.values():
        if row['verdict'] == 'not_run':
            return None
        for key in ('metrics', 'repeat_metrics') if 'repeat_metrics' in row else ('metrics',):
            m = row.get(key)
            if (not isinstance(m, dict) or m.get('input_fidelity_verified') is not True
                    or m.get('reference_error') or m.get('reference_identity_unknown')
                    or m.get(TRANSPORT_KEY, TRANSPORT_ANSWERED) != TRANSPORT_ANSWERED
                    or m.get('candidate_compile_failure') or m.get('reference_nonfinite') != 0
                    or m.get('coverage') != 1 or m.get('required_matched_ratio') != 1):
                return None
            bad, total = m.get('bad_elements'), m.get('compared_elements')
            if (type(bad) is not int or type(total) is not int or total <= 0 or not 0 <= bad <= total
                    or (bad > 0) != (row['verdict'] == 'failed')):
                return None
    return rows if any(r['verdict'] == 'failed' for r in rows.values()) else None


def _previous_rows(current, previous, suite):
    if (not previous or previous.get('round') != current['round'] - 1
            or previous.get('ok') is not True or previous.get('evidence_complete') is not True
            or current.get('implementation_stable') is not True
            or previous.get('implementation') != current.get('implementation')
            or previous.get('contract_hash') != current.get('contract_hash')
            or previous.get('backend') != current.get('backend')
            or previous.get('implementation_stable') is not True
            or previous.get('cache_hit') or current.get('cache_hit')
            or previous.get('binding', {}).get('pinned_target') != current.get('binding', {}).get('pinned_target')
            or previous.get('route', {}).get('kind') != 'numeric'
            or previous.get('levels') != {'L1': True, 'L2': False}):
        return None
    l2 = [v for v in previous.get('verdicts', ()) if isinstance(v, dict)
          and v.get('level') == 'L2' and v.get('passed') is False]
    return _numeric(l2[0].get('metrics', {}), suite) if len(l2) == 1 else None


def repair_evidence(source, verification, suite, previous=None):
    """Selected by the host after checking hashes, levels and hold conditions."""
    number = verification.get('round')
    route = verification.get('route') or {}
    if (type(number) is not int or number < 1 or verification.get('levels') != {'L1': True, 'L2': False}
            or route.get('route') not in ('fix', 'debug_fix')):
        return None
    metrics = next(v.get('metrics', {}) for v in verification['verdicts'] if v['level'] == 'L2')
    if route.get('kind') == 'compile':
        event = candidate_compile_event(metrics, source)
        if not event:
            return None
        site = {k: event[k] for k in ('line', 'column', 'end_line', 'end_column')}
        result = dict(round=number, kind='compile', source_span=site)
        if 'reason' in event:
            result.update(operation=event['operation'], reason=event['reason'])
        rows = _cases(metrics, suite)
        if rows:
            result['cases'] = dict(Counter(row['verdict'] for row in rows.values()))
        return result
    if route.get('kind') != 'numeric':
        return None
    rows = _numeric(metrics, suite)
    if not rows:
        return None
    # Use the frozen inputs including dtype, shape, scalar arguments and seed.
    # A broadcast changes values, so only contrast strided and contiguous.
    groups, examples, controls = {}, {}, set()
    for c in suite.cases:
        if c.layout == 'contiguous' and rows[c.case_id]['verdict'] == 'passed':
            controls.add((c.pattern, digest(c.inputs.content_dict())))
    paired = 0
    for c in sorted(suite.cases, key=lambda c: c.case_id):
        row = rows[c.case_id]
        group = groups.setdefault(c.layout, dict(passed=0, failed=0))
        group[row['verdict']] += 1
        if row['verdict'] != 'failed':
            continue
        m = row['metrics']
        if c.layout == 'strided' and (c.pattern, digest(c.inputs.content_dict())) in controls:
            paired += 1
        if c.layout not in examples:
            example = dict(pattern=c.pattern, shapes=[list(t.shape) for t in c.inputs.tensors],
                           bad=m['bad_elements'], total=m['compared_elements'])
            index = m.get('first_bad_index')
            if type(index) is int and 0 <= index < example['total']:
                example['first_bad'] = index
            if type(c.inputs.scalars.get('causal')) is bool:
                example['causal'] = c.inputs.scalars['causal']
            examples[c.layout] = example
    result = dict(round=number, kind='numeric', by_layout=groups,
                  strided_failed_contiguous_passed=paired, examples=examples)
    before = _previous_rows(verification, previous, suite)
    if before:
        result['changes'] = dict(Counter(before[k]['verdict'] + '_to_' + v['verdict'] for k, v in rows.items()))
    return result
