import pytest

from benchmarks.delivery.counter_audit import measure


def _audit(roles, fault=None):
    steps = [dict(role=role, verification_round=number, metric_group='extended', case_index=1)
             for role, number in [('parent', 1), ('child', 2)] if role in roles]
    link = dict(experiment_id='exp', captures_needed=len(steps), child_round=2, capture_steps=steps,
                parent_profile_id=None if 'parent' in roles else 1,
                child_profile_id=None if 'child' in roles else 2)
    decision = dict(action='verify_counter_hypothesis', link=link)
    pairs = dict(exp=dict(parent=dict(profile_id=1, verification_round=1),
                          child=dict(profile_id=2, verification_round=2)))
    calls = [dict(tool='operator_profile', args=dict(step), profile_id=step['verification_round'], start=3+i*2, end=4+i*2, ok=True)
             for i, step in enumerate(steps)]
    compare = dict(tool='operator_context', start=7, end=8, ok=True,
                   args=dict(phase='profile_compare', experiment_id='exp',
                             parent_profile_id=1, profile_id=2, verification_round=2))
    if fault == 'capture_failed':
        calls[0]['ok'] = False
    elif fault == 'wrong_capture':
        calls[0]['profile_id'] = 9
    elif fault == 'late':
        calls[0]['end'] = 9
    elif fault == 'compare_failed':
        compare['ok'] = False
    elif fault == 'wrong_pair':
        compare['args']['profile_id'] = 3
    elif fault == 'unreadable':
        pairs = {}
    elif fault:
        calls[0]['args'].update(fault)
    return measure(calls + [compare], [(1, decision), (2, decision)], pairs)


@pytest.mark.parametrize('roles', [[], ['parent'], ['child'], ['parent', 'child']])
def test_only_missing_captures_are_required_once(roles):
    report = _audit(roles)
    assert report['opportunities'] == report['followed'] == 1


@pytest.mark.parametrize('fault', ['capture_failed', 'wrong_capture', 'late', 'compare_failed', 'wrong_pair',
                                   'unreadable', dict(kind='nsys'), dict(metric_group='basic'),
                                   dict(case_index=0), dict(verification_round=2)])
def test_failed_or_unrelated_capture_does_not_count(fault):
    assert _audit(['parent'], fault)['followed'] == 0


@pytest.mark.parametrize('fault', [None, 'failed', 'overlap', 'drift', 'unverified', 'no_citation'])
def test_revision_requires_prior_context_and_a_verified_followup(fault):
    from benchmarks.delivery.counter_audit import revision_trace

    revision = dict(experiment_id='previous', metric='dram_read_bytes', l3='same')
    hypothesis = 'test occupancy' if fault == 'no_citation' else 'previous led to occupancy test'
    prediction = dict(metric='warps_pct', direction='increase')
    offer = (dict(start=1, end=2), dict(id='view'), dict(revision=revision))
    plan = (dict(start=2 if fault == 'overlap' else 3, end=4,
                 args=dict(hypothesis=hypothesis, metric_prediction=prediction)),
            dict(id='next', bottleneck_hypothesis=hypothesis, metric_prediction=prediction),
            dict(revision=revision))
    calls = [dict(tool='operator_verify', start=5, ok=fault != 'failed',
                  args=dict(experiment_id='next'))]
    verified = {} if fault == 'unverified' else {'next': 3}
    reviews = {} if fault == 'drift' else {'previous': revision}
    trace = revision_trace([offer, plan], calls, verified, reviews)
    if fault == 'drift':
        assert not trace
    elif fault in ('failed', 'overlap', 'unverified'):
        assert 'next_experiment' not in trace[0]
    else:
        assert trace[0]['cited'] == (fault is None)
        assert trace[0]['next_metric'] == 'warps_pct'
        assert trace[0]['next_round'] == 3
    assert all('next_experiment' not in r for r in revision_trace([plan], calls, verified, reviews))
