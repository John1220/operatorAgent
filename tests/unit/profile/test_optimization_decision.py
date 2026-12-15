import pytest

from operator_agent.generate.optimize_diagnoser import optimization_decision


def decision(status='diagnosed', profiles=(), quota=None, link=None, **limits):
    budget = dict(remaining_s=300, remaining_exploration=2)
    budget.update(limits)
    return optimization_decision(dict(status=status), budget,
                                 dict(in_flight=0, remaining=2, nsys_remaining=1) | (quota or {}),
                                 profiles, link)


def decision_with_parent(status='diagnosed', profiles=(), quota=None, link=None,
                         parent_on_disk=False, **limits):
    budget = dict(remaining_s=300, remaining_exploration=2)
    budget.update(limits)
    return optimization_decision(dict(status=status), budget,
                                 dict(in_flight=0, remaining=2, nsys_remaining=1) | (quota or {}),
                                 profiles, link, parent_on_disk=parent_on_disk)


@pytest.mark.parametrize('status,limits,action', [
    ('diagnosed', dict(terminal=True), 'stop'),
    ('diagnosed', dict(remaining_exploration=0), 'final_selection'),
    ('diagnosed', dict(unfinished=1), 'wait'),
    ('hold_for_measurement', {}, 'remeasure'),
    ('hold_for_measurement', dict(remaining_exploration=0), 'review'),
    ('stop_at_ceiling', {}, 'final_selection'),
    ('correctness_first', {}, 'repair'),
    ('insufficient_evidence', {}, 'review'),
])
def test_measurement_and_budget_first(status, limits, action):
    result = decision(status, **limits)
    assert result['action'] == action
    assert 'optional_capture' not in result


def test_distinct_profile_quotas_and_reuse():
    assert decision(quota=dict(in_flight=1))['action'] == 'wait'
    assert decision(remaining_s=59)['optional_capture'] == []
    assert decision(profiles=[{}, dict(kind='nsys')])['optional_capture'] == []
    assert decision(quota=dict(remaining=0, nsys_remaining=0))['optional_capture'] == []
    ncu, = decision(profiles=[dict(kind='nsys')], quota=dict(remaining=1))['optional_capture']
    assert ncu['kind'] == 'ncu' and not ncu['pair_available']


def test_open_counter_link_comes_before_any_new_experiment():
    link = dict(experiment_id='e', child_round=2, parent_profile_id=1, child_profile_id=None,
                captures_needed=1, capture_steps=[dict(call='operator_profile',
                                                       verification_round=2, role='child')])
    result = decision(link=link, quota=dict(remaining=1))
    assert result['action'] == 'verify_counter_hypothesis'
    assert result['link']['parent_profile_id'] == 1
    assert result['steps'][0]['call'] == 'operator_profile'
    assert result['steps'][-1]['phase'] == 'profile_compare'


def test_open_counter_link_survives_an_exhausted_exploration_budget():
    """The counter check must close before the final selection, not after it."""
    link = dict(experiment_id='e', child_round=2, parent_profile_id=1, child_profile_id=None,
                captures_needed=1, capture_steps=[])
    result = decision(link=link, remaining_exploration=0, quota=dict(remaining=1))
    assert result['action'] == 'verify_counter_hypothesis'


def test_unaffordable_counter_link_is_reported_as_untested():
    link = dict(experiment_id='e', child_round=2, parent_profile_id=None, child_profile_id=None,
                captures_needed=2, capture_steps=[])
    result = decision(link=link, quota=dict(remaining=1))
    assert result['action'] == 'review' and result['reason'] == 'capture_budget_short'
    assert 'untested' in result['rule']


def test_capture_requirement_is_counted_not_guessed():
    """A parent already on disk leaves exactly one capture to spend."""
    ncu, = [item for item in decision(profiles=())['optional_capture']
            if item['kind'] == 'ncu']
    assert ncu['captures_needed'] == 2 and ncu['pair_available']
    ncu, = [item for item in decision(profiles=(), quota=dict(remaining=1))['optional_capture']
            if item['kind'] == 'ncu']
    assert ncu['captures_needed'] == 2 and not ncu['pair_available']


def test_parent_already_on_disk_costs_one_capture_not_two():
    """Same source profiled in an earlier round: the parent is paid for, the child is not."""
    ncu, = [item for item in decision_with_parent(profiles=(), quota=dict(remaining=1),
                                                  parent_on_disk=True)['optional_capture']
            if item['kind'] == 'ncu']
    assert ncu['captures_needed'] == 1 and ncu['pair_available']
    ncu, = [item for item in decision_with_parent(profiles=(), quota=dict(remaining=2),
                                                  parent_on_disk=True)['optional_capture']
            if item['kind'] == 'ncu']
    assert ncu['captures_needed'] == 1 and ncu['pair_available']


def test_autonomous_summary_does_not_grant_missing_counter_credit(tmp_path):
    import hashlib
    import json
    from benchmarks.delivery.autonomous_prompt import experiment_summary

    def save(number, raw):
        directory = tmp_path/f'verify-{number}'
        directory.mkdir()
        digest = hashlib.sha256(raw).hexdigest()
        result = json.dumps(dict(source_hash=digest, levels=dict(L2=True))).encode()
        (directory/'candidate.py').write_bytes(raw)
        (directory/'result.json').write_bytes(result)
        (directory/'complete.json').write_text(json.dumps(dict(
            evidence_complete=True, files_sha256={'candidate.py': digest,
                                                 'result.json': hashlib.sha256(result).hexdigest()})))
        return digest

    seed, child = save(1, b'a'), save(2, b'b')
    final = dict(round=3, source_hash=save(3, b'a'))
    (tmp_path/'experiments').mkdir()
    (tmp_path/'experiments/e.json').write_text(json.dumps(dict(
        status='verified', id='e', parent_verification_round=1, child_verification_round=2,
        parent_source_hash=seed, child_source_hash=child, l3_comparison={})))
    summary = experiment_summary(tmp_path, final)
    assert summary['seed_retained']
    assert summary['trials'][0]['counter_check'] == 'not_observed'
    (tmp_path/'verify-2'/'candidate.py').write_bytes(b'changed')
    with pytest.raises(ValueError, match='drift'):
        experiment_summary(tmp_path, final)


def test_feedback_does_not_equate_regression_with_disproved_prediction():
    from operator_agent.generate.optimize_diagnoser import experiment_feedback
    experiment = dict(id='e', child_verification_round=2,
                      metric_prediction=dict(metric='warps_pct', direction='increase'),
                      l3_comparison=dict(parent_comparable=True, parent_delta_pct=-1))
    result = experiment_feedback(experiment)
    assert result['counter_check'] == 'not_observed'
    assert result['parent_delta_pct'] == -1
    assert 'profile_compare' in result['next_step']
    experiment['l3_comparison']['parent_comparable'] = False
    assert 'parent_delta_pct' not in experiment_feedback(experiment)


@pytest.mark.parametrize('status,outcome,expected', [
    ('supported', 'same', 'no gain'),
    ('supported', 'slower', 'no gain'),
    ('supported', 'faster', None),
    ('contradicted', 'faster', 'opposite direction'),
    ('contradicted', 'same', 'opposite direction'),
    ('contradicted', 'inconclusive', None),
    ('supported', 'inconclusive', None),
    ('insufficient_evidence', 'same', None),
])
def test_counter_revision_preserves_independent_l3(status, outcome, expected):
    from operator_agent.generate.optimize_diagnoser import counter_revision

    record = dict(id='e', parent_source_hash='a', child_source_hash='b',
                  parent_verification_round=1, child_verification_round=2)
    counters = dict(hypothesis=status, comparable=True,
                    prediction=dict(metric='warps_pct', direction='increase'),
                    delta=dict(warps_pct=dict(before=5, after=3 if status == 'contradicted' else 8)))
    report = dict(counters=counters, l3=dict(outcome=outcome, latency_reduction_pct=0))
    assert counter_revision([(record, report)], 'unrelated') is None
    result = counter_revision([(record, report)], 'b')
    if expected:
        assert expected in result['rule']
        assert result['l3'] == outcome
    else:
        assert result is None
    counters['comparable'] = False
    assert counter_revision([(record, report)], 'a') is None


def test_shared_memory_budget_is_a_per_block_necessary_condition():
    from operator_agent.generate.optimize_diagnoser import hardware_diagnosis

    row = dict(occupancy_limit_blocks_per_sm=2, shared_memory_bytes_per_block=99328.)
    budget = hardware_diagnosis([row], shared_mem_per_sm_kb=228)['shared_memory_budget']
    assert budget['max_bytes_per_block'] == 114 * 1024
    assert budget['additional_bytes_per_block'] == 17 * 1024
    assert 'shared_memory_budget' not in hardware_diagnosis([row])
    for invalid in (dict(occupancy_limit_blocks_per_sm=0),
                    dict(shared_memory_bytes_per_block=132 * 1024),
                    dict(shared_memory_bytes_per_block=float('nan'))):
        result = hardware_diagnosis([row | invalid], shared_mem_per_sm_kb=228)
        assert 'shared_memory_budget' not in result
