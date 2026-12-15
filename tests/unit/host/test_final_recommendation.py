"""Final eligibility is not the same as a recommendation to stop optimizing."""
from operator_agent.execute import host_task_budget as hb


def performance(*, speedup=1.0, passed=True):
    return dict(l3_passed=passed, speedup_vs_baseline=speedup,
                performance_verdict=dict(passed=passed), objective=dict(speedup=speedup))


def test_ptx_dedup_requires_same_target_and_compile_fingerprint():
    fingerprint = dict(sha256='a'*64, target=dict(gpu_uuid='GPU-test', triton='3.8'))
    records = [
        dict(id=1, purpose='explore', source_hash='1'*64, ptx_fingerprint=fingerprint),
        dict(id=2, purpose='explore', source_hash='2'*64, ptx_fingerprint=fingerprint),
        dict(id=3, purpose='explore', source_hash='3'*64,
             ptx_fingerprint=dict(fingerprint, target=dict(gpu_uuid='GPU-other', triton='3.8'))),
    ]
    duplicates = hb._ptx_duplicates(records)
    assert duplicates == [dict(record_id=2, duplicate_of=1, source_hash='2'*64,
                               prior_source_hash='1'*64, ptx_sha256='a'*64)]


def test_final_requires_eligibility_first():
    recommended, reason = hb._final_recommendation(
        can_reserve_final=False, remaining_exploration=4, target=1.5,
        best=None, candidates=[])
    assert recommended is False and reason == 'final_not_eligible'


def test_correctness_only_task_can_final_without_l3():
    recommended, reason = hb._final_recommendation(
        can_reserve_final=True, remaining_exploration=4, target=1.0,
        best=None, candidates=[])
    assert recommended is True and reason == 'correctness_only'


def test_unmeasured_performance_target_keeps_optimizing():
    recommended, reason = hb._final_recommendation(
        can_reserve_final=True, remaining_exploration=4, target=1.5,
        best=None, candidates=[])
    assert recommended is False and reason == 'performance_target_not_established'


def test_measured_target_recommends_final():
    best = dict(performance=performance(speedup=1.6))
    recommended, reason = hb._final_recommendation(
        can_reserve_final=True, remaining_exploration=4, target=1.5,
        best=best, candidates=[])
    assert recommended is True and reason == 'performance_target_met'


def test_two_consecutive_noise_band_results_recommend_final():
    best = dict(performance=performance(speedup=1.2, passed=False))
    candidates = [dict(comparison={}, reason='equal_or_inside_band'),
                  dict(comparison={}, reason='slower')]
    recommended, reason = hb._final_recommendation(
        can_reserve_final=True, remaining_exploration=2, target=1.5,
        best=best, candidates=candidates)
    assert recommended is True and reason == 'noise_band_converged'


def test_exhausted_budget_confirms_the_best_even_below_target():
    best = dict(performance=performance(speedup=1.2, passed=False))
    recommended, reason = hb._final_recommendation(
        can_reserve_final=True, remaining_exploration=0, target=1.5,
        best=best, candidates=[])
    assert recommended is True and reason == 'exploration_exhausted_confirm_best'


def test_every_reason_is_in_the_closed_vocabulary():
    """理由词表是闭合的：消费端会把它印进 A/B 表，多出一个词就是没人解释过的结论。"""
    seen = set()
    for arguments, expected in (
            (dict(can_reserve_final=False, remaining_exploration=4, target=1.5,
                  best=None, candidates=[]), 'final_not_eligible'),
            (dict(can_reserve_final=True, remaining_exploration=4, target=1.0,
                  best=None, candidates=[]), 'correctness_only'),
            (dict(can_reserve_final=True, remaining_exploration=4, target=1.5,
                  best=None, candidates=[]), 'performance_target_not_established'),
            (dict(can_reserve_final=True, remaining_exploration=4, target=1.5,
                  best=dict(performance=performance(speedup=1.6)), candidates=[]),
             'performance_target_met'),
            (dict(can_reserve_final=True, remaining_exploration=0, target=1.5,
                  best=dict(performance=performance(speedup=1.2, passed=False)), candidates=[]),
             'exploration_exhausted_confirm_best'),
            (dict(can_reserve_final=True, remaining_exploration=3, target=1.5,
                  best=dict(performance=performance(speedup=1.2, passed=False)), candidates=[]),
             'continue_exploration')):
        recommended, reason = hb._final_recommendation(**arguments)
        assert reason == expected, (reason, expected)
        seen.add(reason)
    assert seen <= set(hb.FINAL_RECOMMENDATION_REASONS)


def test_the_snapshot_carries_the_recommendation_and_ptx_dedup(tmp_path):
    """这两格必须真的出现在快照里 —— 消费端读不到时是 `null`，不是 KeyError。"""
    from operator_agent.app import hitl_tools as ht
    from operator_agent.core.contract import freeze_from_task
    run = tmp_path/'run'
    ht.prepare(dict(operator='relu', precision='fp32', request='relu', shapes=[[8, 8]],
                    min_speedup=0.1), run, host_budget=dict(max_verifications=3, wall_clock_s=60))
    snapshot = hb.HostTaskBudget(run, freeze_from_task(ht.build_task(dict(
        operator='relu', precision='fp32', request='relu', shapes=[[8, 8]],
        min_speedup=0.1))).hash).snapshot()
    assert 'final_recommended' in snapshot and isinstance(snapshot['final_recommended'], bool)
    assert snapshot['final_recommendation_reason'] in hb.FINAL_RECOMMENDATION_REASONS
    assert 'ptx_duplicates' in snapshot and isinstance(snapshot['ptx_duplicates'], list)
