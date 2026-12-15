"""框架结论 → 下一步：五态路由，且「没得判」不许冒充「没问题」。

这一层只做准入：这条观测支持哪个动作、为什么不支持别的。假设与代码改动留给 DSH。
所以这里钉的是**不许乱动**：测量无效不进 fix、证据不足不进 deliver、认不出的结论不猜。
"""
import pytest

from benchmarks.drivers.framework import v09_next_action as route

REF = dict(ok=True, forward_ms=dict(p50=10.0), kernel_ms=dict(p50=1.0))
CAND = dict(ok=True, forward_ms=dict(p50=9.0), kernel_ms=dict(p50=0.8),
            call_site=dict(reached=True),
            quality=[dict(passed=True, bad_elements=0, candidate_nonfinite=0)],
            kernel_quality=[dict(passed=True, bad_elements=0)], fallback=dict(passed=True))


def receipt(**decision):
    base = dict(decision=dict(decision='keep_reference',
                              reasons=['no_forward_gain'],
                              forward_gain_pct=0.4,
                              candidate_forward_p50_ms=9.96,
                              reference_forward_p50_ms=10.0,
                              candidate_kernel_p50_ms=0.8,
                              reference_kernel_p50_ms=1.0))
    base['decision'].update(decision)
    base.update(candidate=CAND, reference=REF)
    return base


def test_an_adopted_candidate_goes_to_delivery():
    result = route.next_action(receipt(decision='adopt_candidate', reasons=[]))
    assert result['action'] == 'deliver'


def test_a_candidate_without_layer_gain_asks_the_host_for_a_hypothesis():
    """kernel 更快、整层没变 —— 这是 optimize，不是 fix：源码没错，是改的方向不对。"""
    result = route.next_action(receipt())
    assert result['action'] == 'optimize'
    assert result['requires_host_hypothesis'] is True
    assert result['trigger']['candidate_forward_p50_ms'] == 9.96


def test_a_broken_candidate_goes_to_fix_with_the_triggering_observation():
    broken = dict(CAND, ok=False, quality=[dict(passed=False, bad_elements=37,
                                                candidate_nonfinite=0, max_abs_error=0.4)])
    result = route.next_action(dict(receipt(decision='keep_reference', reasons=['layer_quality']),
                                    candidate=broken))
    assert result['action'] == 'fix'
    assert result['trigger']['worst_quality']['bad_elements'] == 37


def test_a_nan_candidate_is_reported_as_nonfinite_not_as_a_bad_element_count():
    nan = dict(CAND, ok=False, quality=[dict(passed=False, candidate_nonfinite=5, bad_elements=0)])
    result = route.next_action(dict(receipt(decision='keep_reference', reasons=['layer_quality']),
                                    candidate=nan))
    assert result['trigger']['worst_quality']['candidate_nonfinite'] == 5


def test_an_unreached_candidate_points_at_the_adapter_not_the_kernel():
    """「候选没进调用点」时改核是白改 —— fix_target 要指向适配器。"""
    nowhere = dict(CAND, call_site=dict(reached=False))
    result = route.next_action(dict(receipt(decision='insufficient_evidence',
                                            reasons=['candidate_not_reached']),
                                    candidate=nowhere))
    assert result['action'] == 'fix'
    assert result['fix_target'] == 'adapter'


def test_unusable_evidence_goes_to_retest_and_never_to_fix():
    result = route.next_action(dict(receipt(decision='insufficient_evidence',
                                            reasons=['reference_receipt_missing']),
                                    reference=None))
    assert result['action'] == 'retest'
    assert 'shared_device_contamination' in result['device_triggers_not_established']


def test_insufficient_evidence_is_never_mapped_to_delivery():
    for reasons in (['reference_receipt_missing'], ['reference_forward_invalid']):
        result = route.next_action(receipt(decision='insufficient_evidence', reasons=reasons))
        assert result['action'] != 'deliver'


def test_an_exhausted_budget_stops_instead_of_asking_for_more():
    result = route.next_action(dict(receipt(decision='insufficient_evidence',
                                            reasons=['reference_receipt_missing']),
                                    budget=dict(expired=True, remaining_verifications=0)))
    assert result['action'] == 'stop'
    assert result['budget']['exhausted'] is True


def test_no_budget_snapshot_means_unknown_not_zero():
    result = route.next_action(receipt())
    assert result['budget'] == dict(reported=False, exhausted=None)


def test_an_unknown_verdict_is_not_guessed_into_an_action():
    result = route.next_action(dict(receipt(decision='looks_good_ish', reasons=[])))
    assert result['action'] == 'stop'
    assert '认不出' in result['detail']


def test_every_action_is_in_the_closed_vocabulary():
    for verdict, reasons in (('adopt_candidate', []), ('keep_reference', ['no_forward_gain']),
                             ('keep_reference', ['layer_quality']),
                             ('insufficient_evidence', ['reference_receipt_missing']),
                             ('insufficient_evidence', ['candidate_not_reached'])):
        result = route.next_action(receipt(decision=verdict, reasons=reasons))
        assert result['action'] in route.ACTIONS


def test_a_regression_asks_for_a_hypothesis_that_explains_the_slowness():
    """倒退不是「没收益」：措辞与动作都要指向「解释慢在哪里或放弃」。"""
    result = route.next_action(receipt(decision='keep_reference', reasons=['forward_regression'],
                                       forward_gain_pct=-51.6))
    assert result['action'] == 'optimize'
    assert result['requires_host_hypothesis'] is True
    assert '变慢' in result['detail']
