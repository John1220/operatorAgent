import pytest

from benchmarks.experiments.v016.variants import variants
from operator_agent.execute.host_task_budget import HostTaskLimits, _final_recommendation
from operator_agent.generate.optimize_diagnoser import diagnose_optimization, optimization_decision


def test_one_change_from_parent():
    from benchmarks.kernelbench.run import ROOT
    base = (ROOT/'docs/v016/p35_candidate.py').read_text()
    stages, tile = dict(variants()).values()
    assert stages.replace('num_stages=3', 'num_stages=2') == base
    assert tile.replace('BLOCK_N = 64', 'BLOCK_N = 128') == base


def test_trial_budget_is_explicit_and_bounded():
    assert 'attention_experiments' not in HostTaskLimits().as_dict()
    for count in (2, 6):
        with pytest.raises(ValueError):
            HostTaskLimits(attention_experiments=True, max_verifications=count)
    limits = HostTaskLimits(attention_experiments=True, max_verifications=4)
    assert HostTaskLimits.from_dict(limits.as_dict()) == limits
    kwargs = dict(can_reserve_final=True, remaining_exploration=2, target=1.0,
                  best=dict(performance=dict(l3_passed=False)), candidates=[])
    assert _final_recommendation(**kwargs) == (True, 'correctness_only')
    assert not _final_recommendation(**kwargs, attention_experiments=True)[0]
    kwargs['best']['performance']['l3_passed'] = True
    assert _final_recommendation(**kwargs, attention_experiments=True)[0]


def test_attention_deferral_does_not_override_measurement_or_budget():
    perf = dict(level='L3', speedup_vs_baseline=0.9162, measurement_can_gate=True,
                measurement_validity='degraded', reference_ceiling_reached=True,
                binding_attainment_pct=91.6, roofline=dict(reference_lower_bound=True,
                compute_used='fp16_tensor_core', bound_type='compute'))
    feedback = dict(levels=dict(L2=True, L3=False), performance=perf, eligibility=dict(can_tune=True),
                    evidence_implementation_stable=True, hold_reasons=[])
    assert diagnose_optimization(feedback)['status'] == 'stop_at_ceiling'
    d = diagnose_optimization(feedback, attention_target=1.)
    assert d['status'] == 'diagnosed' and d['deferred_stop']['speedup'] == 0.9162
    assert optimization_decision(d, dict(remaining_exploration=0), dict(in_flight=False), [])['action'] == 'final_selection'
    for changed in (dict(eligibility=dict(can_tune=False)), dict(hold_reasons=['drift']),
                    dict(evidence_implementation_stable=False), dict(levels=dict(L2=True, L3=True))):
        assert diagnose_optimization(dict(feedback, **changed), attention_target=1.)['status'] == 'stop_at_ceiling'
    perf['measurement_can_gate'] = False
    assert diagnose_optimization(feedback, attention_target=1.)['status'] == 'hold_for_measurement'


def test_factor_pairs_report_latency_reduction_and_refuse_drift():
    from benchmarks.experiments.v016.factor_report import paired

    rows = [dict(order='BAAB' if i % 2 else 'ABBA',
                 us=[3, 4, 4, 3] if i % 2 else [4, 3, 3, 4],
                 base_us=4, candidate_us=3, ratio=4/3) for i in range(20)]
    assert paired(rows)['saved_pct'] == 25
    rows[-1]['ratio'] = 1
    with pytest.raises(ValueError, match='Changed measurement'):
        paired(rows)
    with pytest.raises(ValueError, match='Incomplete'):
        paired(rows[:-1])
