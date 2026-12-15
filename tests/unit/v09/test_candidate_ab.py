import pytest

from benchmarks.drivers import v09_candidate_ab as ab
from operator_agent.app import hitl_tools as ht


DECL = dict(operator='relu', request='relu fp32', shapes=[[4, 8]], precision='fp32')
CODE = 'import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0)\n'


def make_run(tmp_path, name, count, *, limit=4):
    run = tmp_path/name
    ht.prepare(DECL, run, host_budget=dict(max_verifications=limit, wall_clock_s=600))
    for index in range(count):
        ht.verify(run, CODE + f'\n# candidate {index}\n', backend='fake', stop_after='L2')
    return run


def test_same_budget_ab_reports_cost_but_requires_gain_evidence(tmp_path):
    single = make_run(tmp_path, 'single', 1)
    dual = make_run(tmp_path, 'dual', 2)
    result = ab.compare(single, dual)
    assert result['ok'] is True and result['same_budget'] is True
    assert result['comparable_for_gain'] is False
    assert 'strategies_not_declared' in result['reasons']
    assert result['delta']['correct_candidates'] == 1
    assert result['single']['gpu_seconds'] is None
    assert result['dual']['verification_dispatches'] == 2


def test_ab_marks_different_budget_as_not_comparable(tmp_path):
    single = make_run(tmp_path, 'single', 1, limit=4)
    dual = make_run(tmp_path, 'dual', 2, limit=6)
    result = ab.compare(single, dual)
    assert result['ok'] is True and result['same_budget'] is False
    assert result['comparable_for_gain'] is False
    assert 'budget_mismatch' in result['reasons']


def test_same_run_cannot_be_both_arms(tmp_path):
    run = make_run(tmp_path, 'single', 1)
    result = ab.compare(run, run, single_strategy='single', dual_strategy='dual')
    assert result['comparable_for_gain'] is False
    assert 'same_run' in result['reasons']


def test_correct_candidates_are_deduplicated_by_source(tmp_path):
    run = make_run(tmp_path, 'single', 0)
    ht.verify(run, CODE, backend='fake', stop_after='L2')
    ht.verify(run, CODE, backend='fake', stop_after='L2')
    summary = ab.summarize(run)
    assert summary['correct_candidates'] == 1
    assert summary['correct_measurements'] == 2
    assert summary['duplicate_measurements'] == 1


def test_comparable_gain_requires_matching_identity_and_strategies(monkeypatch):
    def summary(run_dir, *, strategy):
        return dict(task_id=strategy, run_dir=f'/run/{strategy}', contract_hash='c'*64,
                    limits={'max_verifications': 4}, seed_source_hash='s'*64,
                    model_identities=[dict(provider='p', model='m')],
                    hardware_identities=[dict(gpu_uuid='GPU-test')],
                    verification_dispatches=1, final_pass_rate=1.0 if strategy == 'dual' else 0.0,
                    correct_candidates=1, eligible_candidates=1,
                    verification_wall_s=1.0, profile_wall_s=0.0,
                    model_output_tokens=10)
    monkeypatch.setattr(ab, 'summarize', summary)
    result = ab.compare('/single', '/dual', single_strategy='single', dual_strategy='dual')
    assert result['comparable_for_gain'] is True
    assert result['primary_metric'] == 'independent_final_pass_task_rate'
    assert result['delta']['final_pass_rate'] == 1.0


def test_a_run_without_the_recommendation_reports_null_not_an_error(tmp_path, monkeypatch):
    """「没这一格」= 未确立（null），不是「判过、结论是不推荐」，也不是 KeyError。

    老 run 目录与 legacy 任务没有 host 账时就是这个形状；把它报成异常，会让一次
    可解释的未确立看起来像程序坏了。
    """
    from operator_agent.execute.host_task_budget import HostTaskBudget
    run = make_run(tmp_path, 'single', 1)
    original = HostTaskBudget.snapshot

    def without_the_field(self):
        snapshot = original(self)
        snapshot.pop('final_recommended', None)
        snapshot.pop('final_recommendation_reason', None)
        return snapshot

    monkeypatch.setattr(HostTaskBudget, 'snapshot', without_the_field)
    summary = ab.summarize(run)
    assert summary['final_recommended'] is None
    assert summary['final_recommendation_reason'] is None


def test_the_recommendation_is_carried_when_the_ledger_has_it(tmp_path):
    """`DECL` 是 `min_speedup=1.0` 的纯正确性任务 ⇒ 预算账推荐现在就可以花终评额度。

    这条同时钉住「推荐」的语义：它说的是「值不值得花掉预留的那一次终评」，
    不是「这个候选好不好」。
    """
    run = make_run(tmp_path, 'single', 1)
    summary = ab.summarize(run)
    assert summary['final_recommended'] is True
    assert summary['final_recommendation_reason'] == 'correctness_only'
