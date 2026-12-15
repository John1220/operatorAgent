"""实验对照：**为什么选这次实验**要能从 run 目录里查回来。

2026-12-05 的 `git reset --hard` 事故里连同实现一起丢了，2026-12-07 按原用例恢复。
它钉的是三件事：父代按**精确轮次**取（同一份源码可以被验多次）、基线取**子代之前**的
最好、以及两次读数**可比**才给 delta（换了卡/计时身份就不可比）。

现状（v0.9）：恢复后由 `host_workflow._experiment_history` / `_record_experiment_verification`
承担；`operator_context(change_description=...)` 写计划，`operator_verify(experiment_id=...)`
写结果。
"""
import json

from operator_agent.app import host_workflow as hw
from operator_agent.core.run_contract import code_hash


PARENT = 'def kernel(X):\n    return X\n'
CHILD = 'def kernel(X):\n    return X + 0\n'


def performance(median, started):
    return dict(median_time_ms=median, measurement_validity='valid',
                measurement_can_persist=True, selected_gpu=3, gpu_uuid='GPU-test',
                timing_identity_hash='tid', timing_protocol='protocol', timing_channel='channel',
                torch_version='torch', triton_version='triton', cuda_version='cuda',
                l2_flush_bytes=1, pair_repeat=1, sm_clock_mhz_before=1980.0,
                sm_clock_mhz_after=1980.0, started_at=started, completed_at=started + 1,
                benchmark_contaminated=False, measurement_intruder_suspected=False,
                l3_passed=True, speedup_vs_baseline=1.0)


def test_experiment_uses_exact_parent_round_and_pre_child_best(tmp_path):
    run = tmp_path/'task'
    (run/'verify-2').mkdir(parents=True)
    (run/'verify-2'/'candidate.py').write_text(PARENT)
    (run/'contract.json').write_text(json.dumps(dict(contract=dict())))
    experiment_id = 'a'*32
    planned = dict(schema=hw.EXPERIMENT_SCHEMA, id=experiment_id, status='planned',
                   parent_source_hash=code_hash(PARENT), parent_verification_round=2)
    hw._write_experiment_event(run, experiment_id, '', planned)
    parent_hash = code_hash(PARENT)
    records = [
        dict(id=1, source_hash=parent_hash, purpose='explore', status='completed',
             full_l2_passed=True, finished_after_deadline=False,
             evidence=str(run/'verify-1'/'result.json')),
        dict(id=2, source_hash=parent_hash, purpose='explore', status='completed',
             full_l2_passed=True, finished_after_deadline=False,
             evidence=str(run/'verify-2'/'result.json'), performance=performance(1.0, 100)),
        dict(id=3, source_hash=code_hash(CHILD), purpose='explore', status='completed',
             full_l2_passed=True, finished_after_deadline=False,
             evidence=str(run/'verify-3'/'result.json'), performance=performance(0.5, 200)),
    ]
    result = dict(round=3, evidence=records[2]['evidence'], ok=True, passed=True,
                  levels={'L3': True}, verdicts=[dict(level='L3', passed=True)],
                  host_task=dict(records=records,
                                 best_candidate=dict(source_hash=code_hash(CHILD),
                                                     performance=records[2]['performance'])))
    hw._record_experiment_verification(run, experiment_id, CHILD, result)
    comparison = hw._experiment_history(run)[0]['l3_comparison']
    assert comparison['parent_verification_round'] == 2
    assert comparison['best_verification_round'] == 2
    assert comparison['child_verification_round'] == 3
    assert comparison['parent_comparable'] is True and comparison['best_comparable'] is True
    assert comparison['parent_delta_pct'] == 50.0
    assert comparison['best_delta_pct'] == 50.0
    assert comparison['is_current_best'] is True
