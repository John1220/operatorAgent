"""上下文预算：八轮完整 L3 之后，MCP 上下文与 resume 仍然有界。

2026-12-05 事故里丢失，2026-12-07 按原用例恢复。它钉两件事：NCU 前后对照**形状不同
就不能相减**（差值有符号有量纲，看起来像结论，实际只是一次减法），以及上下文里带的是
**预算视图**而不是账本快照 —— `records` 每轮长一条，八轮就吃掉小半个窗口。

现状（v0.9）：`decide.profile_comparison.compare_profiles` / `_actual_source_change` /
`_context_budget` 承担；`CONTEXT_REPLY_LIMIT` 与 `_text_result(compact=True)` 用同一个上界。
"""
import json

import pytest

from operator_agent.app import hitl_tools as ht
from operator_agent.app import host_workflow as hw
from operator_agent.app import mcp_server as mcp
from operator_agent.core.run_contract import code_hash
from operator_agent.generate import host_context as hc


DECL = dict(operator='relu', request='relu fp32', shapes=[[4, 8]], precision='fp32')
CODE = 'import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0)\n'


def test_profile_comparison_rejects_different_shapes():
    from operator_agent.decide.profile_comparison import compare_profiles
    comparison = compare_profiles(dict(case=dict(digest='a')), dict(case=dict(digest='b')))
    assert comparison['comparable'] is False
    assert 'case_digest_mismatch' in comparison['reasons']
    assert 'gpu_uuid_missing' in comparison['reasons']
    assert comparison['delta'] is None


def test_actual_source_configuration_diff_is_derived_from_code():
    parent = 'BLOCK_SIZE_M = 32\nBLOCK_SIZE_K = 512\nnum_warps = 4\n'
    child = 'BLOCK_SIZE_M = 1\nBLOCK_SIZE_K = 1024\nnum_warps = 4\n'
    change = hw._actual_source_change(parent, child)
    assert change['configuration_changes'] == {
        'BLOCK_SIZE_K': dict(before='512', after='1024'),
        'BLOCK_SIZE_M': dict(before='32', after='1')}
    assert 'BLOCK_SIZE_K' in change['text_diff']


def test_eight_full_l3_rounds_keep_mcp_context_and_resume_bounded(tmp_path, monkeypatch):
    monkeypatch.setenv('OPERATOR_AGENT_WORKFLOW', 'host')
    run = tmp_path/'task'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=12, wall_clock_s=1200))
    source = CODE
    verified = ht.verify(run, source, backend='fake', stop_after='L3')
    experiment_ids = []
    for index in range(8):
        reply = mcp._call_tool('operator_context', dict(
            run_dir=str(run), phase='optimize', backend='fake',
            verification_round=verified['round'], hypothesis=f'hypothesis {index}',
            expected_metric_change='lower latency', change_description=f'change {index}'))
        result = json.loads(reply['content'][0]['text'])
        assert len(reply['content'][0]['text']) <= 48000
        experiment_ids.append(result['context']['optimization']['experiment']['id'])
        if index < 7:
            source += f'\n# child {index}\n'
            verified = ht.verify(run, source, backend='fake', stop_after='L3',
                                 experiment_id=experiment_ids[-1])
            resumed = mcp._call_tool('operator_resume', dict(
                run_dir=str(run), backend='fake'))
            resume_body = json.loads(resumed['content'][0]['text'])
            assert resume_body['ok'] is True
            assert len(resumed['content'][0]['text']) <= 48000
    final = mcp._call_tool('operator_context', dict(
        run_dir=str(run), phase='optimize', backend='fake',
        verification_round=verified['round']))
    history = json.loads(final['content'][0]['text'])['context']['optimization']['experiment_history']
    assert [row['id'] for row in history] == experiment_ids
    assert history[-1]['status'] == 'planned'
    assert history[-2]['child_source_hash'] == code_hash(source)
    assert set(history[-2]['independent_l3']) <= {
        'level', 'passed', 'message', 'median_time_ms', 'speedup_vs_baseline',
        'objective_speedup', 'measurement_validity', 'performance_verdict', 'evidence'}


def test_oversized_context_does_not_leave_an_invisible_plan(tmp_path, monkeypatch):
    run = tmp_path/'task'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=4, wall_clock_s=600))
    parent = ht.verify(run, CODE, backend='fake', stop_after='L2')
    monkeypatch.setattr(hc, 'build_host_context', lambda *args, **kwargs: dict(
        optimization=dict(payload='x'*60000)))
    with pytest.raises(ht.ToolError) as error:
        hw.context(run, phase='optimize', backend='fake',
                   verification_round=parent['round'], hypothesis='h',
                   expected_metric_change='e', change_description='c')
    assert error.value.code == 'context_too_large'
    assert not (run/'experiments').exists() or not list((run/'experiments').glob('*.json'))
