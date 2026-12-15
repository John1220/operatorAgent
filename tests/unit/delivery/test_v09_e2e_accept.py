"""验收脚本的封账顺序：**断言不成立就不许写封账事件**（评审 2026-12-08 的 P1）。

复现过的问题：脚本先写 `task_closed` 再查断言，于是 `insufficient_evidence` 这类
「不该封账」的结果也会把账本关掉 —— 之后即使重测得到 `keep_reference` 也写不进决定。
封账是「这条流走完了」的断言，前提不成立就不许写。
"""
import hashlib
import json

import pytest

from benchmarks.delivery import v09_e2e_accept as script
from operator_agent.app import framework_accept as tool
from operator_agent.app import hitl_tools as ht
from operator_agent.core import task_journal

DECL = dict(operator='softmax', precision='fp32', request='softmax fp32',
            shapes=[[8, 5]], min_speedup=0.1)
SPEC = dict(adapter='operator_agent.framework.adapters.softmax_head:make',
            baseline='torch.nn.functional.softmax', warmup=5, repeat=30,
            min_forward_gain_pct=1)
NUMPY_SOFTMAX = ("import numpy as np\n"
                 "def kernel(X):\n"
                 "    e = np.exp(X - X.max(axis=-1, keepdims=True))\n"
                 "    return e / e.sum(axis=-1, keepdims=True)\n")


def _inputs(tmp_path):
    path = tmp_path / 'inputs.json'
    path.write_text(json.dumps(dict(model=dict(device='cpu', embed_dim=8, classes=5, seed=3),
                                    batches=[dict(x=[[0.25] * 8, [-0.4] * 8])])),
                    encoding='utf-8')
    return path


def _receipt(source, inputs, decision):
    return dict(
        schema='operator-v09-framework-decision-v1',
        candidate_source=source.as_dict(),
        candidate=dict(inputs_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest(),
                       call_site=dict(reached=True, candidate_calls=7)),
        decision=dict(decision=decision, reasons=[]),
        next_action=dict(action='retest' if decision == 'insufficient_evidence' else 'optimize'),
        measurement={},
        reference=dict(adapter=dict(identity=dict(candidate_kernel=SPEC['baseline']))))


def _chain(tmp_path, monkeypatch, decision):
    """跑到「框架验收已入账」为止，并把每一步回包落成脚本 readback 阶段要读的 steps。"""
    from operator_agent.framework import from_run as driver
    run = tmp_path / 'run'
    prepared = ht.prepare(dict(DECL, framework_accept=SPEC), run,
                          host_budget=dict(max_verifications=3, wall_clock_s=120))
    verified = ht.verify(run, NUMPY_SOFTMAX, backend='mock', stop_after='L2')
    final = ht.verify(run, NUMPY_SOFTMAX, backend='mock', verification_purpose='final')
    inputs = _inputs(tmp_path)
    source = driver.load_candidate(run, final['round'])   # 桩装上之前先取真证据
    receipt = _receipt(source, inputs, decision)
    monkeypatch.setattr(driver, 'load_candidate', lambda run_dir, round_number: object())
    monkeypatch.setattr(driver, 'run_from_source', lambda *args, **kwargs: receipt)
    tool.accept(run, final['round'], inputs, adapter=SPEC['adapter'], warmup=SPEC['warmup'],
                repeat=SPEC['repeat'], min_forward_gain_pct=SPEC['min_forward_gain_pct'])
    steps = run.parent / 'steps'
    steps.mkdir(exist_ok=True)
    for step, name, body in (('prepare', 'operator_prepare', prepared),
                             ('verify', 'operator_verify', verified),
                             ('final', 'operator_verify', final),
                             ('accept', 'operator_framework_accept', receipt)):
        (steps / f'{script.STEP[step]}-{name}.json').write_text(
            json.dumps(dict(name=name, arguments={}, reply=body), ensure_ascii=False),
            encoding='utf-8')
    candidate = tmp_path / 'candidate.py'
    candidate.write_text(NUMPY_SOFTMAX, encoding='utf-8')
    return run, inputs, candidate, source


def _argv(run, inputs, candidate):
    return ['--run-dir', str(run), '--candidate', str(candidate), '--inputs', str(inputs),
            '--phase', 'readback']


def test_a_failing_assertion_does_not_seal_the_task(tmp_path, monkeypatch):
    monkeypatch.setenv('OPERATOR_AGENT_WORKFLOW', 'host')
    run, inputs, candidate, source = _chain(tmp_path, monkeypatch, 'insufficient_evidence')

    assert script.main(_argv(run, inputs, candidate)) == 1
    assert task_journal.fold(task_journal.read_events(run))['task']['phase'] != 'closed', \
        '断言不成立却把账本关了 —— 之后重测也写不进决定'

    # 之后重测得到 keep_reference 仍能入账（账本还开着）。
    from operator_agent.framework import from_run as driver
    monkeypatch.setattr(driver, 'run_from_source',
                        lambda *args, **kwargs: _receipt(source, inputs, 'keep_reference'))
    tool.accept(run, 2, inputs, adapter=SPEC['adapter'], warmup=SPEC['warmup'],
                repeat=SPEC['repeat'], min_forward_gain_pct=SPEC['min_forward_gain_pct'])
    decision = task_journal.latest_framework_decision(run)
    assert decision['decision'] == 'keep_reference'


def test_passing_assertions_seal_and_the_readback_survives(tmp_path, monkeypatch):
    monkeypatch.setenv('OPERATOR_AGENT_WORKFLOW', 'host')
    run, inputs, candidate, _ = _chain(tmp_path, monkeypatch, 'keep_reference')

    assert script.main(_argv(run, inputs, candidate)) == 0
    closed = [event for event in task_journal.read_events(run) if event['kind'] == 'task_closed']
    assert closed and closed[-1]['framework_bound'] is True
    assert closed[-1]['framework_decision'] == 'keep_reference'
    # 封账之后再读回：结论不许被封账弄丢。
    from operator_agent.app import host_workflow
    resumed = host_workflow.resume(run, backend='mock')
    assert resumed['framework_decision']['decision'] == 'keep_reference'
    assert resumed['host_task']['terminal'] is True
