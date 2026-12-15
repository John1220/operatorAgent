"""顺延封账：契约声明了框架验收时，**终评完成不等于这条流结束**。

背景（2026-12-07 实况）：`terminal` 原本在 `final_complete` 就为真，宿主下一次请求就封账；
而设计里的链把框架验收排在终评**之后**。于是最后一步的决定能不能进账本，实际取决于
「它是不是和终评同一轮调用的」—— 断连、重启、轮次上限都会把它跨过去，跨过去之后
回执还在、账本里却没有，`latest_framework_decision` 读回 `None`。

这一组钉三件事：顺延发生了、它**不会**多开验证额度、决定入账后立刻回到终态。
"""
import hashlib
import json

import pytest

from operator_agent.app import hitl_tools as ht
from operator_agent.core import task_journal as j
from operator_agent.execute.host_task_budget import HostTaskBudget

DECL = dict(operator='softmax', precision='fp32', request='softmax fp32',
            shapes=[[8, 5]], min_speedup=0.1)
SPEC = dict(adapter='operator_agent.framework.adapters.softmax_head:make',
            baseline='torch.nn.functional.softmax', warmup=5, repeat=30,
            min_forward_gain_pct=1)
NUMPY_SOFTMAX = ("import numpy as np\n"
                 "def kernel(X):\n"
                 "    e = np.exp(X - X.max(axis=-1, keepdims=True))\n"
                 "    return e / e.sum(axis=-1, keepdims=True)\n")


def _finished_task(tmp_path, *, framework_accept=SPEC):
    run = tmp_path / 'run'
    declaration = dict(DECL, **({'framework_accept': framework_accept}
                                if framework_accept is not None else {}))
    ht.prepare(declaration, run, host_budget=dict(max_verifications=3, wall_clock_s=120))
    ht.verify(run, NUMPY_SOFTMAX, backend='mock', stop_after='L2')
    ht.verify(run, NUMPY_SOFTMAX, backend='mock', verification_purpose='final')
    return run


def _snapshot(run):
    contract_hash = json.loads((run / 'contract.json').read_text(encoding='utf-8'))['hash']
    return HostTaskBudget(run, contract_hash).snapshot()


def _contract_hash(run):
    return json.loads((run / 'contract.json').read_text(encoding='utf-8'))['hash']


def _final_source_hash(run):
    return (HostTaskBudget(run, _contract_hash(run))
            .snapshot()['final_verification'] or {}).get('source_hash')


def _journal_framework_decision(run, decision='keep_reference', *, source_hash=None,
                                verification_round=2, contract_hash=None, job_id='job-fw'):
    """走账本自己的通道写一条框架决定（与 `_journal_decision` 写的是同一组事件）。

    mock 后端的 verify 不落 Job 事件，所以这里要自己补 `task_activated` —— 真实流程里
    第一个工具调用就会激活；`_journal_decision` 也是这么补的。

    `verification_round` / `contract_hash` 是**身份**的一部分：封账按（轮次 / 源码 /
    契约）三格认决定，缺一格就绑不上（见 `test_a_decision_from_another_round_...`）。
    同一条流里写两次就要给两个 `job_id` —— 账本不许一个 Job 回到非终态。
    """
    if j.fold(j.read_events(run))['task']['phase'] == 'prepared':
        j.append(run, 'task_activated')
    for kind in ('job_queued', 'job_started'):
        j.append(run, kind, job_id=job_id, operation='framework_accept')
    j.append(run, 'job_finished', job_id=job_id, operation='framework_accept',
             outcome='completed', result='received',
             framework=dict(decision=decision, verification_round=verification_round,
                            source_hash=source_hash or _final_source_hash(run),
                            contract_hash=contract_hash or _contract_hash(run)))


def test_a_declared_framework_acceptance_keeps_the_task_from_closing(tmp_path):
    run = _finished_task(tmp_path)
    snapshot = _snapshot(run)
    assert snapshot['phase'] == 'final_complete'
    assert snapshot['terminal'] is False
    assert snapshot['terminal_deferred'] == 'framework_accept_pending'


def test_deferring_does_not_open_more_verification_credit(tmp_path):
    """顺延多出来的是「还没封账」的时间，不是额度 —— 终评一存在，两条预留都已是假。"""
    run = _finished_task(tmp_path)
    snapshot = _snapshot(run)
    assert snapshot['can_reserve_exploration'] is False
    assert snapshot['can_reserve_final'] is False
    with pytest.raises(ht.ToolError) as caught:
        ht.verify(run, NUMPY_SOFTMAX, backend='mock', stop_after='L2')
    assert caught.value.code == 'host_task_finalized'


def test_the_decision_lands_and_the_task_closes(tmp_path):
    run = _finished_task(tmp_path)
    assert _snapshot(run)['terminal'] is False
    _journal_framework_decision(run)
    snapshot = _snapshot(run)
    assert snapshot['terminal'] is True
    assert snapshot['terminal_deferred'] is None


def test_without_a_declaration_final_is_terminal_right_away(tmp_path):
    """没声明框架验收的任务，终评完了就是完了 —— 不许顺手把每条流都拖长。"""
    run = _finished_task(tmp_path, framework_accept=None)
    snapshot = _snapshot(run)
    assert snapshot['phase'] == 'final_complete'
    assert snapshot['terminal'] is True
    assert snapshot['terminal_deferred'] is None


def test_a_failed_final_does_not_wait_for_a_framework_decision(tmp_path):
    """终评没过就没有可验收的候选，等框架验收没有意义 —— 照样立刻终态。"""
    run = tmp_path / 'run'
    ht.prepare(dict(DECL, framework_accept=SPEC), run,
               host_budget=dict(max_verifications=3, wall_clock_s=120))
    ht.verify(run, NUMPY_SOFTMAX, backend='mock', stop_after='L2')
    broken = NUMPY_SOFTMAX.replace('return e / e.sum(axis=-1, keepdims=True)', 'return e')
    try:
        ht.verify(run, broken, backend='mock', verification_purpose='final')
    except ht.ToolError:
        pass                                  # 拒绝也走它自己的路；只要终态判定对
    snapshot = _snapshot(run)
    if snapshot['phase'] == 'final_complete':
        assert snapshot['terminal'] is True and snapshot['terminal_deferred'] is None
    else:
        assert snapshot['phase'] in ('final_failed', 'awaiting_final', 'awaiting_host')

def test_a_decision_for_another_candidate_does_not_end_the_wait(tmp_path):
    """第 1 轮探索的决定不能顶替第 3 轮另一份源码的等待 —— 是两个候选。"""
    run = _finished_task(tmp_path)
    _journal_framework_decision(run, source_hash='f' * 64)      # 不是终评那份
    snapshot = _snapshot(run)
    assert snapshot['terminal'] is False
    assert snapshot['terminal_deferred'] == 'framework_accept_pending'


def test_a_decision_from_another_round_of_the_same_source_does_not_close(tmp_path):
    """**同源码、不同轮**也绑不上 —— 这正是 2026-12-08 复现的那次误封账。

    第 1 轮探索先得到 `keep_reference`，第 2 轮用**同一份源码**做独立终评。只比源码
    哈希时这两轮分不开，于是任务在终评完成时就封账，而读回的框架决定来自第 1 轮。
    """
    run = _finished_task(tmp_path)
    _journal_framework_decision(run, verification_round=1)       # 探索轮，同一份源码
    snapshot = _snapshot(run)
    assert snapshot['terminal'] is False
    assert snapshot['terminal_deferred'] == 'framework_accept_pending'


def test_a_decision_under_another_contract_does_not_close(tmp_path):
    """换过判据的任务不能拿旧决定封账：契约哈希也是身份的一部分。"""
    run = _finished_task(tmp_path)
    _journal_framework_decision(run, contract_hash='c' * 64)
    snapshot = _snapshot(run)
    assert snapshot['terminal'] is False
    assert snapshot['terminal_deferred'] == 'framework_accept_pending'


def test_the_bound_decision_is_what_readback_returns(tmp_path):
    """读回必须认身份：绑不上的那条决定不能被当成这条流的框架结论。"""
    from operator_agent.app import host_workflow

    run = _finished_task(tmp_path)
    _journal_framework_decision(run, verification_round=1)       # 探索轮，同源码
    resumed = host_workflow.resume(run, backend='mock')
    assert resumed['framework_decision'] is None
    assert resumed['next_action'] == 'run_framework_accept'

    _journal_framework_decision(run, verification_round=2, job_id='job-fw-final')
    resumed = host_workflow.resume(run, backend='mock')
    assert resumed['framework_decision']['decision'] == 'keep_reference'
    assert resumed['framework_decision']['verification_round'] == 2
    assert resumed['next_action'] == 'report_final'


def test_insufficient_evidence_keeps_the_task_open(tmp_path):
    """「证据不足以判」不是「走完了」：它的下一步是重测，任务得开着。"""
    run = _finished_task(tmp_path)
    _journal_framework_decision(run, decision='insufficient_evidence')
    snapshot = _snapshot(run)
    assert snapshot['terminal'] is False
    assert snapshot['terminal_deferred'] == 'framework_accept_pending'


def test_the_final_reply_and_resume_give_the_same_next_step(tmp_path):
    """终评回包与 `resume` 必须给出**同一份**可执行的下一步。

    2026-12-08 之前：宿主说明在终评后就引导交付，而 `resume` 虽然返回
    `run_framework_accept`，`next_context` 只有 run_dir / backend / phase / 轮次 ——
    冻结的输入清单、适配器、测量参数与执行目标一个都没有，恢复后接不上。
    """
    from operator_agent.app import host_workflow

    run = tmp_path / 'run'
    ht.prepare(dict(DECL, framework_accept=SPEC), run,
               host_budget=dict(max_verifications=3, wall_clock_s=120))
    ht.verify(run, NUMPY_SOFTMAX, backend='mock', stop_after='L2')
    final = ht.verify(run, NUMPY_SOFTMAX, backend='mock', verification_purpose='final')

    assert final['next_action'] == 'run_framework_accept'
    step = final['next_context']
    resumed = host_workflow.resume(run, backend='mock')
    assert resumed['next_action'] == 'run_framework_accept'
    assert resumed['next_context'] == step

    # 冻结判据原样带出来，不许宿主凭记忆拼参数。
    assert step['arguments']['verification_round'] == final['round']
    assert step['arguments']['adapter'] == SPEC['adapter']
    assert step['arguments']['warmup'] == SPEC['warmup']
    assert step['arguments']['repeat'] == SPEC['repeat']
    assert step['arguments']['min_forward_gain_pct'] == SPEC['min_forward_gain_pct']
    assert step['candidate']['source_hash'] == _final_source_hash(run)
    assert step['candidate']['contract_hash'] == _contract_hash(run)
    # 还没做过验收 ⇒ 输入清单与执行目标确实缺：如实列出来，不替宿主猜一个「看起来能用」的值。
    assert 'inputs' in step['missing']
    assert step['executable'] is False


def test_the_ledger_itself_carries_the_terminal_facts(tmp_path):
    """**账本里**必须有这两格 —— DSH 读的是账本，不是工具回包。

    2026-12-07 实测：账本的 `budget.host_task` 只有内部状态（records / started_epoch …），
    `terminal` 是 `snapshot()` 现算的、从不落盘；DSH 侧读不到就退回「有 final 记录即终态」，
    于是顺延在生产里根本没生效，只在手塞字段的夹具里生效。
    """
    from operator_agent.core import task_journal as j

    run = _finished_task(tmp_path)
    bodies = [row['budget']['host_task'] for row in j.read_events(run)
              if isinstance(row.get('budget'), dict)
              and isinstance(row['budget'].get('host_task'), dict)]
    assert bodies, '账本里没有预算快照'
    assert 'terminal' in bodies[-1], '账本里没有 terminal 这一格'
    assert bodies[-1]['terminal'] is False
    assert bodies[-1]['terminal_deferred'] == 'framework_accept_pending'


def test_the_decision_and_the_terminal_land_in_the_same_event(tmp_path, monkeypatch):
    """**决定与终态必须是同一刻的答案。**

    2026-12-07 实测的缺口：`journal_body()` 在决定落账**之前**算，读到的是「还没有决定」，
    于是写进去的快照仍是 `terminal=False` + `framework_accept_pending`；DSH 读回同一份
    账本，也还是「待验收」，任务永远不封账。修法是用**即将写入的那条决定**算终态。
    """
    from operator_agent.app import framework_accept as tool
    from operator_agent.framework import from_run as driver

    run = _finished_task(tmp_path)
    final_hash = _final_source_hash(run)
    contract_hash = json.loads((run / 'contract.json').read_text(encoding='utf-8'))['hash']
    inputs = tmp_path / 'inputs.json'
    inputs.write_text(json.dumps(dict(model=dict(device='cpu', embed_dim=8, classes=5, seed=3),
                                      batches=[dict(x=[[0.25] * 8, [-0.4] * 8])])),
                      encoding='utf-8')
    receipt = dict(
        schema='operator-v09-framework-decision-v1',
        candidate_source=dict(source_hash=final_hash, contract_hash=contract_hash),
        candidate=dict(inputs_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest()),
        decision=dict(decision='keep_reference', reasons=[]),
        next_action=dict(action='optimize'), measurement={},
        reference=dict(adapter=dict(identity=dict(candidate_kernel=SPEC['baseline']))))
    monkeypatch.setattr(driver, 'load_candidate', lambda run_dir, round_number: object())
    monkeypatch.setattr(driver, 'run_from_source', lambda *a, **k: receipt)

    # 验收**终评那一轮**（第 2 轮）：绑得上才回到终态。验收第 1 轮是另一条用例的事。
    tool.accept(run, 2, inputs, adapter=SPEC['adapter'], warmup=SPEC['warmup'],
                repeat=SPEC['repeat'], min_forward_gain_pct=SPEC['min_forward_gain_pct'])

    bodies = [row['budget']['host_task'] for row in j.read_events(run)
              if isinstance(row.get('budget'), dict)
              and isinstance(row['budget'].get('host_task'), dict)]
    assert bodies[-1]['terminal'] is True, '决定入账了，账本里却还是「待验收」'
    assert bodies[-1]['terminal_deferred'] is None
    assert _snapshot(run)['terminal'] is True
