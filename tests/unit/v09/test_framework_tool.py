"""MCP 工具面：DSH 调得到框架验收，且拒绝要带稳定 code。

这一层把 PR1–PR3 的链路接到工具面上。它是**只读**工具（不消耗模型预算），
但会跑测量 —— 所以它只该出现在 host 面上，并且必须把证据侧的拒绝原样透出：
宿主据此决定是重跑、重新准备，还是先修候选。
"""
import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

from operator_agent.app import framework_accept as tool
from operator_agent.app import mcp_server
from operator_agent.app.hitl_tools import ToolError
from operator_agent.app import hitl_tools as ht

DECL = dict(operator='softmax', precision='fp32', request='softmax fp32',
            shapes=[[8, 5]], min_speedup=0.1)
NUMPY_SOFTMAX = ("import numpy as np\n"
                 "def kernel(X):\n"
                 "    e = np.exp(X - X.max(axis=-1, keepdims=True))\n"
                 "    return e / e.sum(axis=-1, keepdims=True)\n")


def _evidence(tmp_path):
    run = tmp_path / 'run'
    ht.prepare(dict(DECL), run, host_budget=dict(max_verifications=3, wall_clock_s=120))
    ht.verify(run, NUMPY_SOFTMAX, backend='mock', stop_after='L2')
    return run


def _inputs(tmp_path):
    path = tmp_path / 'inputs.json'
    path.write_text(json.dumps(dict(
        model=dict(device='cpu', embed_dim=8, classes=5, seed=3),
        batches=[dict(x=[[0.25] * 8, [-0.4] * 8])])), encoding='utf-8')
    return path


def test_the_tool_is_on_the_host_surface_and_costs_no_model_budget():
    names = {row['name'] for row in mcp_server._tool_definitions(host_mode=True)}
    assert 'operator_framework_accept' in names
    assert 'operator_framework_accept' in mcp_server.READ_ONLY_TOOLS
    assert 'operator_framework_accept' in mcp_server.HOST_TOOLS


def test_the_tool_is_hidden_from_the_legacy_surface():
    """legacy 面不该出现它：那条路的产物形状不同，框架验收读的是 host 任务的证据。"""
    names = {row['name'] for row in mcp_server._tool_definitions(host_mode=False)}
    assert 'operator_framework_accept' not in names


def test_a_missing_run_dir_is_refused_with_a_stable_code(tmp_path):
    with pytest.raises(ToolError) as caught:
        tool.accept(tmp_path / 'nowhere', 1, _inputs(tmp_path))
    assert caught.value.code == 'run_dir_missing'


def test_a_missing_inputs_manifest_is_refused(tmp_path):
    run = _evidence(tmp_path)
    with pytest.raises(ToolError) as caught:
        tool.accept(run, 1, tmp_path / 'no-inputs.json')
    assert caught.value.code == 'inputs_missing'


def test_an_edited_candidate_comes_back_as_evidence_drift(tmp_path, monkeypatch):
    """证据侧的拒绝必须原样透出 —— 宿主据此知道该重跑而不是改核。"""
    run = _evidence(tmp_path)
    directory = run / 'verify-1'
    for path in directory.rglob('*'):
        if path.is_file():
            path.chmod(0o600)
    (directory / 'candidate.py').write_text(NUMPY_SOFTMAX + '\n# 改过\n', encoding='utf-8')
    with pytest.raises(ToolError) as caught:
        tool.accept(run, 1, _inputs(tmp_path))
    assert caught.value.code == 'evidence_drift'


def test_the_runtime_seam_surfaces_through_the_tool(tmp_path, monkeypatch):
    """numpy 证据 + torch 调用点：接缝处拒绝，而不是让整层跑到一半炸。"""
    run = _evidence(tmp_path)
    with pytest.raises(ToolError) as caught:
        tool.accept(run, 1, _inputs(tmp_path),
                    adapter='benchmarks.drivers.adapters.softmax_head:make')
    assert caught.value.code == 'candidate_runtime_mismatch'


def test_framework_cuda_allocation_error_keeps_the_mcp_connection_open(tmp_path, monkeypatch):
    from operator_agent.framework import from_run as driver
    from operator_agent.core import task_journal

    run = _evidence(tmp_path)
    inputs = _inputs(tmp_path)
    monkeypatch.setenv('OPERATOR_AGENT_WORKFLOW', 'host')

    def cuda_allocation_failed(*args, **kwargs):
        raise AssertionError('Torch not compiled with CUDA enabled')

    monkeypatch.setattr(driver, 'run_from_source', cuda_allocation_failed)
    requests = [
        dict(jsonrpc='2.0', id=1, method='ping'),
        dict(jsonrpc='2.0', id=2, method='tools/call', params=dict(
            name='operator_framework_accept',
            arguments=dict(run_dir=str(run), verification_round=1, inputs=str(inputs),
                           adapter='benchmarks.drivers.adapters.softmax_head:make'))),
        dict(jsonrpc='2.0', id=3, method='ping'),
    ]
    out = io.StringIO()
    mcp_server.serve(io.StringIO(''.join(json.dumps(row)+'\n' for row in requests)), out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [reply['id'] for reply in replies] == [1, 2, 3]
    result = replies[1]['result']
    error = json.loads(result['content'][0]['text'])
    assert result['isError'] is True
    assert error['error'] == 'framework_execution_failed'
    assert error['exception_type'] == 'AssertionError'
    assert 'Torch not compiled with CUDA enabled' in error['detail']
    assert task_journal.latest_framework_decision(run) is None


def test_the_measurement_driver_ships_inside_the_package():
    """2026-12-07 起驱动随包发行：装出来的包里这个工具才有实现，否则它只是个仓库内能力。"""
    from operator_agent.framework import from_run

    assert tool._import_driver() is from_run
    # 老路径是**兼容壳**（契约冻结的 adapter 字符串还指着它），转发到同一份实现。
    import benchmarks.drivers.framework.v09_from_run as legacy
    assert legacy.load_candidate is from_run.load_candidate


def test_a_missing_torch_says_what_to_install_not_that_measurement_failed(tmp_path, monkeypatch):
    """这一层要 torch 才能真的跑前向；缺了要回 `framework_runtime_unavailable`。

    不能混进 `framework_execution_failed`：那个 code 的意思是「环境跑不起来」，
    宿主看到它要怀疑的是卡和驱动；而「你没装这个可选依赖」是另一件事，修复动作也不同。
    """
    run = _evidence(tmp_path)
    driver = _stub_driver(monkeypatch, {})
    monkeypatch.setattr(driver, 'run_from_source', lambda *a, **k: (_ for _ in ()).throw(
        ModuleNotFoundError("No module named 'torch'", name='torch')))
    with pytest.raises(ToolError) as caught:
        tool.accept(run, 1, _inputs(tmp_path))
    assert caught.value.code == 'framework_runtime_unavailable'
    assert 'dsh-operator-agent[framework]' in caught.value.detail
    assert caught.value.extra['missing_module'] == 'torch'


def _stub_driver(monkeypatch, receipt):
    """把测量驱动换成返回固定回执的桩：记账逻辑与真机测量解耦（CPU 上 numpy 证据
    进不了 torch 调用点，真测量会拒；这里只验「决定如何入账、如何回流」）。"""
    from operator_agent.framework import from_run as driver
    monkeypatch.setattr(driver, 'load_candidate', lambda run, round: object())
    monkeypatch.setattr(driver, 'run_from_source', lambda *a, **k: receipt)
    return driver


def test_the_framework_decision_is_journaled_and_resumes(tmp_path, monkeypatch):
    from operator_agent.core import task_journal
    from operator_agent.app import host_workflow
    run = _evidence(tmp_path)
    inputs = _inputs(tmp_path)
    receipt = dict(
        schema='operator-v09-framework-decision-v1',
        candidate_source=dict(run_dir=str(run), verification_round=1,
                              source_hash='src123', contract_hash='con456'),
        candidate=dict(inputs_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest(),
                       call_site=dict(reached=True, candidate_calls=5)),
        decision=dict(decision='keep_reference', reasons=['forward_regression']),
        next_action=dict(action='optimize'),
        measurement=dict(protocol='block_interleaved', window='w1', samples=20,
                         overall_validity='uninformative', overall_can_gate=False,
                         overall_reasons=['candidate_measurement_uninformative'],
                         noise_band=None,
                         pairing=dict(device_match=True,
                                      device_scope='same_remote_device')))
    _stub_driver(monkeypatch, receipt)

    assert tool.accept(run, 1, inputs) is receipt

    decision = task_journal.latest_framework_decision(run)
    assert decision['decision'] == 'keep_reference'
    assert decision['reasons'] == ['forward_regression']
    assert decision['next_action'] == 'optimize'
    assert decision['source_hash'] == 'src123'
    assert decision['contract_hash'] == 'con456'
    assert decision['inputs_sha256'] == hashlib.sha256(inputs.read_bytes()).hexdigest()
    assert decision['verification_round'] == 1
    assert decision['call_site']['reached'] is True
    assert decision['outcome'] == 'completed'
    # 「为什么待重测」也必须能从账本里查回测量协议与有效性。
    assert decision['measurement_protocol'] == 'block_interleaved'
    assert decision['measurement_window'] == 'w1'
    assert decision['measurement_validity'] == 'uninformative'
    assert decision['measurement_reasons'] == ['candidate_measurement_uninformative']
    # 「多大的差异才算差异」和「同卡观测」也要能查回：否则事后只剩一句判据。
    assert decision['measurement_noise_band'] is None
    assert decision['measurement_device_match'] is True
    assert decision['measurement_device_scope'] == 'same_remote_device'

    resumed = host_workflow.resume(run, backend='mock')
    assert resumed['framework_decision']['decision'] == 'keep_reference'
    assert resumed['framework_decision']['source_hash'] == 'src123'
    assert resumed['framework_decision']['measurement_validity'] == 'uninformative'


def test_a_closed_task_is_not_journaled_but_accept_still_returns(tmp_path, monkeypatch):
    from operator_agent.core import task_journal
    run = _evidence(tmp_path)
    task_journal.append(run, 'task_closed', outcome='completed')
    receipt = dict(candidate_source=dict(source_hash='s'), candidate=dict(),
                   decision=dict(decision='adopt_candidate', reasons=[]),
                   next_action=dict(action='deliver'))
    _stub_driver(monkeypatch, receipt)
    assert tool.accept(run, 1, _inputs(tmp_path)) is receipt
    assert task_journal.latest_framework_decision(run) is None


def _prepared_with_spec(tmp_path, spec):
    run = tmp_path / 'run'
    ht.prepare(dict(DECL, framework_accept=spec), run,
               host_budget=dict(max_verifications=3, wall_clock_s=120))
    ht.verify(run, NUMPY_SOFTMAX, backend='mock', stop_after='L2')
    return run


FULL_SPEC = dict(adapter='operator_agent.framework.adapters.softmax_head:make',
                 baseline='torch.nn.functional.softmax', warmup=5, repeat=30,
                 min_forward_gain_pct=1)


def _finished_with_spec(tmp_path, spec=FULL_SPEC):
    """探索轮 + 独立终评都在的完整任务（第 2 轮是终评）。"""
    run = _prepared_with_spec(tmp_path, spec)
    ht.verify(run, NUMPY_SOFTMAX, backend='mock', verification_purpose='final')
    return run


def _receipt_for(run, inputs, decision='keep_reference', *, reasons=(), action='optimize',
                 round_number=2):
    from operator_agent.framework import from_run as driver
    source = driver.load_candidate(run, round_number)
    return dict(
        schema='operator-v09-framework-decision-v1',
        candidate_source=source.as_dict(),
        candidate=dict(inputs_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest(),
                       call_site=dict(reached=True, candidate_calls=7)),
        decision=dict(decision=decision, reasons=list(reasons)),
        next_action=dict(action=action), measurement=dict(overall_validity='degraded'),
        reference=dict(adapter=dict(identity=dict(candidate_kernel=FULL_SPEC['baseline']))))


def test_the_full_receipt_lands_in_the_run_dir_and_reads_back(tmp_path, monkeypatch):
    """完整回执必须落进 run_dir，并且 `status` / `resume` 都查得回它。

    2026-12-08 之前回执只活在一次工具回包里：会话一断、进程一重启，除了账本里那几格
    摘要什么都不剩，而 `operator_status` 连那几格都读不到。
    """
    from operator_agent.app import host_workflow
    from operator_agent.app.hitl_tools import autonomous_status

    run = _finished_with_spec(tmp_path)
    inputs = _inputs(tmp_path)
    receipt = _receipt_for(run, inputs)
    _stub_driver(monkeypatch, receipt)
    assert tool.accept(run, 2, inputs, adapter=FULL_SPEC['adapter'],
                       warmup=FULL_SPEC['warmup'], repeat=FULL_SPEC['repeat'],
                       min_forward_gain_pct=FULL_SPEC['min_forward_gain_pct']) is receipt

    status_file = run / 'framework-accept.json'
    assert status_file.is_file()
    stored = json.loads(status_file.read_text(encoding='utf-8'))
    assert stored['attempt']['state'] == 'completed'
    assert stored['receipts'][-1]['receipt'] == receipt
    assert stored['receipts'][-1]['receipt_sha256'] == tool._receipt_digest(receipt)
    assert stored['receipts'][-1]['verification_round'] == 2

    for reader in (autonomous_status(run), host_workflow.resume(run, backend='mock')):
        summary = reader['framework_receipt']
        assert summary['path'] == str(status_file)
        assert summary['receipt_sha256'] == tool._receipt_digest(receipt)
        assert summary['decision'] == 'keep_reference'
        assert summary['verification_round'] == 2
        assert summary['call_site']['reached'] is True
        assert reader['framework_decision']['decision'] == 'keep_reference'
        assert reader['framework_decision']['verification_round'] == 2


def test_a_remote_timeout_leaves_a_queryable_attempt(tmp_path, monkeypatch):
    """超时不是「没有决定」：状态文件与账本都要留下可查的尝试。"""
    from operator_agent.core import task_journal
    from operator_agent.framework import remote
    from operator_agent.app import host_workflow

    run = _finished_with_spec(tmp_path)

    def timed_out(**options):
        raise remote.RemoteError('remote_timeout', '远端执行超过 900s')

    monkeypatch.setattr(remote, 'run_remote', timed_out)
    with pytest.raises(ToolError) as caught:
        tool.accept(run, 2, _inputs(tmp_path), adapter=FULL_SPEC['adapter'],
                    warmup=FULL_SPEC['warmup'], repeat=FULL_SPEC['repeat'],
                    min_forward_gain_pct=FULL_SPEC['min_forward_gain_pct'],
                    backend='ssh', host='some-host', timeout=900)
    assert caught.value.code == 'remote_timeout'

    stored = json.loads((run / 'framework-accept.json').read_text(encoding='utf-8'))
    assert stored['attempt']['state'] == 'timeout'
    assert stored['attempt']['error']['code'] == 'remote_timeout'
    assert stored['attempt']['arguments']['host'] == 'some-host'
    assert 'receipt' not in stored
    assert task_journal.latest_framework_decision(run) is None

    finished = [event for event in task_journal.read_events(run)
                if event['kind'] == 'job_finished' and event.get('operation') == 'framework_accept']
    assert finished and finished[-1]['outcome'] == 'failed'
    assert finished[-1]['result'] == 'unknown'
    assert finished[-1]['result_reason'] == 'stopped_before_receipt'

    resumed = host_workflow.resume(run, backend='mock')
    assert resumed['next_action'] == 'run_framework_accept'
    assert resumed['framework_receipt']['attempt']['state'] == 'timeout'
    assert resumed['framework_decision'] is None


def test_a_cancelled_attempt_leaves_a_queryable_attempt(tmp_path, monkeypatch):
    """取消不许被记成「测量失败」，也不许把 MCP 打死：留下 `cancelled` 再原样抛。"""
    from operator_agent.core import task_journal
    from operator_agent.framework import from_run as driver

    run = _finished_with_spec(tmp_path)
    monkeypatch.setattr(driver, 'load_candidate', lambda run_dir, round_number: object())

    def cancelled(*args, **kwargs):
        raise KeyboardInterrupt('用户按了停')

    monkeypatch.setattr(driver, 'run_from_source', cancelled)
    with pytest.raises(KeyboardInterrupt):
        tool.accept(run, 2, _inputs(tmp_path), adapter=FULL_SPEC['adapter'],
                    warmup=FULL_SPEC['warmup'], repeat=FULL_SPEC['repeat'],
                    min_forward_gain_pct=FULL_SPEC['min_forward_gain_pct'])

    stored = json.loads((run / 'framework-accept.json').read_text(encoding='utf-8'))
    assert stored['attempt']['state'] == 'cancelled'
    finished = [event for event in task_journal.read_events(run)
                if event['kind'] == 'job_finished' and event.get('operation') == 'framework_accept']
    assert finished[-1]['outcome'] == 'cancelled'
    assert finished[-1]['result_reason'] == 'stopped_before_receipt'
    assert task_journal.latest_framework_decision(run) is None


def test_insufficient_evidence_asks_to_remeasure_the_same_candidate(tmp_path, monkeypatch):
    """证据不足 ⇒ 任务不封账，下一步是**用原候选重测**，而且这一步是可执行的。"""
    from operator_agent.app import host_workflow

    run = _finished_with_spec(tmp_path)
    inputs = _inputs(tmp_path)
    receipt = _receipt_for(run, inputs, decision='insufficient_evidence',
                           reasons=['candidate_measurement_uninformative'], action='retest')
    _stub_driver(monkeypatch, receipt)
    tool.accept(run, 2, inputs, adapter=FULL_SPEC['adapter'], warmup=FULL_SPEC['warmup'],
                repeat=FULL_SPEC['repeat'],
                min_forward_gain_pct=FULL_SPEC['min_forward_gain_pct'])

    resumed = host_workflow.resume(run, backend='mock')
    assert resumed['next_action'] == 'run_framework_accept'
    assert resumed['host_task']['terminal'] is False
    step = resumed['next_context']
    assert step['action'] == 'run_framework_accept'
    assert step['remeasure'] is True
    assert step['executable'] is True
    assert step['missing'] == []
    assert step['arguments']['verification_round'] == 2
    assert step['arguments']['adapter'] == FULL_SPEC['adapter']
    assert step['arguments']['warmup'] == FULL_SPEC['warmup']
    assert step['arguments']['repeat'] == FULL_SPEC['repeat']
    # 输入清单已按内容寻址封进 run_dir：重测不必再向宿主要一遍「当初那份」。
    sealed = Path(step['arguments']['inputs'])
    assert sealed.parent == run
    assert hashlib.sha256(sealed.read_bytes()).hexdigest() == hashlib.sha256(
        inputs.read_bytes()).hexdigest()
    assert step['candidate']['verification_round'] == 2
    assert resumed['framework_decision']['decision'] == 'insufficient_evidence'


def test_a_declared_spec_is_frozen_into_the_contract(tmp_path):
    run = tmp_path / 'run'
    ht.prepare(dict(DECL, framework_accept=dict(min_forward_gain_pct=2.0)), run,
               host_budget=dict(max_verifications=3, wall_clock_s=120))
    contract = json.loads((run / 'contract.json').read_text())['contract']
    assert contract['framework_accept'] == dict(min_forward_gain_pct=2.0)


def test_a_matching_runtime_acceptance_passes_the_frozen_check(tmp_path, monkeypatch):
    spec = dict(adapter='benchmarks.drivers.adapters.sdpa_mha:make',
                min_forward_gain_pct=2.0, warmup=3, repeat=20)
    run = _prepared_with_spec(tmp_path, spec)
    receipt = dict(candidate_source=dict(source_hash='s'), candidate=dict(),
                   decision=dict(decision='adopt_candidate', reasons=[]),
                   next_action=dict(action='deliver'))
    _stub_driver(monkeypatch, receipt)
    assert tool.accept(run, 1, _inputs(tmp_path), adapter=spec['adapter'],
                       warmup=3, repeat=20, min_forward_gain_pct=2.0) is receipt


def test_a_mismatched_threshold_is_refused_as_framework_contract_drift(tmp_path):
    """判据不可改：冻结了 min_forward_gain_pct=2.0，运行时用默认 1.0 ⇒ 拒判。

    检查在测量之前 —— 不会为一份已经漂了的判据白跑一次真机测量（所以无需桩驱动）。
    """
    run = _prepared_with_spec(tmp_path, dict(min_forward_gain_pct=2.0))
    with pytest.raises(ToolError) as caught:
        tool.accept(run, 1, _inputs(tmp_path))  # 默认 min_forward_gain_pct=1.0
    assert caught.value.code == 'framework_contract_drift'
    assert caught.value.extra['drift']['min_forward_gain_pct'] == dict(frozen=2.0, current=1.0)


def test_only_declared_subkeys_are_pinned_the_rest_stay_runtime(tmp_path, monkeypatch):
    """只声明了阈值 ⇒ 适配器/测量次数仍由运行时决定（「空声明不进」落到子键粒度）。"""
    run = _prepared_with_spec(tmp_path, dict(min_forward_gain_pct=2.0))
    receipt = dict(candidate_source=dict(source_hash='s'), candidate=dict(),
                   decision=dict(decision='keep_reference', reasons=[]),
                   next_action=dict(action='optimize'))
    _stub_driver(monkeypatch, receipt)
    # 阈值对得上；warmup/repeat/adapter 与默认不同，但它们没被声明 ⇒ 不算漂移。
    assert tool.accept(run, 1, _inputs(tmp_path), min_forward_gain_pct=2.0,
                       warmup=9, repeat=7,
                       adapter='benchmarks.drivers.adapters.softmax_head:make') is receipt


def test_an_undeclared_spec_uses_runtime_params_backward_compat(tmp_path, monkeypatch):
    """未声明框架验收判据（老契约）⇒ accept 沿用运行时参数，不做漂移检查。"""
    run = _evidence(tmp_path)  # DECL 不带 framework_accept
    assert 'framework_accept' not in json.loads((run / 'contract.json').read_text())['contract']
    receipt = dict(candidate_source=dict(source_hash='s'), candidate=dict(),
                   decision=dict(decision='adopt_candidate', reasons=[]),
                   next_action=dict(action='deliver'))
    _stub_driver(monkeypatch, receipt)
    assert tool.accept(run, 1, _inputs(tmp_path), min_forward_gain_pct=5.0,
                       warmup=1, repeat=2) is receipt


def test_a_matching_inputs_hash_passes_the_frozen_check(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path)
    digest = hashlib.sha256(inputs.read_bytes()).hexdigest()
    run = _prepared_with_spec(tmp_path, dict(inputs_sha256=digest))
    receipt = dict(candidate_source=dict(source_hash='s'), candidate=dict(),
                   decision=dict(decision='adopt_candidate', reasons=[]),
                   next_action=dict(action='deliver'))
    _stub_driver(monkeypatch, receipt)
    assert tool.accept(run, 1, inputs) is receipt


def test_a_mismatched_inputs_hash_is_refused_before_measuring(tmp_path):
    """输入清单哈希不符 ⇒ 测量前就拒（不为一份换了输入的判据白跑真机）。"""
    run = _prepared_with_spec(tmp_path, dict(inputs_sha256='c' * 64))
    with pytest.raises(ToolError) as caught:
        tool.accept(run, 1, _inputs(tmp_path))
    assert caught.value.code == 'framework_contract_drift'
    assert 'inputs_sha256' in caught.value.extra['drift']


def _receipt_with_baseline(baseline):
    return dict(candidate_source=dict(source_hash='s'), candidate=dict(),
                reference=dict(adapter=dict(identity=dict(candidate_kernel=baseline))),
                decision=dict(decision='adopt_candidate', reasons=[]),
                next_action=dict(action='deliver'))


SDPA = 'torch.nn.functional.scaled_dot_product_attention'


def test_a_matching_baseline_passes_the_frozen_check(tmp_path, monkeypatch):
    run = _prepared_with_spec(tmp_path, dict(baseline=SDPA))
    receipt = _receipt_with_baseline(SDPA)
    _stub_driver(monkeypatch, receipt)
    assert tool.accept(run, 1, _inputs(tmp_path)) is receipt


def test_a_mismatched_baseline_is_refused_after_measuring(tmp_path, monkeypatch):
    """参考臂身份只有跑完才观测得到 ⇒ 核对在测量后；比的不是冻结那把尺就拒判。"""
    run = _prepared_with_spec(tmp_path, dict(baseline=SDPA))
    receipt = _receipt_with_baseline('torch.nn.functional.softmax')
    _stub_driver(monkeypatch, receipt)
    with pytest.raises(ToolError) as caught:
        tool.accept(run, 1, _inputs(tmp_path))
    assert caught.value.code == 'framework_contract_drift'
    assert caught.value.extra['drift']['baseline'] == dict(
        frozen=SDPA, current='torch.nn.functional.softmax')


def test_a_missing_reference_identity_is_refused_when_baseline_declared(tmp_path, monkeypatch):
    """声明了 baseline 却读不出参考身份 ⇒ 失败关闭（不是放行）。"""
    run = _prepared_with_spec(tmp_path, dict(baseline=SDPA))
    receipt = dict(candidate_source=dict(source_hash='s'), candidate=dict(),
                   decision=dict(decision='adopt_candidate', reasons=[]),
                   next_action=dict(action='deliver'))  # 无 reference 臂
    _stub_driver(monkeypatch, receipt)
    with pytest.raises(ToolError) as caught:
        tool.accept(run, 1, _inputs(tmp_path))
    assert caught.value.code == 'framework_contract_drift'
    assert caught.value.extra['drift']['baseline']['current'] is None


def _remote_source(run, round_number=1):
    from operator_agent.framework import from_run as driver
    return driver.load_candidate(run, round_number)


def test_ssh_measures_the_sealed_inputs_not_the_callers_file(tmp_path, monkeypatch):
    """评审 P1：封存之后把调用方原文件换掉，SSH 仍上传原路径 ⇒ 远端量到另一份输入。

    现在上传的是**封存那份**，远端回执报出的哈希也必须等于它。
    """
    from operator_agent.framework import remote

    run = _evidence(tmp_path)
    inputs = _inputs(tmp_path)
    original = inputs.read_bytes()
    source = _remote_source(run)
    seen = {}

    def run_remote(**options):
        inputs.write_bytes(b'{"swapped": true}')        # 封存之后、测量之前换掉原文件
        uploaded = Path(options['inputs'])
        seen['path'] = str(uploaded)
        seen['bytes'] = uploaded.read_bytes()
        return dict(schema='operator-v09-framework-decision-v1',
                    candidate_source=dict(source_hash=source.source_hash,
                                          contract_hash=source.contract_hash),
                    candidate=dict(inputs_sha256=hashlib.sha256(seen['bytes']).hexdigest()),
                    decision=dict(decision='keep_reference', reasons=[]),
                    next_action=dict(action='optimize'), measurement={})

    monkeypatch.setattr(remote, 'run_remote', run_remote)
    receipt = tool.accept(run, 1, inputs, backend='ssh', host='some-host')
    assert seen['path'] != str(inputs), '上传的还是调用方那份原文件'
    assert seen['bytes'] == original, '远端拿到的不是封存那份字节'
    assert receipt['candidate']['inputs_sha256'] == hashlib.sha256(original).hexdigest()


def test_a_receipt_reporting_another_inputs_hash_is_refused(tmp_path, monkeypatch):
    """入账前必须核对回执报出的输入哈希 —— 路上被换也要在这一格被拦住。"""
    from operator_agent.core import task_journal
    from operator_agent.framework import remote

    run = _evidence(tmp_path)
    inputs = _inputs(tmp_path)
    source = _remote_source(run)
    monkeypatch.setattr(remote, 'run_remote', lambda **options: dict(
        schema='operator-v09-framework-decision-v1',
        candidate_source=dict(source_hash=source.source_hash,
                              contract_hash=source.contract_hash),
        candidate=dict(inputs_sha256='f' * 64),
        decision=dict(decision='keep_reference', reasons=[]),
        next_action=dict(action='optimize'), measurement={}))
    with pytest.raises(ToolError) as caught:
        tool.accept(run, 1, inputs, backend='ssh', host='some-host')
    assert caught.value.code == 'framework_inputs_mismatch'
    assert task_journal.latest_framework_decision(run) is None
    assert json.loads((run / 'framework-accept.json').read_text())['attempt']['state'] == 'refused'


def test_an_ssh_receipt_without_an_inputs_hash_is_refused(tmp_path, monkeypatch):
    """SSH 把字节送出去再取回执：回执不报输入哈希就无法证明测的是封存那份。"""
    from operator_agent.framework import remote

    run = _evidence(tmp_path)
    inputs = _inputs(tmp_path)
    source = _remote_source(run)
    monkeypatch.setattr(remote, 'run_remote', lambda **options: dict(
        schema='operator-v09-framework-decision-v1',
        candidate_source=dict(source_hash=source.source_hash,
                              contract_hash=source.contract_hash),
        candidate=dict(), decision=dict(decision='keep_reference', reasons=[]),
        next_action=dict(action='optimize'), measurement={}))
    with pytest.raises(ToolError) as caught:
        tool.accept(run, 1, inputs, backend='ssh', host='some-host')
    assert caught.value.code == 'framework_inputs_unverified'


def test_a_later_attempt_does_not_overwrite_the_bound_receipt(tmp_path, monkeypatch):
    """评审 P2：封账后再验收另一轮，status/resume 仍要读回**已封账那条决定**的回执。"""
    from operator_agent.app import host_workflow
    from operator_agent.app.hitl_tools import autonomous_status

    run = _finished_with_spec(tmp_path)
    inputs = _inputs(tmp_path)
    args = dict(adapter=FULL_SPEC['adapter'], warmup=FULL_SPEC['warmup'],
                repeat=FULL_SPEC['repeat'], min_forward_gain_pct=FULL_SPEC['min_forward_gain_pct'])
    # 两份回执都先取好（`_receipt_for` 要真读证据，不能等驱动被换成桩之后）
    bound = _receipt_for(run, inputs)                      # 终评轮：keep_reference（绑上）
    other = _receipt_for(run, inputs, decision='adopt_candidate',
                         action='deliver', round_number=1)  # 探索轮：绑不上
    _stub_driver(monkeypatch, bound)
    tool.accept(run, 2, inputs, **args)
    _stub_driver(monkeypatch, other)
    tool.accept(run, 1, inputs, **args)

    stored = json.loads((run / 'framework-accept.json').read_text(encoding='utf-8'))
    assert len(stored['receipts']) == 2, '回执必须按尝试保存，不能互相覆盖'
    for reader in (autonomous_status(run), host_workflow.resume(run, backend='mock')):
        assert reader['framework_decision']['decision'] == 'keep_reference'
        assert reader['framework_decision']['verification_round'] == 2
        assert reader['framework_receipt']['decision'] == 'keep_reference'
        assert reader['framework_receipt']['verification_round'] == 2
    assert tool.receipt_for(run, verification_round=1,
                            source_hash=stored['receipts'][-1]['source_hash'],
                            contract_hash=stored['receipts'][-1]['contract_hash']
                            )['decision']['decision'] == 'adopt_candidate'
    assert reader['host_task']['terminal'] is True, '多一条无关决定不许把终态改回待验收'


def test_prepare_registers_the_inputs_so_the_first_step_is_executable(tmp_path, monkeypatch):
    """评审 P2：准备时登记清单 ⇒ 首次 next_context 就是可执行的（不再 missing inputs）。"""
    from operator_agent.app import host_workflow

    inputs = _inputs(tmp_path)
    digest = hashlib.sha256(inputs.read_bytes()).hexdigest()
    run = tmp_path / 'run'
    ht.prepare(dict(DECL, framework_accept=dict(FULL_SPEC, inputs_sha256=digest)), run,
               host_budget=dict(max_verifications=3, wall_clock_s=120),
               framework_inputs=str(inputs))
    ht.verify(run, NUMPY_SOFTMAX, backend='mock', stop_after='L2')
    final = ht.verify(run, NUMPY_SOFTMAX, backend='mock', verification_purpose='final')

    step = final['next_context']
    assert 'inputs' not in step['missing'], '准备时登记过清单，首次就不该再缺 inputs'
    assert step['missing'] == ['backend'], '这条链用的是 mock 后端，只剩后端要宿主给'
    assert Path(step['arguments']['inputs']).read_bytes() == inputs.read_bytes()
    assert step['inputs']['sealed_sha256'] == digest
    assert host_workflow.resume(run, backend='mock')['next_context'] == step


def test_registering_inputs_that_do_not_match_the_frozen_hash_is_refused(tmp_path):
    inputs = _inputs(tmp_path)
    run = tmp_path / 'run'
    with pytest.raises(ToolError) as caught:
        ht.prepare(dict(DECL, framework_accept=dict(FULL_SPEC, inputs_sha256='c' * 64)), run,
                   host_budget=dict(max_verifications=3, wall_clock_s=120),
                   framework_inputs=str(inputs))
    assert caught.value.code == 'framework_contract_drift'
    assert 'inputs_sha256' in caught.value.extra['drift']


def test_the_plan_inherits_the_required_gpu_when_no_card_is_named(tmp_path, monkeypatch):
    """评审 P2：OPERATOR_AGENT_REQUIRED_GPU=7 时计划不能标成可执行却不带选卡。"""
    from operator_agent.app import framework_accept as plan_tool

    run = _finished_with_spec(tmp_path)
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU', '7')
    step = plan_tool.plan(run, target=dict(backend='ssh', host='algorithm-h20'))
    assert step['arguments']['cuda_visible_devices'] == '7'
    assert step['target_inherited'] == 'env:OPERATOR_AGENT_REQUIRED_GPU'


def test_an_ssh_plan_names_the_remote_interpreter_as_missing(tmp_path):
    """ssh 的缺省解释器是远端 `python3`（多数 GPU 机器上没有 torch）—— 计划要列出来。"""
    from operator_agent.app import framework_accept as plan_tool

    run = _finished_with_spec(tmp_path)
    step = plan_tool.plan(run, target=dict(backend='ssh', host='algorithm-h20'))
    assert 'python' in step['missing']
    assert step['executable'] is False
    with_python = plan_tool.plan(run, target=dict(backend='ssh', host='algorithm-h20',
                                                  python='/opt/venvs/vllm/bin/python'))
    assert 'python' not in with_python['missing'], '给了解释器就不该再缺它'
    assert with_python['arguments']['python'] == '/opt/venvs/vllm/bin/python'


def test_a_same_round_remeasure_reads_back_the_journalled_receipt(tmp_path, monkeypatch):
    """轮次 / 源码 / 契约全同的重测：读回必须按账本那条 `job_id` 取，不能取最新一份。"""
    from operator_agent.app import host_workflow
    from operator_agent.app.hitl_tools import autonomous_status
    from operator_agent.core import task_journal

    run = _finished_with_spec(tmp_path)
    inputs = _inputs(tmp_path)
    args = dict(adapter=FULL_SPEC['adapter'], warmup=FULL_SPEC['warmup'],
                repeat=FULL_SPEC['repeat'], min_forward_gain_pct=FULL_SPEC['min_forward_gain_pct'])
    bound = _receipt_for(run, inputs)                       # 第 2 轮 keep_reference，入账
    again = _receipt_for(run, inputs, decision='adopt_candidate', action='deliver')
    _stub_driver(monkeypatch, bound)
    tool.accept(run, 2, inputs, **args)

    source = bound['candidate_source']
    decision = task_journal.bound_framework_decision(
        run, verification_round=2, source_hash=source['source_hash'],
        contract_hash=source['contract_hash'])
    assert decision['decision'] == 'keep_reference'
    assert decision['job_id']

    task_journal.append(run, 'task_closed', outcome='completed')      # 封账
    _stub_driver(monkeypatch, again)
    tool.accept(run, 2, inputs, **args)                     # 同一终评轮上重测（封账后不入账）

    stored = json.loads((run / 'framework-accept.json').read_text(encoding='utf-8'))
    assert len(stored['receipts']) == 2, '两次测量都要留下记录'
    assert stored['receipts'][-1]['receipt']['decision']['decision'] == 'adopt_candidate'
    assert stored['receipts'][-1]['attempt_id'] == '', '封账后的尝试不入账，没有 job_id'

    for reader in (autonomous_status(run), host_workflow.resume(run, backend='mock')):
        assert reader['framework_decision']['decision'] == 'keep_reference'
        assert reader['framework_receipt']['decision'] == 'keep_reference'
        assert reader['framework_receipt']['receipt_sha256'] == tool._receipt_digest(bound)


def test_the_first_append_migrates_the_legacy_top_level_receipt(tmp_path, monkeypatch):
    """升级前的回执存在顶层 `receipt`；追加第一条新记录时不能把它弄丢。"""
    run = _finished_with_spec(tmp_path)
    inputs = _inputs(tmp_path)
    args = dict(adapter=FULL_SPEC['adapter'], warmup=FULL_SPEC['warmup'],
                repeat=FULL_SPEC['repeat'], min_forward_gain_pct=FULL_SPEC['min_forward_gain_pct'])
    legacy = _receipt_for(run, inputs)                      # 旧格式里那份已封账的回执
    source = legacy['candidate_source']
    status_file = run / 'framework-accept.json'
    status_file.write_text(json.dumps(dict(
        schema=tool.STATUS_SCHEMA, updated_at=123.0,
        attempt=dict(state='completed', verification_round=2),
        receipt=legacy, receipt_sha256=tool._receipt_digest(legacy)), ensure_ascii=False),
        encoding='utf-8')

    fresh = _receipt_for(run, inputs, decision='adopt_candidate', action='deliver',
                         round_number=1)
    _stub_driver(monkeypatch, fresh)
    tool.accept(run, 1, inputs, **args)                     # 追加一条新格式记录

    stored = json.loads(status_file.read_text(encoding='utf-8'))
    assert 'receipt' not in stored, '迁完之后不该再留一份「当前回执」'
    assert len(stored['receipts']) == 2
    assert stored['receipts'][0]['migrated_from'] == 'legacy_top_level'
    assert stored['receipts'][0]['receipt'] == legacy
    assert stored['receipts'][0]['receipt_sha256'] == tool._receipt_digest(legacy)
    assert tool.receipt_for(run, verification_round=2,
                            source_hash=source['source_hash'],
                            contract_hash=source['contract_hash']
                            )['decision']['decision'] == 'keep_reference'


def test_a_legacy_receipt_plus_a_same_round_remeasure_reads_the_bound_one(tmp_path, monkeypatch):
    """旧格式回执 + 同一终评轮重测（评审 2026-12-08 的组合场景）。

    只修一样都不够：迁移不绑 `job_id`，读回按三格退回「最新一份」就会拿重测那份顶替；
    光有 `job_id` 匹配而没有迁移，旧那份根本不在历史里。
    """
    from operator_agent.app import host_workflow
    from operator_agent.app.hitl_tools import autonomous_status
    from operator_agent.core import task_journal

    run = _finished_with_spec(tmp_path)
    inputs = _inputs(tmp_path)
    args = dict(adapter=FULL_SPEC['adapter'], warmup=FULL_SPEC['warmup'],
                repeat=FULL_SPEC['repeat'], min_forward_gain_pct=FULL_SPEC['min_forward_gain_pct'])
    bound = _receipt_for(run, inputs)                       # 第 2 轮 keep_reference
    again = _receipt_for(run, inputs, decision='adopt_candidate', action='deliver')
    _stub_driver(monkeypatch, bound)
    tool.accept(run, 2, inputs, **args)                     # 账本里留下这条尝试的 job_id

    status_file = run / 'framework-accept.json'
    status = json.loads(status_file.read_text(encoding='utf-8'))
    journaled = status['receipts'][-1]['attempt_id']
    assert journaled
    # 退回旧格式：只有顶层 receipt（迁移前的落盘形状）
    status.pop('receipts')
    status['receipt'] = bound
    status['receipt_sha256'] = tool._receipt_digest(bound)
    status_file.write_text(json.dumps(status, ensure_ascii=False), encoding='utf-8')

    task_journal.append(run, 'task_closed', outcome='completed')      # 已封账
    _stub_driver(monkeypatch, again)
    tool.accept(run, 2, inputs, **args)                     # 同轮重测 → 触发迁移

    stored = json.loads(status_file.read_text(encoding='utf-8'))
    assert stored['receipts'][0]['migrated_from'] == 'legacy_top_level'
    assert stored['receipts'][0]['attempt_id'] == journaled, '迁移要绑上账本那条 job_id'
    assert stored['receipts'][0]['identity'] == 'journal'
    assert stored['receipts'][-1]['attempt_id'] == '', '封账后的重测不入账'
    for reader in (autonomous_status(run), host_workflow.resume(run, backend='mock')):
        assert reader['framework_decision']['decision'] == 'keep_reference'
        assert reader['framework_receipt']['decision'] == 'keep_reference'
        assert reader['framework_receipt']['receipt_sha256'] == tool._receipt_digest(bound)


def test_an_ambiguous_legacy_history_reports_the_receipt_missing(tmp_path):
    """身份确认不了且同轮有多份记录：报回执缺失，不拿最新那份顶替。"""
    run = _finished_with_spec(tmp_path)
    inputs = _inputs(tmp_path)
    first = _receipt_for(run, inputs)
    second = _receipt_for(run, inputs, decision='adopt_candidate', action='deliver')
    source = first['candidate_source']
    status_file = run / 'framework-accept.json'
    status_file.write_text(json.dumps(dict(
        schema=tool.STATUS_SCHEMA, updated_at=2.0,
        receipts=[
            dict(attempt_id='', verification_round=2, source_hash=source['source_hash'],
                 contract_hash=source['contract_hash'], decision='keep_reference',
                 receipt=first, receipt_sha256=tool._receipt_digest(first),
                 identity='unbound', migrated_from='legacy_top_level'),
            dict(attempt_id='', verification_round=2, source_hash=source['source_hash'],
                 contract_hash=source['contract_hash'], decision='adopt_candidate',
                 receipt=second, receipt_sha256=tool._receipt_digest(second),
                 identity='unbound')]), ensure_ascii=False), encoding='utf-8')

    binding = dict(verification_round=2, source_hash=source['source_hash'],
                   contract_hash=source['contract_hash'])
    assert tool.receipt_for(run, job_id='f' * 32, **binding) is None, '不能拿后来那份顶替'
    # 不给 job_id 的旧调用方仍是「三格取最新」——兼容，不是首选
    assert tool.receipt_for(run, **binding)['decision']['decision'] == 'adopt_candidate'
    # 读回摘要要明说「回执缺失」，而不是静默给一份别的尝试
    summary = tool.receipt_summary(run, binding=dict(binding, job_id='f' * 32))
    assert summary['receipt_missing'] == 'bound_receipt_ambiguous'
    assert 'receipt_sha256' not in summary
