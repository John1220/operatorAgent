"""容差三件事（atol / rtol / rho）必须**冻结进契约**，而不是判定时现查。

背景：L2 的判定式是 `(abs_err > atol) AND (rel_err > rtol)` 且 `matched_ratio >= rho`。
契约里一直只有 `max_error`（它只给 atol 封顶），`rtol` 与 `rho` 是判定时从
`core/tolerance.TOLERANCE_BY_PRECISION` **现查**的。于是：

* 改一次容差表，同一份契约就会被判成另一种结果，而契约 hash 一个字节都没变；
* 两份回执写着同一个 `contract_hash`，其实是在两把尺下判的。

现在契约冻结实际生效的那组数，判定侧优先用冻结值。这个文件钉四件事：
① 新契约带这组数；② 改表时 hash 保持原值，执行入口拒判；③ 老载荷原 hash 仍可复盘；
④ 判定用冻结值而不是当前表。

运行: python3 -m pytest tests/unit/test_contract_tolerance_freeze.py -q
"""
import copy
import json
from pathlib import Path

import pytest

from operator_agent.app import hitl_tools as ht
from operator_agent.core import contract as contract_module
from operator_agent.core import tolerance
from operator_agent.core.backend_caps import Cap
from operator_agent.core.contract import freeze_from_task, load_dict
from operator_agent.core.schemas import Precision
from operator_agent.execute.remote_executor import RemoteExecutor, SSHExecutor
from operator_agent.execute import llm_client
from remote_scripts import run_kernel

DECL = dict(operator='matmul', precision='fp16', request='matmul fp16',
            shapes=[[8, 8, 8]], min_speedup=1.0)


def frozen(**over):
    return freeze_from_task(ht.build_task(dict(DECL, **over)))


def test_a_fresh_contract_carries_the_effective_tolerance():
    c = frozen()
    assert c.tolerance is not None
    atol, rtol, rho = tolerance.effective('fp16', c.max_error)
    assert c.tolerance == dict(atol=atol, rtol=rtol, rho=rho)
    # 落盘可见（否则「冻结了」只是内存里的事）……
    assert c.as_dict()['tolerance'] == c.tolerance
    # ……但**刻意不进 hash**：这组数是 (声明, 判据实现版本) 的函数，而 hash 记的是
    # 「评的是哪份判据内容」。塞进 hash 会让一次容差表升级改写所有历史 run 与预登记
    # 实验的契约身份 —— 那些测量当时确实是在旧的尺下做的。
    assert 'tolerance' not in c.content_dict()


def test_a_table_change_keeps_the_hash_but_is_refused_at_verify(monkeypatch, tmp_path):
    """表换了：**契约身份不动，但这一回合拒绝判定**。

    两头都必须成立，缺一头就是错的：
      * 改 hash ⇒ 历史 run 目录与预登记实验的契约绑定被改写（那些测量是旧尺下做的）；
      * 不拒绝 ⇒ 同一份 run 的两轮在两把尺下判，回执却长得一模一样。
    """
    before = frozen().hash
    run = tmp_path / 'run'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=2, wall_clock_s=60))
    monkeypatch.setitem(tolerance.TOLERANCE_BY_PRECISION, 'fp16', (1e-2, 2e-2, 1.0))
    assert frozen().hash == before, "容差表改变了契约 hash —— 历史契约的绑定会被改写"
    with pytest.raises(ht.ToolError) as caught:
        ht.verify(run, "import numpy as np\ndef kernel(A, B):\n    return A @ B\n",
                  backend='mock')
    assert caught.value.code in ('contract_drift', 'judge_tolerance_drift'), caught.value.code


def test_an_old_payload_without_the_tolerance_field_keeps_its_hash():
    """老载荷（本片之前冻结的）没有这一格 ⇒ 原 hash 必须原样算得出来。

    否则历史 run 目录里的 `contract.json` 会在复盘时被判成「契约漂移」，
    而我们只是**多冻结了一件事**，并没有改它们的判据内容。
    """
    legacy = contract_module.freeze(
        kernel_type='matmul',
        dtype_semantics=contract_module.DTypeSemantics(dtype='fp16'),
        baseline=contract_module.BaselineDef(name='pytorch_eager'),
        shapes=contract_module.ShapeDist(entries=(((8, 8, 8), 1.0),)),
        max_error=1e-5, min_speedup=1.0)
    assert legacy.tolerance is None
    payload = copy.deepcopy(legacy.as_dict())
    assert 'tolerance' not in payload, "老载荷不该凭空长出这一格"
    assert load_dict(payload).hash == legacy.hash


def test_the_l2_ruler_prefers_the_frozen_numbers_over_the_live_table(monkeypatch):
    """判定用冻结值：表在冻结之后被收紧，不该改变这份契约的判定。"""
    c = frozen()
    monkeypatch.setitem(tolerance.TOLERANCE_BY_PRECISION, 'fp16', (1e-6, 1e-6, 1.0))
    assert tolerance.l2_ruler(c.tolerance, 'fp16', c.max_error) == (
        c.tolerance['atol'], c.tolerance['rtol'], c.tolerance['rho'])
    # 老契约（没有冻结值）退回现查，与它冻结时的行为一致。
    assert tolerance.l2_ruler(None, 'fp16', c.max_error) == tolerance.effective('fp16', c.max_error)


def test_frozen_tolerance_applies_only_to_cases_of_the_prepared_precision():
    task = ht.build_task(DECL)
    prepared = freeze_from_task(task).tolerance
    task.constraints.bind_frozen_tolerance(prepared)
    case_task = copy.deepcopy(task)
    case_task.constraints.precision = Precision.FP32
    assert case_task.constraints.frozen_tolerance is None
    assert task.constraints.frozen_tolerance == prepared
    assert 'frozen_tolerance' not in task.to_dict()['constraints']


def test_no_caller_may_declare_a_tolerance():
    """容差是判据，不给开关 —— 连「只收紧」也不给（那会变成第二套判据来源）。"""
    for name in ('atol', 'rtol', 'max_error'):
        assert name in ht.FORBIDDEN_KEYS
        with pytest.raises(ht.ToolError) as caught:
            ht.build_task(dict(DECL, **{name: 1e-2}))
        assert caught.value.code == 'forbidden_parameter'

# 2026-12-08：`operator_repair` 随旧内层循环退役，只剩 verify 这一条。
@pytest.mark.parametrize('operation', ['verify'])
def test_a_run_refuses_a_ruler_that_changed_after_prepare(
        operation, monkeypatch, tmp_path):
    """prepare 之后换了尺（容差表变了）⇒ 这一回合拒绝判定。

    2026-12-08：`legacy` 工作流模式退役，只剩 host 一条路，于是拒绝的**形态**也换了：
    host 路径在 verify 之前先核对「这个目录里的契约是不是按当前判据重新冻结得出来」，
    对不上就是 `contract_drift`（旧路径返回的是 `judge_tolerance_drift` 回包）。
    两边都拒绝，区别只在错误码 —— 而这里守的正是「不许在两把尺下判同一份源码」。
    """
    from operator_agent.execute import llm_client

    run = tmp_path / 'run'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=6, wall_clock_s=60))
    assert json.loads((run / 'contract.json').read_text())['contract']['tolerance']
    monkeypatch.setitem(tolerance.TOLERANCE_BY_PRECISION, 'fp16', (1e-2, 2e-2, 1.0))
    monkeypatch.setattr(llm_client, 'LLMClient',
                        lambda **_: pytest.fail('tolerance drift must stop before model setup'))
    with pytest.raises(ht.ToolError) as caught:
        getattr(ht, operation)(run, 'def kernel(A, B):\n    return A @ B\n', backend='mock')
    assert caught.value.code in ('contract_drift', 'judge_tolerance_drift'), caught.value.code


@pytest.fixture
def offline_nvidia(monkeypatch):
    torch = pytest.importorskip('torch')
    from remote_scripts import run_kernel

    class OfflineSSH(SSHExecutor):
        @property
        def capabilities(self):
            return frozenset({Cap.REMOTE_VERIFY})

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    executor = OfflineSSH(host='offline')
    executor._deployed = True
    monkeypatch.setattr(executor, 'compile', lambda _: True)
    monkeypatch.setattr(executor, 'get_hardware_info', lambda: {'device': 'cpu', 'name': 'offline'})
    facade = RemoteExecutor(mode='ssh', host='offline')
    facade._backend = executor
    monkeypatch.setattr(ht, '_backend', lambda *args, **kwargs: facade)
    return executor, run_kernel.run_action


# 2026-12-08：`legacy` 工作流模式退役，只剩 host 一条路。
#
# `with_frozen=False`（契约载荷里没有冻结容差 ⇒ 退回现查表）是**旧目录**的形态：
# host 任务由 `operator_prepare` 冻结，契约与当前判据逐项对得上才算数，对不上就拒。
# 那条拒判单独用一条用例钉住（见下一个用例），不在这里混进「用哪把尺」的断言。
@pytest.mark.parametrize(('workflow', 'backend', 'with_frozen'), [
    ('host', 'mock', True), ('host', 'ssh', True),
])
def test_verify_uses_the_prepared_ruler_through_numeric_comparison(
        workflow, backend, with_frozen, monkeypatch, tmp_path, request):
    request.getfixturevalue(f'{workflow}_workflow')
    declaration = dict(DECL, precision='fp32', request='matmul fp32')
    code = 'def kernel(A, B):\n    return (A[:, :, None] * B[None, :, :]).sum(1) * 1.0005\n'
    run = tmp_path / 'run'
    budget = dict(max_verifications=2, wall_clock_s=60) if workflow == 'host' else None
    ht.prepare(declaration, run, host_budget=budget)
    path = run / 'contract.json'
    recorded = json.loads(path.read_text(encoding='utf-8'))
    prepared = recorded['contract']['tolerance']
    if not with_frozen:
        del recorded['contract']['tolerance']
        path.write_text(json.dumps(recorded), encoding='utf-8')

    requests = []
    if backend == 'ssh':
        executor, run_action = request.getfixturevalue('offline_nvidia')

        def rpc(payload):
            request = json.loads(json.dumps(payload, allow_nan=False))
            requests.append(request)
            # Force one exact-input fallback to check that the same tolerance survives both requests.
            if 'inputs_spec' in request:
                request = {**request, 'inputs_spec': {**request['inputs_spec'], 'digest': '0' * 64}}
            return run_action(request)

        monkeypatch.setattr(executor, '_ssh_exec_json', rpc)

    make_backend = ht._make_backend
    live_rtol = prepared['rtol'] * 10

    def setup_backend(*args, **kwargs):
        # 漂移检查之后再换表，区分真正使用冻结值和两次查同一张表。
        result = make_backend(*args, **kwargs)
        monkeypatch.setitem(tolerance.TOLERANCE_BY_PRECISION, 'fp32',
                            (prepared['atol'], live_rtol, prepared['rho']))
        return result

    monkeypatch.setattr(ht, '_make_backend', setup_backend)
    response = ht.verify(run, code, backend=backend, host='offline' if backend == 'ssh' else None,
                         stop_after='L2')
    assert response['levels']['L2'] is (not with_frozen), response['verdicts']
    evidence_path = Path(response['evidence'])
    evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
    verdict = next(row for row in evidence['verdicts'] if row['level'] == 'L2')
    expected = {**prepared, 'rtol': prepared['rtol'] if with_frozen else live_rtol}
    assert (verdict['metrics']['atol'], verdict['metrics']['rtol'],
            verdict['metrics']['required_matched_ratio']) == (expected['atol'], expected['rtol'],
                                                              expected['rho'])
    round_contract = evidence['contract']
    assert round_contract['hash'] == recorded['hash']
    assert round_contract['contract'].get('tolerance') == (prepared if with_frozen else None)
    if backend == 'ssh':
        assert 'inputs_spec' in requests[0]
        assert 'inputs' in requests[1]
        assert all(call.get('frozen_tolerance') == (prepared if with_frozen else None)
                   for call in requests)


def test_a_host_task_whose_contract_lost_its_frozen_tolerance_is_refused(monkeypatch, tmp_path):
    """host 任务的契约必须与当前判据**逐项对得上**；对不上就不许判。

    为什么不能像旧目录那样「没有冻结容差就退回现查表」：host 任务是**正在跑的任务**，
    它的契约绑定是这次任务的身份。契约载荷缺了一格还继续判，等于拿一把没登记过的尺
    给这次任务打分，而回包里的契约哈希仍写着另一把。
    """
    run = tmp_path / 'run'
    declaration = dict(DECL, precision='fp32', request='matmul fp32')
    ht.prepare(declaration, run, host_budget=dict(max_verifications=2, wall_clock_s=60))
    path = run / 'contract.json'
    recorded = json.loads(path.read_text(encoding='utf-8'))
    del recorded['contract']['tolerance']
    path.write_text(json.dumps(recorded), encoding='utf-8')
    with pytest.raises(ht.ToolError) as caught:
        ht.verify(run, 'def kernel(A, B):\n    return A @ B\n', backend='mock', stop_after='L2')
    assert caught.value.code == 'contract_drift', caught.value.code


@pytest.mark.parametrize(('field', 'value'), [
    ('rtol', 0.02), ('required_matched_ratio', None), ('max_error', None),
])
def test_ssh_unverified_ruler_is_unknown_and_retry_reverifies(
        field, value, offline_nvidia, monkeypatch, tmp_path):
    executor, run_action = offline_nvidia
    run = tmp_path / 'run'
    ht.prepare(dict(DECL, precision='fp32', request='matmul fp32'), run, host_budget=dict(max_verifications=6, wall_clock_s=60))
    code = 'def kernel(A, B):\n    return (A[:, :, None] * B[None, :, :]).sum(1)\n'

    def incomplete_receipt(payload):
        result = run_action(payload)
        assert result['success'] is True
        if value is None:
            del result[field]
        else:
            result[field] = value
        return result

    monkeypatch.setattr(executor, '_ssh_exec_json', incomplete_receipt)
    refused = ht.verify(run, code, backend='ssh', host='offline', stop_after='L2')
    assert refused['levels']['L2'] is False
    assert refused['route']['route'] == 'hold'
    metrics = next(row['metrics'] for row in refused['verdicts'] if row['level'] == 'L2')
    assert metrics['correctness']['verdict'] == 'unknown'

    monkeypatch.setattr(executor, '_ssh_exec_json', run_action)
    retry = ht.verify(run, code, backend='ssh', host='offline', stop_after='L2')
    assert retry['levels']['L2'] is True, retry['verdicts']


def test_kunlunxin_ssh_uses_its_absolute_threshold(monkeypatch):
    executor = SSHExecutor(host='offline', platform='kunlunxin')
    executor._deployed = True
    requests = []

    def rpc(payload):
        requests.append(payload)
        return {'success': True, 'max_error': 0.0}

    monkeypatch.setattr(executor, '_ssh_exec_json', rpc)
    reply = executor.verify_function('source', {}, 'relu', 1e-5, precision='fp32',
                                     frozen_tolerance=dict(atol=1e-5, rtol=1e-4, rho=1.0))
    assert reply['success'] is True
    assert requests[0]['max_error'] == 1e-5
    assert 'frozen_tolerance' not in requests[0]
