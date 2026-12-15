"""2026-12-07 逐条修掉的四个缺陷，各留一条能红的守卫。

四条都不是「代码不好看」，是**会让回执说谎**：数值少算一项、检查与测量读两份字节、
MCP 掉线、设备身份指错卡。所以每条都钉在「撤销修复就会红」的那一面上。
"""
import hashlib
import io
import json
import pathlib
import tempfile

import pytest

from operator_agent.app import framework_accept as tool
from operator_agent.app import hitl_tools as ht
from operator_agent.app import mcp_server
from operator_agent.framework import from_run, model_forward

DECL = dict(operator='softmax', precision='fp32', request='softmax fp32',
            shapes=[[8, 5]], min_speedup=0.1)
NUMPY_SOFTMAX = ("import numpy as np\n"
                 "def kernel(X):\n"
                 "    e = np.exp(X - X.max(axis=-1, keepdims=True))\n"
                 "    return e / e.sum(axis=-1, keepdims=True)\n")


def _evidence(tmp_path):
    run = tmp_path / 'run'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=3, wall_clock_s=120))
    ht.verify(run, NUMPY_SOFTMAX, backend='mock', stop_after='L2')
    return run


def _inputs(tmp_path, payload=None):
    path = tmp_path / 'inputs.json'
    path.write_text(json.dumps(payload or dict(
        model=dict(device='cpu', embed_dim=8, classes=5, seed=3),
        batches=[dict(x=[[0.25] * 8, [-0.4] * 8])])), encoding='utf-8')
    return path


# ---------------------------------------------------------------- ① MCP 不能掉线

def test_an_unmapped_exception_is_a_receipt_not_a_dead_connection(tmp_path):
    """拼错的适配器工厂名抛 `AttributeError`。它以前直接穿出 `serve()`，进程退出。

    这一条**故意不按异常类型写**：上一轮按类型枚举（AssertionError / ImportError /
    RuntimeError）修过一次，第二次换了个 `AttributeError` 又漏。兜底必须兜全部。
    """
    tool._import_driver  # noqa: B018 — 只为确认入口存在
    run = _evidence(tmp_path)
    inputs = _inputs(tmp_path)
    requests = [
        dict(jsonrpc='2.0', id=1, method='ping'),
        dict(jsonrpc='2.0', id=2, method='tools/call', params=dict(
            name='operator_framework_accept',
            arguments=dict(run_dir=str(run), verification_round=1, inputs=str(inputs),
                           adapter='operator_agent.framework.adapters.softmax_head:no_such_factory'))),
        dict(jsonrpc='2.0', id=3, method='ping'),
    ]
    out = io.StringIO()
    mcp_server.serve(io.StringIO(''.join(json.dumps(row) + '\n' for row in requests)), out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [row['id'] for row in replies] == [1, 2, 3], 'MCP 主循环被打断了'
    error = json.loads(replies[1]['result']['content'][0]['text'])
    assert error['error'] == 'framework_execution_failed'
    assert error['exception_type'] == 'AttributeError'


def test_a_missing_non_torch_module_is_also_a_receipt(tmp_path, monkeypatch):
    """非 torch 的 ImportError 也必须变成回执。

    踩过两次：第一次 `raise` 甩出去（修 #5 时写错），验证的正是**老契约**那条路径 ——
    `benchmarks.drivers.adapters.*` 在纯安装环境里就是 `ModuleNotFoundError`。
    「缺 torch」与「缺别的模块」修复动作不同，但两者都**不许**把服务打死。
    """
    from operator_agent.framework import from_run as driver
    run = _evidence(tmp_path)
    monkeypatch.setattr(driver, 'load_candidate', lambda run_dir, round_number: object())
    monkeypatch.setattr(driver, 'run_from_source', lambda *a, **k: (_ for _ in ()).throw(
        ModuleNotFoundError("No module named 'benchmarks.drivers'", name='benchmarks.drivers')))
    with pytest.raises(ht.ToolError) as caught:
        tool.accept(run, 1, _inputs(tmp_path),
                    adapter='benchmarks.drivers.adapters.softmax_head:make')
    assert caught.value.code == 'framework_execution_failed'
    assert caught.value.extra['exception_type'] == 'ModuleNotFoundError'


# ------------------------------------------------- ② CLI 与服务端执行同一份判据

def test_the_cli_enforces_the_frozen_criteria_like_the_tool_does(tmp_path):
    """CLI 以前自己拼一条链，`_check_framework_contract` 只有 MCP 那条路会调。

    实测过：同一份冻结门槛 2%，MCP 拒判、CLI 照样出决定。判据只允许有一个执行点。
    """
    run = tmp_path / 'run'
    ht.prepare(dict(DECL, framework_accept=dict(
        adapter='operator_agent.framework.adapters.softmax_head:make',
        baseline='torch.nn.functional.softmax', warmup=5, repeat=30,
        min_forward_gain_pct=2)), run, host_budget=dict(max_verifications=3, wall_clock_s=120))
    ht.verify(run, NUMPY_SOFTMAX, backend='mock', stop_after='L2')
    inputs = _inputs(tmp_path)
    code = from_run.main(['--run-dir', str(run), '--verification-round', '1',
                          '--inputs', str(inputs), '--adapter',
                          'operator_agent.framework.adapters.softmax_head:make',
                          '--min-forward-gain-pct', '1', '--warmup', '5', '--repeat', '30'])
    assert code == 2


# ------------------------------------------------ ③ 检查与测量必须读同一份字节

def test_the_bytes_that_were_checked_are_the_bytes_that_get_measured(tmp_path, monkeypatch):
    """TOCTOU：检查读一遍、驱动再读一遍，中间被换掉就没人发现。

    实测过：检查时 `12f3c278…`、测量时 `b57f2977…`，回执照样返回。现在清单只读一次，
    同一份字节既进哈希也进测量。
    """
    run = _evidence(tmp_path)
    inputs = _inputs(tmp_path)
    original = inputs.read_bytes()
    swapped = json.dumps(dict(model=dict(device='cpu', embed_dim=8, classes=5, seed=3),
                              batches=[dict(x=[[9.0] * 8, [9.0] * 8])])).encode()

    seen = {}

    def load(run_dir, round_number):
        return object()

    def measure(source, path, **options):
        # 模拟「检查之后、测量之前」文件被换掉：测量方若自己再读，会读到 swapped。
        inputs.write_bytes(swapped)
        seen['bytes'] = options.get('inputs_bytes')
        return dict(schema='operator-v09-framework-decision-v1', candidate_source={},
                    candidate=dict(inputs_sha256=hashlib.sha256(original).hexdigest()),
                    decision=dict(decision='keep_reference'),
                    next_action=dict(action='optimize'), measurement={})

    from operator_agent.framework import from_run as driver
    monkeypatch.setattr(driver, 'load_candidate', load)
    monkeypatch.setattr(driver, 'run_from_source', measure)
    from operator_agent.app.hitl_tools import ToolError
    try:
        tool.accept(run, 1, inputs)
    except ToolError:
        pass
    assert seen['bytes'] == original, '测量读到的不是被核对过的那份字节'


def test_the_paired_driver_prefers_the_given_bytes(tmp_path, monkeypatch):
    """`inputs_bytes` 真的被用上（而不是收下就丢）—— 直接量驱动那一层。

    做法：把磁盘读取变成「一读就炸」，再喂一份合法字节。驱动若还去读文件，炸出来的是
    自定义异常；炸出别的（缺适配器等）说明它读的是我们给的那份 —— 正是要的。
    """
    class ReadAgain(Exception):
        pass

    inputs = _inputs(tmp_path)
    raw = inputs.read_bytes()
    monkeypatch.setattr(pathlib.Path, 'read_bytes',
                        lambda self: (_ for _ in ()).throw(ReadAgain()))
    with pytest.raises(Exception) as caught:
        model_forward.run_paired_acceptance(lambda *a, **k: None, inputs,
                                            warmup=0, repeat=1, inputs_bytes=raw)
    assert not isinstance(caught.value, ReadAgain), '驱动又去读了一遍清单文件'


# ------------------------------------------------------- ④ 整层必须真的算投影

def test_forward_runs_the_input_projection_every_time():
    """`forward` 以前复用单核阶段的缓存，于是「整层」那几次计时里投影一次都没跑。

    实测：一次成对测量里 forward 调 14 次、投影只执行 2 次（每臂一次，都在 kernel 阶段）。
    两臂都少算同一项，比值还能看，但 `forward_p50` 这个名字就是错的。
    """
    import torch
    from operator_agent.framework.adapters.softmax_head import SoftmaxHead

    counts = {'proj': 0}
    original = SoftmaxHead._project

    def counting(self, batch):
        counts['proj'] += 1
        return original(self, batch)

    SoftmaxHead._project = counting
    try:
        manifest = dict(model=dict(device='cpu', dtype='float32', embed_dim=8, classes=5, seed=3))
        head = SoftmaxHead('reference', manifest)
        batch = dict(x=[[0.25] * 8, [-0.4] * 8])
        head.kernel(batch)          # 单核：填缓存
        before = counts['proj']
        for _ in range(3):
            head.forward(batch)     # 整层：每次都该重算投影
        assert counts['proj'] - before == 3, 'forward 又在吃 kernel 阶段的缓存'
    finally:
        SoftmaxHead._project = original


def test_the_kernel_timing_still_excludes_the_projection():
    """修①不能把单核那条也带歪：kernel 仍然只量 softmax（投影在预热阶段算过一次）。"""
    from operator_agent.framework.adapters.softmax_head import SoftmaxHead

    manifest = dict(model=dict(device='cpu', dtype='float32', embed_dim=8, classes=5, seed=3))
    head = SoftmaxHead('reference', manifest)
    batch = dict(x=[[0.25] * 8, [-0.4] * 8])
    head.kernel(batch)
    cached = head._logits_cache[id(batch)]
    head.kernel(batch)
    head.kernel(batch)
    assert head._logits_cache[id(batch)] is cached, 'kernel 阶段应该复用同一份投影'


# ------------------------------------------------------------ ⑤ 设备身份与同步

@pytest.mark.parametrize('identity,expected', [
    ({'device': 'cuda:1'}, 1),
    ({'device': 'cuda:0'}, 0),
    ({'device': 'cuda'}, None),
    ({'device': 'cpu'}, None),
    ({'device': None}, None),
    ({}, None),
])
def test_the_declared_index_is_read_from_the_adapter_not_the_process(identity, expected):
    """多卡可见时，`torch.cuda.current_device()` 与本臂实际所在的卡是两件事。

    回执里「两臂同卡」读的就是这一格 —— 拿进程当前设备去填，等于拿别人的卡给自己作证。
    """
    assert model_forward._declared_gpu_index(identity) == expected

# ------------------------------------------------ ⑥ 缺证据不许被报成收益

def test_two_bare_latency_records_are_not_comparable():
    """两边都缺身份项时，`None == None` 不是「可比」。

    实测复现：只有两条延迟的记录，`parent_comparable=true` 且「改善 50%」。缺证据不是证据。
    """
    from operator_agent.app import host_workflow as hw

    left = dict(median_time_ms=1.0)
    right = dict(median_time_ms=0.5)
    comparable, reasons = hw._performance_comparable(left, right)
    assert comparable is False
    assert reasons == ['performance_identity_missing']


def test_the_improvement_needs_a_comparable_pair():
    from operator_agent.app import host_workflow as hw

    planned = dict(parent_verification_round=1, parent_source_hash='p' * 64)
    records = [
        dict(id=1, source_hash='p' * 64, purpose='explore', status='completed',
             performance=dict(median_time_ms=1.0)),          # 只有延迟，缺身份
        dict(id=2, source_hash='c' * 64, purpose='explore', status='completed',
             performance=dict(median_time_ms=0.5)),
    ]
    result = dict(round=2, verdicts=[], host_task=dict(records=records))
    comparison = hw._l3_comparison(planned, records, result)
    assert comparison['parent_comparable'] is False
    assert comparison['parent_delta_pct'] is None
    assert comparison['is_current_best'] is False, '比较失败时不许凭耗时置「当前最好」'


def test_the_device_kind_comes_from_the_adapter(tmp_path):
    """GPU 主机上跑声明 CPU 的适配器，不许被记成「卡 0」。"""
    assert model_forward._declared_device_kind({'device': 'cpu'}) == 'cpu'
    assert model_forward._declared_device_kind({'device': 'cuda:1'}) == 'cuda'
    assert model_forward._declared_device_kind({'device': 'xpu'}) == 'unknown'
    assert model_forward._declared_device_kind({}) == 'unknown'


# ------------------------------------------------ ⑦ 远端口径：回执必须认本地证据

def test_a_remote_receipt_for_other_evidence_is_refused(tmp_path, monkeypatch):
    """远端跑的是什么，不能只凭它自己说。

    做法：`backend=ssh` 时把远端调用换成一个「测了别的证据」的回执，必须拒。
    """
    from operator_agent.framework import remote

    run = _evidence(tmp_path)
    inputs = _inputs(tmp_path)
    monkeypatch.setattr(remote, 'run_remote', lambda **options: dict(
        candidate_source=dict(source_hash='f' * 64, contract_hash='0' * 64),
        candidate=dict(), decision=dict(decision='adopt_candidate'), measurement={}))
    with pytest.raises(ht.ToolError) as caught:
        tool.accept(run, 1, inputs, adapter='operator_agent.framework.adapters.softmax_head:make',
                    backend='ssh', host='some-host')
    assert caught.value.code == 'framework_evidence_mismatch'


def test_a_matching_remote_receipt_is_accepted_and_journaled(tmp_path, monkeypatch):
    """哈希对得上就走完：回执返回、决定入账。"""
    from operator_agent.framework import from_run as driver
    from operator_agent.framework import remote
    from operator_agent.core import task_journal

    run = _evidence(tmp_path)
    inputs = _inputs(tmp_path)
    source = driver.load_candidate(run, 1)
    monkeypatch.setattr(remote, 'run_remote', lambda **options: dict(
        schema='operator-v09-framework-decision-v1',
        candidate_source=dict(source_hash=source.source_hash,
                              contract_hash=source.contract_hash),
        candidate=dict(inputs_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest()),
        decision=dict(decision='keep_reference', reasons=[]),
        next_action=dict(action='optimize'), measurement={}))
    receipt = tool.accept(run, 1, inputs,
                          adapter='operator_agent.framework.adapters.softmax_head:make',
                          backend='ssh', host='some-host')
    assert receipt['decision']['decision'] == 'keep_reference'
    assert task_journal.latest_framework_decision(run) is not None


def test_a_remote_receipt_reports_local_paths_and_keeps_what_the_remote_said(tmp_path,
                                                                           monkeypatch):
    """回执里的证据路径必须是**本机**那份。

    远端回执里 `run_dir` 是那台机器上的 `/tmp/...`。逐字沿用会得到一个「验收标准说的
    那个 run_dir 里查不到东西」的回执；改成远端那份 / 本地这份都留，谁也不覆盖谁。
    """
    from operator_agent.framework import from_run as driver
    from operator_agent.framework import remote

    run = _evidence(tmp_path)
    inputs = _inputs(tmp_path)
    source = driver.load_candidate(run, 1)
    monkeypatch.setattr(remote, 'run_remote', lambda **options: dict(
        schema='operator-v09-framework-decision-v1',
        candidate_source=dict(source_hash=source.source_hash,
                              contract_hash=source.contract_hash,
                              run_dir='/tmp/operator-framework-run-1/evidence',
                              evidence_dir='/tmp/operator-framework-run-1/evidence/verify-1'),
        candidate=dict(inputs_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest()),
        decision=dict(decision='keep_reference', reasons=[]),
        next_action=dict(action='optimize'), measurement={}))
    receipt = tool.accept(run, 1, inputs,
                          adapter='operator_agent.framework.adapters.softmax_head:make',
                          backend='ssh', host='some-host', cuda_visible_devices='7')
    assert receipt['candidate_source']['run_dir'] == str(source.run_dir)
    assert receipt['candidate_source']['evidence_dir'] == str(source.evidence_dir)
    assert receipt['remote']['reported']['run_dir'] == '/tmp/operator-framework-run-1/evidence'
    assert receipt['remote']['cuda_visible_devices'] == '7'
