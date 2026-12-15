"""L3 的「怎么量的 / 量的是哪份输入」必须作为事实出现在回执里。

两件以前只存在于代码里的事：

1. **采样协议**：`warmup`/`repeat`/时间预算分散在本地验证器、远端 runner、成对标定三处，
   而回执只有运行时身份（GPU UUID、torch/triton/CUDA 版本）。改一次 `REPEAT_MS_BUDGET`，
   同一个核的 p50 就换了，两份回执却长得一模一样。
2. **输入身份**：远端按 `shape+dtype+seed` 重新生成数组，除非契约拥有输入并把 digest
   核过。于是「计时用的那份」与「判过的那份」在有些路径上是同一份，有些路径上不是 ——
   而回执此前不说自己是哪一种。

这个文件钉住：两格事实都进得了 metrics、两套协议不可混为一谈、schema 只有一处权威。

运行: python3 -m pytest tests/unit/test_l3_protocol_identity.py -q
"""
import ast
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from operator_agent.app import hitl_tools as ht
from operator_agent.core.backend_caps import Cap
from operator_agent.decide import timing_policy
from operator_agent.decide.reference_contract import registered_reference
from operator_agent.decide.remote_input_fidelity import encode_json_inputs
from operator_agent.decide.verifier import (_remote_inputs_identity, _tag_timing,
                                            INPUTS_BYTES, INPUTS_SAME_PROCESS,
                                            INPUTS_SEED_UNVERIFIED, INPUTS_SEED_VERIFIED)
from operator_agent.execute.remote_executor import SSHExecutor
from remote_scripts import run_kernel
from operator_agent.execute.remote_executor import RemoteExecutor

DECL = dict(operator='relu', precision='fp32', request='relu', shapes=[[64, 64]],
            min_speedup=0.1)
CODE = "import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0)\n"
MATMUL = "def kernel(A, B):\n    return (A[:, :, None] * B[None, :, :]).sum(dim=1)\n"


class _Task:
    """只带 `_remote_inputs_identity` 需要的两格。"""

    class constraints:              # noqa: N801 - 模仿 dataclass 的取值方式
        reference_contract = None


def test_local_measurement_declares_its_protocol_and_input_identity(tmp_path):
    run = tmp_path / 'run'
    ht.prepare(dict(DECL), run, host_budget=dict(max_verifications=4, wall_clock_s=60))
    ht.verify(run, CODE, backend='mock', verification_purpose='explore')
    result = json.loads((run / 'verify-1' / 'result.json').read_text(encoding='utf-8'))
    rows = []

    def walk(node):
        if isinstance(node, dict):
            if 'timing_policy' in node:
                rows.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(result)
    assert rows, "L3 的读数里没有 timing_policy —— 采样协议又只留在代码里了"
    policy = rows[0]['timing_policy']
    assert timing_policy.problems(policy) == []
    assert policy['mode'] == timing_policy.MODE_FIXED_COUNTS
    assert rows[0]['inputs_identity'] == INPUTS_SAME_PROCESS


def test_the_two_protocol_modes_are_not_comparable():
    local = timing_policy.local(warmup=2, repeat=5)
    remote = dict(schema=timing_policy.SCHEMA, mode=timing_policy.MODE_TIME_BUDGET,
                  warmup=2, repeat=5, effective_runs=17)
    assert timing_policy.comparable(local, remote) is False, (
        "「固定 5 次」与「按预算折算」被当成同一套协议 —— 这正是分不清 p50 为什么变了的形状")
    assert timing_policy.comparable(local, timing_policy.local()) is True


def test_an_unreported_protocol_is_unknown_not_matching():
    """缺证据 ≠ 相同。三态中间那一位不能塌成 True。"""
    assert timing_policy.comparable(timing_policy.local(), {}) is None
    assert timing_policy.comparable(None, None) is None
    assert "未确立" in timing_policy.describe({})


def test_the_runner_and_the_control_side_share_one_schema():
    """两份 schema 号是同一个握手凭据；抄错一位，两边就各说各话。"""
    from remote_scripts import run_kernel
    assert run_kernel.TIMING_POLICY_SCHEMA == timing_policy.SCHEMA
    policy = run_kernel.timing_policy(10, 30, runs=42, language='triton')
    assert timing_policy.problems(policy) == []
    assert policy['mode'] == timing_policy.MODE_TIME_BUDGET
    assert policy['effective_runs'] == 42


@pytest.mark.parametrize('legacy_receipt', [False, True], ids=['current', 'legacy'])
def test_seeded_ssh_l3_records_the_runner_protocol(tmp_path, monkeypatch, legacy_receipt):
    torch = pytest.importorskip('torch')
    from remote_scripts import run_kernel

    # 运行真实分派和计时路径，在 CPU 上复现请求次数高于采样上限的情形。
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(run_kernel, 'MAX_REPEATS', 7)
    monkeypatch.setattr(run_kernel, '_sample_gpu_idle', lambda: (None, None, [], {}))
    monkeypatch.setattr(run_kernel, 'read_gpu_state', lambda: {})
    monkeypatch.setattr(run_kernel.gpu_claim, 'scan_claims', lambda *args, **kwargs: [])

    class OfflineSSH(SSHExecutor):
        @property
        def capabilities(self):
            return frozenset({Cap.REMOTE_VERIFY, Cap.SAME_DEVICE_BASELINE})

    executor = OfflineSSH(host='offline')
    executor._deployed = True
    monkeypatch.setattr(executor, 'compile', lambda _: True)
    monkeypatch.setattr(executor, 'get_hardware_info', lambda: {'device': 'cpu', 'name': 'offline'})
    exchanges = []

    def rpc(payload):
        request = json.loads(json.dumps(payload, allow_nan=False))
        reply = run_kernel.run_action(request)
        if request['action'] == 'benchmark_with_baselines':
            exchanges.append((request, reply))
            if legacy_receipt:
                reply = {key: value for key, value in reply.items() if key != 'timing_policy'}
        return json.loads(json.dumps(reply, allow_nan=False))

    monkeypatch.setattr(executor, '_ssh_exec_json', rpc)
    monkeypatch.setattr(ht, '_backend', lambda *args, **kwargs: executor)

    run = tmp_path / 'run'
    ht.prepare(dict(operator='matmul', precision='fp32', request='matmul', shapes=[[8, 8, 8]],
                    min_speedup=0.1), run)
    response = ht.verify(run, MATMUL, backend='ssh', host='offline')
    (request, reply), = exchanges
    assert 'inputs_spec' in request and 'inputs' not in request
    assert reply['success'], reply.get('error')
    policy = reply['timing_policy']
    samples = reply['candidate']['runs']
    assert samples == reply['baselines'][reply['baseline_selected']]['runs'] == 7
    assert samples < request['repeat']
    assert policy == timing_policy.local(warmup=request['warmup'], repeat=request['repeat'],
                                         runs=samples)

    evidence = json.loads(Path(response['evidence']).read_text(encoding='utf-8'))
    metrics = next(row['metrics'] for row in evidence['verdicts'] if row['level'] == 'L3')
    assert metrics['inputs_identity'] == INPUTS_SEED_VERIFIED
    report = Path(response['report']).read_text(encoding='utf-8')
    if legacy_receipt:
        assert 'timing_policy' not in metrics
        assert timing_policy.comparable(policy, metrics.get('timing_policy')) is None
        assert '采样协议未确立' in report
    else:
        assert metrics['timing_policy'] == policy
        assert '采样协议：固定次数' in report and '有效 7 轮' in report


def test_exact_l3_reference_uses_the_wire_inputs_when_seed_data_is_present(monkeypatch):
    pytest.importorskip('torch')
    from remote_scripts import run_kernel

    exact = np.ones((8, 8), dtype=np.float16)
    seed = np.zeros_like(exact)
    observed = []

    def observe_reference(_kind, inputs, _contract):
        observed.append(inputs['X'])
        return None, None

    # 隔离依赖 CUDA 的运行时身份读取，观察实际交给参考函数的输入。
    monkeypatch.setattr(run_kernel, 'execution_receipt', lambda _: {})
    monkeypatch.setattr(run_kernel, '_reference_torch', observe_reference)
    run_kernel.run_benchmark_with_baselines(
        CODE, encode_json_inputs({'X': exact}), 'layernorm', precision='fp16',
        reference_contract=registered_reference().content_dict(), preloaded_inputs={'X': seed},
    )
    assert len(observed) == 1
    np.testing.assert_array_equal(observed[0], exact)


def test_xpu_runner_reports_the_fixed_sample_count(monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)

    # 执行 runner 函数，隔离模块导入时的 XPU 缓存和环境初始化。
    path = Path(__file__).resolve().parents[2] / 'remote_scripts' / 'run_kernel_xpu.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    namespace = dict(np=np, os=os, time=time)
    exec(compile(tree, str(path), 'exec'), namespace)

    tensor = dict(shape=[8, 8], dtype='float32', data=np.eye(8).ravel().tolist())
    reply = namespace['run_benchmark_with_baselines'](MATMUL, dict(A=tensor, B=tensor), 'matmul',
                                                      warmup=3, repeat=5, precision='fp32')
    assert reply['success'], reply.get('error')
    assert reply['candidate']['runs'] == reply['baselines'][reply['baseline_selected']]['runs'] == 5
    assert reply['timing_policy'] == timing_policy.local(warmup=3, repeat=5)


@pytest.mark.parametrize('payload,seed_spec,expected', [
    # 2026-12-08 修：`seed_verified` 现在要求正面凭据 `input_seed_used`（内层后端确实发了
    # `inputs_spec` 且远端没报 digest 不匹配）。旧写法只看控制端手里有没有 `seed_spec`，
    # 于是「请求其实传了字节、只是没人盖回退标记」也会被标成 seed_verified。
    (dict(success=True, input_seed_used=True), dict(digest='x'), INPUTS_SEED_VERIFIED),
    (dict(success=True, timing_policy=timing_policy.local(), input_seed_used=True),
     dict(digest='x'), INPUTS_SEED_VERIFIED),
    (dict(success=True, input_seed_fallback=True), dict(digest='x'), INPUTS_SEED_UNVERIFIED),
    (dict(success=True), None, INPUTS_SEED_UNVERIFIED),
    # 关键回归：握着 seed_spec 但回执没有正面凭据 ⇒ 请求走的是字节，不许标 seed_verified
    (dict(success=True), dict(digest='x'), INPUTS_SEED_UNVERIFIED),
    # 凭据与 seed_spec 必须同时在场
    (dict(success=True, input_seed_used=True), None, INPUTS_SEED_UNVERIFIED),
])
def test_the_remote_input_identity_is_read_off_the_receipt(payload, seed_spec, expected):
    assert _remote_inputs_identity(payload, seed_spec, _Task()) == expected


def test_the_facade_forwards_the_seed_so_the_receipt_can_carry_its_credential():
    """门面的 `benchmark_with_baselines` 必须把 `input_seed` 转发给内层。

    2026-12-08 修：旧写法收下这个形参却没往下传，于是内层收不到 seed、请求改走传字节，
    又因为 `input_seed is None` 而不盖 `input_seed_fallback` —— 回执既没有回退标记、
    控制端又还握着 `seed_spec`，`_remote_inputs_identity` 就把「传了字节」标成
    `seed_verified`。`test_seeded_ssh_l3_records_the_runner_protocol` 抓不到它：那条用例
    把 `ht._backend` 换成内层 `SSHExecutor`，绕过了这个门面。
    """
    from operator_agent.execute.remote_executor import RemoteExecutor

    seen = {}

    class _Inner:
        def lock_identity(self):
            return 'fake'

        def benchmark_with_baselines(self, kernel_code, inputs, kernel_type, warmup, repeat,
                                     **kw):
            seen.update(kw)
            return dict(success=True, input_seed_used=True)

    facade = RemoteExecutor(mode='ssh')
    facade._backend = _Inner()
    seed = dict(digest='a' * 64)
    facade.benchmark_with_baselines('code', {}, 'matmul', input_seed=seed)
    assert seen.get('input_seed') == seed, "门面把 input_seed 吞了 —— 内层会改走传字节"
    # 不传时也不许凭空造一个
    seen.clear()
    facade.benchmark_with_baselines('code', {}, 'matmul')
    assert 'input_seed' not in seen


@pytest.mark.parametrize('method', ['benchmark_with_baselines', 'verify_function'])
def test_a_v2_contract_never_takes_the_seed_path(method):
    """v2 契约只走精确字节 —— runner 明写 `fallback forbidden`。

    2026-12-08 修（回归）：补上门面转发后，v2 也会先试 `inputs_spec`。runner 对
    `reference_contract is not None` 要求 `protocol == JSON_PROTOCOL`，拿到的不是
    `input_seed_mismatch` 而是 `ReferenceIdentityError` —— 旧写法只在 mismatch 时回退，
    于是那条拒绝被直接返回、L3 再也走不到精确字节（FP16 LayerNorm v2 计时直接失败）。

    这条钉的是「v2 不试 seed」这个方向本身，不是回退条件：v2 禁止回退是判据，
    扩大回退条件等于绕过它。
    """
    from operator_agent.execute.remote_executor import SSHExecutor

    sent = []

    class _Fake(SSHExecutor):
        def __init__(self):
            self._deployed = True
            self._persistent = False
            self._verified_python = None
            self.platform = 'nvidia'
            self.timeout = 300

        @property
        def capabilities(self):
            return frozenset()

        def deploy(self):
            return True

        def _ssh_exec_json(self, payload):
            sent.append('inputs_spec' if 'inputs_spec' in payload else 'inputs')
            if 'reference_contract' in payload and 'inputs_spec' in payload:
                return {"success": False,
                        "error": "v2 exact inputs / fixed eager baseline required; fallback forbidden"}
            return {"success": True, "baseline_selected": "pytorch_eager", "max_error": 0.0}

    seed = dict(digest='a' * 64)
    inputs = {'X': np.ones((4, 8), dtype=np.float32)}
    v2 = {'profile': 'x'}
    fake = _Fake()
    if method == 'benchmark_with_baselines':
        reply = fake.benchmark_with_baselines('code', inputs, 'layernorm', input_seed=seed,
                                              reference_contract=v2)
    else:
        reply = fake.verify_function('code', inputs, 'layernorm', 1e-5, input_seed=seed,
                                     reference_contract=v2)
    assert sent == ['inputs'], f"v2 却试了 seed 路：{sent}"
    assert reply.get('success') is True, reply
    assert 'input_seed_fallback' not in reply, "v2 从没试过 seed，不许盖回退标记"
    assert 'input_seed_used' not in reply, "v2 不走 seed，不许盖正面凭据"


def test_v2_exact_inputs_are_reported_as_bytes():
    class Task(_Task):
        class constraints:          # noqa: N801
            reference_contract = {'profile': 'x'}
    assert _remote_inputs_identity(dict(success=True), None, Task()) == INPUTS_BYTES


def test_a_backend_that_owns_its_measurement_says_so():
    fixture = _tag_timing({'success': True}, timing_policy.backend_owned(), 'fixture')
    assert fixture['timing_policy']['mode'] == timing_policy.MODE_BACKEND_OWNED
    # 后端自有时不编造轮数
    assert 'effective_runs' not in fixture['timing_policy']

def test_the_report_vocabulary_covers_every_mode():
    """报告层不 import `decide`（层的方向），所以它的词表得**被对照盯住**。

    没有这条，`timing_policy` 加一个模式，报告就会静默把它印成「不认识的协议身份」——
    而那正是「算了没人读」的另一种写法。
    """
    from operator_agent.core import report as report_module
    assert set(report_module._TIMING_MODE_TEXT) == set(timing_policy.MODES)
    for mode in timing_policy.MODES:
        text = report_module._timing_policy_text(dict(schema=timing_policy.SCHEMA, mode=mode,
                                                      warmup=1, repeat=2))
        assert "未确立" not in text, text
    assert "未确立" in report_module._timing_policy_text(dict(schema="other-v9", mode="x"))
