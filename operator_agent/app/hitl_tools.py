"""HITL 工具壳：把判定层包成「一次一回合」的两个动作

为什么有这一层（`docs/dsh-plugin-evaluation.md` §7.3 / §9.5）：

本仓曾经有过一个 `Conductor` —— **无人值守**的确定性编排器, 一次调用跑完分钟~小时级的整段。
2026-12-08: 它随旧内层循环退役, 现在只剩 host 一条路（写核由外层模型做）。
而「前期 HITL（人看得见每一步、能干预）」要的是另一种驱动方式：**外层每一回合只做一件事**，
人（或外层的模型）看到判定再决定下一步。

所以这一层只暴露两个动作，且都**只做判定、不做编排**：

    prepare(declaration, run_dir) -> 一份冻结契约 + 契约自带的输入 + 可复算的身份
    verify(run_dir, code, stop_after=...) -> 正交判定 + 处方 + 一份报告

三条设计纪律（都是被前面的实测逼出来的，见 §9.5）：

1. **不经过编排层**：只用 `IntentParser` / `freeze_from_task` / `Verifier` /
   `failure_route.classify` / `report.write_report`。旧内层循环一行都不碰。
2. **处方与资格必须并列**：`failure_route.classify` 不读资格位（实测接缝），
   所以这里算一个 `conflict` 字段 —— 处方说「去搜索/算一轮」而资格说这个数不能驱动
   任何后果时，`action` 改成 `hold_for_measurement`，并给出人话的下一步。
   判定语义**不改**（`classify` 仍按它自己的口径判），改的是**呈现与建议**。
3. **不猜**：没有 `shapes` 就拒绝 prepare（契约拥有输入是这一层的前提）；后端只接线
   `mock`，其余显式失败，不静默降级。

安全面：参数走白名单（§6.3）。`max_error`、任何「跳过/放行/关库」类字段都**不在**
白名单里 —— 一旦出现，`ToolError('forbidden_parameter')`。
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from ..core.backend_caps import Cap
from ..core.contract import freeze_from_task
from ..core.task_declaration import (ALLOWED_DECLARATION_KEYS, DECLARATION_SCHEMA,
                                     DeclarationError, complexity_of, field_state,
                                     hardware_profile, parse_declaration, precision_of)
from ..decide.failure_route import Route, classify
from ..generate.generation_spec import generation_spec_identity
from ..generate.generation_context import candidate_summary
from ..core.run_contract import code_hash, protocol_identity
from ..app.intent_parser import IntentParser
from ..core.report import build_report
from ..core.run_layout import write_once_artifact
from ..decide.tool_evidence import RoundEvidence, verification_data
from ..decide import verdict_cache
from ..core.execution_audit import install_level_recorder
from ..core.schemas import (ConstraintSpec, KernelArtifact, SourceSpec, TargetSpec,
                      TaskSchema, VerificationLevel, VerificationResult)
from ..decide.verifier import Verifier
from ..execute.fake_backend.config import tool_context
from ..execute.host_task_budget import FINAL_SELECTION_SCHEMA

#: 工具面的契约版本。**加/删工具或改回包形状就要 +1** —— 外层宿主会把这个数记进
#: 自己的配置与报告，同一份 `tool_version` 必须指同一套语义。
#: 2: 新增 `operator_bench`（探索级批量测量；回包刻意不含裁决字段）。
#: 3: `verify`/`repair` 的回包多了 `candidate_origin`（`repair` 另有
#:    `final_candidate_origin`）—— 候选来源的**归因格**，不进判据。
#: 4: repair 返回统一候选摘要、最终源码哈希，完整记录保存在 evidence。
#: 5: run 使用有限任务预算，status 返回预算用量、配置及停止原因。
#: 6: verify/repair/bench 独立留存原始源码与完整判定，回包引用不可覆盖的 evidence。
#: 7: invocation 绑定的取消入口、取消终态与可中断的 MCP 长调用。
#: 8: 资源预检按明确共享存储证据裁决，L1 保留未知/来源，不再从逻辑 tile 猜物理占用。
#: 9: repair 有限任务预算、独立模型/验证账本和监督截止；新增阶段/usage 审计元数据。
#: 10: 显式 fake 后端、run 场景/模型配置与 test_only 执行上下文。
#: 11: host workflow 的领域材料、跨调用验证预算和预留的独立终评。
#: 12: 宿主模型预算政策、收据与不重置原任务的恢复入口。
#: 13: `operator_prepare` 的 `operator` / `precision` 变成**必填**（判据层不再从
#:     `request` 推关键词）；新增 `operator_normalize`；`request` 降级为审计字段。
#: 14: host 模式新增 `operator_profile`：有界 NCU 采集、独立预算与 GPU 租约互斥。
#: 15: final 默认采用账本推荐源码；显式 override 与选择/交付投影随 journal 快照落账。
#: 16: 宿主支持 seed_source/preflight_receipt、全形状 L3 与调用感知 GPU 租约。
#: 17: GPU 通配租约升级为实测 UUID；optimize 上下文固化跨轮实验记录。
#: 工具契约号。**18/19/20 属于已经发出去的三个 npm 工件**（0.2.8/0.2.9/0.2.10，
#: 见 CHANGELOG 的重建说明）：它们的源码改动在本树里并不存在，所以本树不假装能复现
#: 那几个身份。21 是本树自己的一版 —— 它新增了 `operator_framework_accept`，
#: 一个 18/19/20 都没有的工具。
#: 22: `operator_prepare` 新增可选 `framework_accept` 判据块（声明了 ⇒ 进契约 hash）；
#:     `operator_framework_accept` 的运行时参数与冻结判据不符 ⇒ `framework_contract_drift`
#:     拒判。未声明 ⇒ 沿用运行时参数（向后兼容，老契约 hash 一字不变）。
#: 23: `framework_accept` 块再加 `inputs_sha256`（输入清单哈希，测量前核对）与 `baseline`
#:     （参考臂实现身份，测量后核对参考回执）；两者声明了同样进 hash、不符同样拒判。
#: 24: `operator_prepare` 新增可选 `framework_inputs`（把框架输入清单在准备时就封进
#:     run_dir，声明了 `inputs_sha256` 时必须对得上）；`operator_framework_accept` 改为
#:     上传/测量**封存那份**字节，并在入账前核对回执报出的输入哈希。
#: 25: **退役旧内层循环**（2026-12-08）：`operator_run` / `operator_repair` /
#:     `operator_bench` 从工具面删除，`legacy` 工作流模式退役。写核回到外层模型 ——
#:     详见 docs/architecture/legacy-loop-retirement-20261208.md。
#: 26: 增加可选的 `operator_repro_observe` 与 `operator_repro_export`，在原 host 任务
#:     内按失败验证轮次调查数值差异并导出可复验的回归测试。
#: 27: 增加 `operator_training_repro_export`，从冻结的训练快照导出单卡梯度回归包。
#: 30: operator_profile 支持扩展指标，operator_context 支持采样分页、预登记和父子报告比较。
#: 31: operator_profile 增加独立 NSYS 时间线采集。
#: 33: operator_prepare 增加 attention_tail 和受预算限制的 attention_experiments。
#: 34: 可选固定候选清单、按封存证据直接终评、精简恢复回执。
#: 35: prepare 在落盘前校验起点，支持冻结验证上限，识别融合 LayerNorm 的显式默认语义。
#: 36: L2 的候选 JIT 编译错误按源码定位，repair 增加已核验的编译位置或数值分组。
#: 37: 融合 LayerNorm 核对公式中的 eps，新 FP16 Attention 统一冻结九例。
#: 38: 可选的单形状 Triton 自主搜索策略与终评保护。
TOOL_VERSION = 38

SEED_SCHEMA = 'operator-seed-v1'
SEED_MAX_BYTES = 256 * 1024
PREFLIGHT_SCHEMA = 'noise-preflight-v1'
PREFLIGHT_MAX_BYTES = 64 * 1024
PREFLIGHT_GPU_UUID = re.compile(
    r'^(?:MIG-)?GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$')

#: 允许进 `declaration` 的键（§6.3 的白名单）。**没列在这里的一律拒绝** ——
#: 「先收下、以后再判断」是这一层最不能有的形状：它等于给未来开了一个没说出口的口子。
#: 声明白名单的**唯一权威**在 `core.task_declaration`。工具层再抄一份就是第二张会漂
#: 的表 —— 「工具说收 A、实现只认 B」正是这次要治的病。这里只做别名，语义在 core：
#:
#:   request        自然语言请求（必填）——**只进产物与审计，不参与判据推导**
#:   shapes         形状分布（必填）：matmul 是 [M,N,K]，逐元素/归一化是 [M,N]
#:   operator       算子类型（必填，闭合词表）——不再从 request 的关键词推断
#:   precision      精度（必填，fp32/fp16）——同上，不再从 request 推断
#:   hardware       默认 mock_gpu
#:   dsl            默认 python
#:   min_speedup    性能门槛（任务级决定，§10.2 同款）
#:   required_caps  执行侧必须有的能力（如 real_device）
#:   framework      默认 pytorch
#:   complexity     默认 medium（**成文默认**，不再是关键词推断的复杂度）
#:   schema_version 声明版本；认不出的版本直接拒绝
#:   notes          人给的备注，只进产物不进判据
#:   framework_accept 可选框架验收判据块；声明了 ⇒ 进契约 hash，accept 运行时参数须与它一致
ALLOWED_KEYS = ALLOWED_DECLARATION_KEYS

#: 明确禁止的键。列出来是为了让拒绝**可归因**（而不是只说「未知键」）：
#: 这些每一个都对应本仓「不许有开关」的清单（设计 §3.5 / §6.3）。
FORBIDDEN_KEYS = {
    "max_error": "容差是判据，不许由调用方放宽（§3.5 / §6.3）",
    "atol": "同 max_error",
    "rtol": "同 max_error",
    "skip_anticheat": "反作弊是安全不变量，没有开关",
    "require_double_confirm": "长期记忆的独立确认是**无条件**的（I79），不许配置",
    "skip_remeasure": "同上",
    "kernel_db": "语料库落点不是本工具的参数",
    "failure_db": "失败库落点不是本工具的参数",
    "disable_logging": "日志是安全不变量",
    "failure_gate": "失败门阈值不是本工具的参数",
}

#: 已接线的后端。`mock` = 控制机 numpy（最快、最诚实）；`local` = LocalExecutor（本机 CPU，
#: **没有输入回读协议** ⇒ 带正确性套件的任务 L2 会如实判 unknown，不要读成「候选错了」）；
#: `ssh` = 真机，需要 host（或 `~/.ssh/config` 别名）与网络。
#: 后端名词表的唯一真源在执行层（`remote_executor.BACKENDS`）。
from ..execute.remote_executor import BACKENDS as _BACKENDS
_STOP_AFTER = {"L1": VerificationLevel.L1_COMPILE,
               "L2": VerificationLevel.L2_FUNCTION,
               "L3": VerificationLevel.L3_PERFORMANCE}

#: 候选来源（**闭合词表**）。判定层看不出源码是谁写的 ⇒ 这一格只能由调用方声明；
#: 但「没声明」本身是要记的事实，所以缺省值是 `undeclared` 而**不是省略这一格** ——
#: 省略就等于把「这个核走了哪条路」重新变成猜（`docs/design/hitl-generation-boundary.md` §4）。
#:
#: ⚠️ 它**不是判据**：任何取值都不改 `levels`/`route`/`eligibility`/`conflict`/`passed`，
#: 也不进契约（`prepare` 按 `unknown_parameter` 拒收，所以它不可能影响 `contract_hash`）。
#: 声明式的归因只和调用方的诚实一样可靠 —— 它治的是「看不见」，不治「说谎」。
CANDIDATE_ORIGINS = ("outer", "inner_fixer", "inner_coder")
#: 未声明时记进回包与报告的值。
UNDECLARED_ORIGIN = "undeclared"
#: 失败**状态**分组里那个「归不出来」的桶名。它**故意**不是 `failure_route` 里的
#: 任何一档 (compile / numeric / performance / infra / silent): 归不出来是「没归类」,
#: 不是「某一类」。单点定义, 别处只引用。
FAILURE_STATE_UNCLASSIFIED = "unclassified"
#: 一轮最多记多少处**失败身份** (形状 + 套件用例)。
#:
#: 为什么要有界: 一份套件可以有很多用例 (边界策略 `max_cases` 上限 512), 而核可能
#: 在其中**每一个**上都挂 —— 那时这一轮会写出几百条记录, 而工具回包 (钉着 < 12 KB)
#: 里那几行也会跟着涨 (一行约 190 字节)。默认套件只有 12–15 个用例, 所以 16 覆盖
#: 了现实里的全部; 超出的**数着但不写**, 并在回包里报出「记了几处、还剩几处」。
MAX_FAILURE_IDENTITIES_PER_ROUND = 16
_PROFILE_DTYPE_BYTES = {'fp16': 2, 'float16': 2, 'bf16': 2, 'bfloat16': 2,
                        'fp32': 4, 'float32': 4, 'int8': 1, 'int32': 4, 'int64': 8}


def _origin_of(value: Any) -> str:
    """把调用方给的来源收敛成词表里的一个值；不在词表里就拒（**可归因地**拒）。"""
    if value is None or value == "":
        return UNDECLARED_ORIGIN
    if value not in CANDIDATE_ORIGINS:
        raise ToolError(
            "unknown_candidate_origin",
            f"candidate_origin 只能是 {' / '.join(CANDIDATE_ORIGINS)} 之一"
            f"（或省略 = {UNDECLARED_ORIGIN}）；收到 {value!r}")
    return str(value)



#: 回给外层的 metrics 只留这几项 —— 把整份 metrics 丢出去会让「读哪个数」变成猜。
_METRIC_KEYS = (
    "max_error", "max_rel_error", "matched_ratio", "compared_elements",
    "first_bad_index", "coverage", "reference_nonfinite",
    "speedup_vs_baseline", "gflops", "mode", "median_time_ms",
    "baseline_type", "baseline_time_ms", "baseline_reused", "gpu_util_pct",
    "measurement_validity", "measurement_l3_pass_refused",
    "measurement_can_gate", "measurement_validity_reasons",
    "static_guards", "ruler_broken", "benchmark_contaminated",
    "test_only", "evidence_kind", "gpu_acceptance", "performance_evidence",
)


class ToolError(ValueError):
    """可归因的拒绝。`code` 是给机器读的稳定 token，`detail` 是给人读的原话。"""

    def __init__(self, code: str, detail: str = "", *, extra: Optional[dict] = None):
        self.code = code
        self.detail = detail or code
        # `extra` 是**给机器读的结构化补充**：缺哪些字段、哪些不受支持、哪些取了默认值。
        # 此前这些只折进 `detail` 那句中文里，宿主只能正字串 —— 而它本来就是结构化的，
        # 折成文本等于要求每个调用方另写一个解析器。
        self.extra = dict(extra or {})
        super().__init__(f"{code}: {self.detail}")

    def as_dict(self) -> dict:
        payload = {"ok": False, "error": self.code, "detail": self.detail}
        payload.update(self.extra)
        return payload


# ── 小工具 ────────────────────────────────────────────────────────────────
def _quiet(fn, *args, **kwargs):
    """跑一次判定，把库里的 stdout 收进缓冲区。

    判定层（`Verifier` / `IntentParser`）是**按人盯屏幕**写的，会给 stdout 打进度。
    这一层要保证 **stdout 只有一行 JSON**，所以进度必须被收走 —— 收走的不是日志，
    它会写进 run 目录（`verify-N.log`），只是不占 stdout。
    """
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        value = fn(*args, **kwargs)
    return value, buf.getvalue()


def _write_json(path: Path, payload: Any) -> None:
    """原子写（先写临时文件再 rename）：半份 JSON 比没有更糟。"""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
                   encoding="utf-8")
    os.replace(tmp, path)


def _check_keys(declaration: dict) -> None:
    if not isinstance(declaration, dict):
        raise ToolError("bad_declaration", "declaration 必须是一个对象")
    bad = sorted(k for k in declaration if k in FORBIDDEN_KEYS)
    if bad:
        raise ToolError(
            "forbidden_parameter",
            "; ".join(f"{k}: {FORBIDDEN_KEYS[k]}" for k in bad))
    unknown = sorted(k for k in declaration if k not in ALLOWED_KEYS)
    if unknown:
        raise ToolError("unknown_parameter",
                        f"不认识的键 {unknown}；允许的是 {sorted(ALLOWED_KEYS)}")
    request = declaration.get("request")
    if not isinstance(request, str) or not request.strip():
        raise ToolError("request_required", "declaration.request 必须是非空字符串")
    if not declaration.get("shapes"):
        # 不猜：契约拥有输入是这一层的前提；没有声明就没有「评的是哪组输入」。
        raise ToolError("shapes_required",
                        "必须声明 shapes —— 这一层不接受「输入由调用方临时给」的形态")


def _shapes(declaration: dict) -> tuple:
    raw = declaration.get("shapes")
    out = []
    for item in raw:
        if isinstance(item, (str, bytes)) or not isinstance(item, Iterable):
            raise ToolError("bad_shapes", f"shapes 里每一项必须是整数序列，实际 {item!r}")
        try:
            dims = tuple(int(d) for d in item)
        except (TypeError, ValueError) as exc:
            raise ToolError("bad_shapes", f"{item!r} 读不出整数维度: {exc}") from exc
        if any(d < 0 for d in dims):
            raise ToolError("bad_shapes", f"{item!r} 有负维度")
        out.append(dims)
    if not out:
        raise ToolError("shapes_required", "shapes 不能为空")
    return tuple(out)


def _required_caps(declaration: dict) -> tuple:
    raw = declaration.get("required_caps") or ()
    caps = []
    for name in raw:
        try:
            caps.append(Cap(str(name)))
        except ValueError as exc:
            raise ToolError(
                "unknown_cap",
                f"{name!r} 不在闭合词汇里；已知的是 {[c.value for c in Cap]}") from exc
    return tuple(sorted(set(caps), key=lambda c: c.value))


def build_task(declaration: dict) -> TaskSchema:
    """声明 → TaskSchema。判据由显式字段和登记过的参考定义。

    这一层此前会拿 `request` 再跑一次规则版 `IntentParser`，再用声明覆盖其中几项；
    没被覆盖的字段就继承了关键词猜测 —— 「宿主以为声明的是 A、冻结契约实际是 B」。
    现在语义字段（`operator` / `precision`）必须显式。请求文本保留用于审计、
    检查内建参考是否适用和匹配已登记的采样任务。
    关键词解析退到 `normalize_declaration`，那里只产出**提案**，冻结不了任何东西。
    """
    from ..decide.correctness_profiles import (AttentionScopeError, unresolved_semantics,
                                               with_default_correctness)
    _check_keys(declaration)
    try:
        decl, _assumptions = parse_declaration(declaration)
    except DeclarationError as error:
        # 拒绝要**可行动**：缺哪些字段、哪些不支持，是结构化的，就按结构化交出去，
        # 不要只折进 detail 那句中文让宿主去正字串。
        extra = {key: value for key, value in error.as_dict().items()
                 if key not in ('ok', 'error', 'detail')}
        raise ToolError(error.code, error.detail, extra=extra) from error

    compute_units, warp_size = hardware_profile(decl.hardware)
    fused_ops, semantic_parameters = unresolved_semantics(decl.request, decl.operator)
    task = TaskSchema(
        source=SourceSpec(kernel_type=decl.operator,
                          complexity=complexity_of(decl),
                          framework=decl.framework,
                          fused_ops=list(fused_ops),
                          semantic_parameters=dict(semantic_parameters)),
        target=TargetSpec(hardware=decl.hardware, dsl=decl.dsl,
                          compute_units=compute_units, warp_size=warp_size,
                          required_caps=_required_caps(declaration)),
        constraints=ConstraintSpec(precision=precision_of(decl),
                                   min_speedup=decl.min_speedup,
                                   max_error=1e-5, shapes=decl.shapes,
                                   framework_accept=decl.framework_accept),
    )
    if decl.operator == 'swiglu':
        from ..decide.bench_cases import SWIGLU_SAMPLES, swiglu_capture, BenchCaseError
        from ..decide.correctness import CorrectnessCase, CorrectnessSuite
        if (decl.dsl != 'triton' or decl.hardware != 'h20' or len(decl.shapes) != 1
                or tuple(decl.shapes[0]) not in SWIGLU_SAMPLES.values() or decl.shapes[0][1] == 1):
            raise ToolError('qwen_scope', 'SwiGLU requires H20 Triton and one captured prefill shape')
        try:
            checks = tuple(CorrectnessCase(name, swiglu_capture(name), pattern="captured") for name in SWIGLU_SAMPLES)
        except BenchCaseError as exc:
            raise ToolError('qwen_capture', str(exc)) from exc
        task.constraints.correctness_suite = CorrectnessSuite(checks)
        task.constraints.max_error = 0.001
        return task
    if decl.operator == 'rmsnorm' and decl.precision == 'bf16':
        from ..decide.bench_cases import (QWEN_BATCHED, QWEN_REGRESSIONS, QWEN_REGRESSIONS_V3,
                                          QWEN_SHAPES, QWEN_TIMING, _rms_capture)
        from ..decide.correctness import CorrectnessCase, CorrectnessSuite
        shapes = tuple(tuple(int(v) for v in shape) for shape in decl.shapes)
        timing = QWEN_TIMING if declaration['request'].endswith('-v3') else QWEN_SHAPES
        if len(shapes) != 1 or shapes[0] not in timing or decl.dsl != 'triton':
            raise ToolError('qwen_scope',
                            'Qwen3 requires Triton and exactly one captured RMSNorm timing shape')
        checks = [CorrectnessCase(f'qwen-{m}x{n}', _rms_capture((m, n))) for m, n in QWEN_SHAPES]
        if declaration['request'] in ('qwen3-rmsnorm-bf16-v2', 'qwen3-rmsnorm-bf16-v3'):
            samples = QWEN_REGRESSIONS_V3 if declaration['request'].endswith('-v3') else QWEN_REGRESSIONS
            checks.extend(CorrectnessCase(name, _rms_capture(shape, sample=name))
                          for name, shape in samples.items())
        if shapes[0] in QWEN_BATCHED:
            checks.append(CorrectnessCase(f'qwen-{shapes[0][0]}x2048', _rms_capture(shapes[0])))
        task.constraints.correctness_suite = CorrectnessSuite(tuple(checks))
        task.constraints.max_error = 0.001
        return task
    try:
        return with_default_correctness(task)
    except AttentionScopeError as error:
        raise ToolError("attention_scope", str(error)) from error


def rebuild_prepared_task(run, declaration, recorded):
    """Reconstruct a frozen task, including pre-37 Attention runs without the tail.

    Never use the persisted suite as input. Recreate it from trusted definitions
    and let the caller compare the complete contract against the stored hash.
    """
    task = build_task(declaration)
    if task.source.kernel_type == 'attention' and not declaration.get('attention_tail'):
        from ..decide.correctness_profiles import ATTENTION_PROFILE_VERSION, restore_legacy_attention
        identity_path = Path(run) / 'run.json'
        if identity_path.is_file() and task.constraints.correctness_profile == ATTENTION_PROFILE_VERSION:
            try:
                identity = json.loads(identity_path.read_text())
            except (OSError, ValueError) as exc:
                raise ToolError('contract_drift', 'Cannot read the prepared task identity.') from exc
            if not isinstance(identity, dict):
                raise ToolError('contract_drift', 'Invalid prepared task identity.')
            version = identity.get('tool_version')
            if (type(version) is int and 0 < version < 37
                    and identity.get('tool') == 'operator_prepare'
                    and identity.get('contract_hash') == recorded.get('hash')):
                restore_legacy_attention(task)
    return task


def declaration_assumptions(declaration: dict) -> tuple:
    """哪些字段其实没被声明、取了成文默认值。`prepare` 把它回显给宿主。

    刻意**不**塞进 `TaskSchema`：那会改变契约哈希，让「默认值有没有被用到」污染判据。
    所以这份清单进响应与产物，不进判据。
    """
    try:
        _, assumptions = parse_declaration(declaration)
    except DeclarationError:
        return ()
    return assumptions


def draft_from_request(request: str, *, parser=None) -> dict:
    """从自然语言**起草**一份声明，供宿主确认。**不冻结任何东西。**

    这是关键词解析器唯一的落脚点，职责是「提案」而不是「权威」：返回的 dict 必须
    由调用方（宿主）核过、必要时改过，再以显式字段回填给 `parse_declaration`。
    没有回填这一步，声明就不完整 —— 提案不会自己变成契约。
    """
    if parser is None:
        parser = IntentParser()
    # 解析器是按「人盯屏幕」写的，会往 stdout 打进度。提案函数不该污染调用方的 stdout：
    # MCP 那一侧整个 stdout 必须是**一行 JSON**。
    task, _out = _quiet(parser.parse, request)
    draft = {
        "schema_version": DECLARATION_SCHEMA,
        "request": request,
        "operator": task.source.kernel_type,
        "precision": task.constraints.precision.value,
        "dsl": task.target.dsl,
        "hardware": task.target.hardware,
        "framework": task.source.framework,
        "min_speedup": task.constraints.min_speedup,
        "complexity": task.source.complexity.value,
    }
    if task.target.required_caps:
        draft["required_caps"] = [c.value for c in task.target.required_caps]
    return draft


def declaration_from_request(request: str, **explicit) -> dict:
    """**宿主侧**辅助：起草 + 应用显式覆盖 → 一份完整声明 dict。

    这是给「自己就拥有自然语言」的调用方用的 —— CLI、benchmark 驱动、实验脚本。
    推断发生在这里（宿主侧），产出的仍是**显式字段**，交给 `parse_declaration`。
    判据层看不到这个函数，也不需要在 `request` 里找任何东西。

    与 `normalize_declaration` 的区别：那个把提案交回给人核；这个直接把提案定下来，
    只用于「调用方本来就知道自己在干什么」的场景。
    """
    draft = draft_from_request(request)
    for key in ("operator", "precision", "dsl", "hardware", "framework",
                "min_speedup", "complexity", "shapes"):
        if explicit.get(key) not in (None, ""):
            draft[key] = explicit[key]
    return draft


def normalize_declaration(payload: dict) -> dict:
    """把自然语言**起草**成一份声明，交给宿主确认。**不冻结、不落盘。**

    这是关键词解析器唯一还活着的落脚点，职责从「生产契约」退成「提出候选值」：
    `proposed` 必须被宿主核过、必要时改过，再以显式字段回填给 `prepare`。没有回填
    这一步声明就不完整 —— 提案不会自己变成契约。
    """
    raw = (payload.get("declaration")
           if isinstance(payload, dict) and isinstance(payload.get("declaration"), dict)
           else payload)
    if not isinstance(raw, dict):
        raise ToolError("bad_declaration", "payload 必须是对象，或 {declaration: {...}}")
    request = raw.get("request")
    if not isinstance(request, str) or not request.strip():
        raise ToolError("request_required", "起草需要非空的 request")
    if not raw.get("shapes"):
        raise ToolError("shapes_required", "起草需要 shapes：契约拥有输入是这一层的前提")
    proposed = _quiet(draft_from_request, request)[0]
    proposed["shapes"] = raw["shapes"]
    for key in ("hardware", "dsl", "framework", "min_speedup", "notes"):
        # 宿主自己给了的字段以宿主为准；解析器只在缺失处提案。
        if raw.get(key) not in (None, ""):
            proposed[key] = raw[key]
    return {
        "ok": True,
        "schema_version": DECLARATION_SCHEMA,
        "proposed": proposed,
        "state": field_state(proposed),
        "next": ("核过 proposed 的每一个字段，再把这些显式字段回填给 operator_prepare；"
                 "提案本身不冻结任何东西"),
    }


def _case_summary(case) -> dict:
    return {"name": case.name, "key": case.key(), "seed": case.seed,
            "tensors": [{"name": t.name, "shape": list(t.shape), "dtype": t.dtype}
                        for t in case.tensors]}


def _backend(name: str, *, host: Optional[str] = None, port: Optional[int] = None,
             user: Optional[str] = None, key_path: Optional[str] = None,
             work_dir: Optional[str] = None, timeout: int = 300,
             persistent: bool = False):
    """按名字造后端。**显式失败，不静默降级**（doc 49 §3.3 S3 的三态语义）。

    构造逻辑在执行层（`remote_executor.make_backend`，2026-12-08 下沉）；这里只把它的
    配置异常映射成 `ToolError` —— 工具面的错误码是给宿主读的稳定 token，不该由执行层决定。
    `_make_backend → _backend` 的调用链不变，测试对 `ht._backend` / `ht._make_backend`
    的 patch 也照旧生效。
    """
    from ..execute.remote_executor import BackendNotWired, HostRequired, make_backend
    try:
        return make_backend(name, host=host, port=port, user=user, key_path=key_path,
                            work_dir=work_dir, timeout=timeout, persistent=persistent)
    except BackendNotWired as error:
        raise ToolError("backend_not_wired", str(error)) from error
    except HostRequired as error:
        raise ToolError("host_required", str(error)) from error


def _make_backend(name: str, **options):
    """构造后端并把解析结果一起取出来。

    单独成一个函数是为了让**构造期的 print** 也落在 `_quiet` 的捕获范围里 ——
    `RemoteExecutor` 在解析时会打印「SSH 连接成功 / 使用本地 CPU 模式」，那几行跑进
    stdout 就会把回包弄成非 JSON（2026-10-18 真机第一次 L1 实测）。
    """
    backend_obj = _backend(name, **options)
    try:
        resolution = {
            "requested": name,
            "resolved": str(getattr(getattr(backend_obj, "resolution", None), "resolved", "")
                            or getattr(backend_obj, "name", name)),
            "degraded": bool(getattr(getattr(backend_obj, "resolution", None), "degraded", False)),
            "attempts": list(getattr(getattr(backend_obj, "resolution", None), "attempts", []) or []),
        }
    except Exception:                       # 解析失败留给 Verifier 那一层报
        resolution = {"requested": name, "resolved": "", "degraded": False, "attempts": []}
    return backend_obj, resolution


def _level_of(value) -> Optional[VerificationLevel]:
    if value is None:
        return None
    if isinstance(value, VerificationLevel):
        return value
    token = str(value).strip().upper()
    if token in _STOP_AFTER:
        return _STOP_AFTER[token]
    raise ToolError("bad_stop_after", f"stop_after 只认 {sorted(_STOP_AFTER)} 或 None")


#: 逐 case 只留这几格。**不带的**是 `metrics` / `repeat_metrics` —— 那里有完整的
#: 输入保真回读（每 case 好几 KB），2026-10-18 实测一次 L2 就 40 KB。
#: 判据是「工具输出是给模型读的」：明细留在 `report.md` 与 `verify-N.json` 里，读者按需去取。
_CASE_KEYS = ("case_id", "verdict", "reason", "shape_key", "pattern", "layout", "determinism")


def _selected_metrics(metrics: dict) -> dict:
    out = {k: metrics[k] for k in _METRIC_KEYS if k in metrics}
    correctness = metrics.get("correctness")
    if isinstance(correctness, dict):
        out["correctness"] = {k: correctness[k]
                              for k in ("verdict", "reason") if k in correctness}
        cases = correctness.get("cases")
        if isinstance(cases, list):
            out["correctness"]["cases_total"] = len(cases)
            out["correctness"]["cases"] = [
                {k: c[k] for k in _CASE_KEYS if k in c} for c in cases[:10]]
    return out


def _judgement_notes(contract, metrics: dict) -> list:
    """把「这个数该怎么读」里**可判**的那几条写出来，不替人做决定。

    第一条来自 2026-10-18 真机实测：契约写的是 `tf32=False`（fp32 全精度），而
    `verifier.baseline_plan()` 对 fp32 matmul 的**首选基线是 `pytorch_eager_tf32`**
    （理由写在那个函数里：Triton 的 `tl.dot` 在 Ampere+ 默认就走 TF32）。于是：
    候选若显式用 `input_precision="ieee"`，这个加速比**不是同数值语义的比较**。
    这里只把事实与两条出路写出来 —— 判定仍归 measurement/eligibility。
    """
    notes = []
    baseline = str(metrics.get("baseline_type") or "")
    tf32 = bool(getattr(getattr(contract, "dtype_semantics", None), "tf32", False))
    if baseline == "pytorch_eager_tf32" and not tf32:
        notes.append(
            "基线是 cuBLAS(TF32)，而契约声明 tf32=False：这个加速比不是同数值语义的比较。"
            "候选若用 IEEE fp32（tl.dot(input_precision=\"ieee\")），它天然跑不过 TF32 基线；"
            "要么让候选也用 TF32（同时容差要相应放宽），要么改用 fp16 任务比 cuBLAS fp16。")
    if metrics.get("ruler_broken"):
        notes.append("标定心跳判了 ruler_broken：这一窗的读数全部失效（数仍在，不许据此动候选）")
    return notes


def _eligibility_of(results: list) -> Optional[dict]:
    for r in results:
        m = getattr(r, "metrics", None) or {}
        elig = (m.get("observation") or {}).get("eligibility")
        if isinstance(elig, dict):
            return {k: bool(v) for k, v in elig.items()}
    return None


def _validity_of(results: list) -> Optional[str]:
    for r in reversed(results):
        m = getattr(r, "metrics", None) or {}
        if m.get("measurement_validity"):
            return str(m["measurement_validity"])
    return None


def _conflict(route: Route, eligibility: Optional[dict], validity: Optional[str]) -> dict:
    """处方与资格打架时的**显式**结论（§9.5 的接缝）。

    口径：处方说「这一轮算数 / 去搜索 / 去修」，而资格位说这个数不能驱动任何后果
    ⇒ 不许照着处方走。`hold_for_measurement` 是给人/外层看的下一步，不是新的判定。
    """
    if not eligibility or not route.counts_as_iteration:
        return {"present": False}
    usable = bool(eligibility.get("can_tune"))
    if usable:
        return {"present": False}
    return {
        "present": True,
        "why": (f"处方={route.route}（counts_as_iteration=True）而资格 can_tune=False"
                f"（validity={validity}）—— 这个数不能驱动搜索/调参"),
        "action": "hold_for_measurement",
        "next_step": ("先让读数有资格：声明/补齐 required_caps（例如 real_device）、"
                      "或换到能产出可判读数的执行侧；在资格位转正之前，"
                      "不要把 route 当下一步、也不要把它计入一轮。"),
    }


def _read_optional_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return None


def _read_seed_manifest(run):
    value = _read_optional_json(Path(run)/'seed.json')
    if not isinstance(value, dict) or value.get('schema') != SEED_SCHEMA:
        return None
    source_hash = value.get('source_hash')
    if not isinstance(source_hash, str) or len(source_hash) != 64:
        return None
    code_path = Path(run)/'seed.py'
    if code_path.is_symlink() or not code_path.is_file():
        return None
    if hashlib.sha256(code_path.read_bytes()).hexdigest() != source_hash:
        raise ToolError('seed_source_binding', 'The sealed seed source changed after prepare.')
    return value


def _validate_seed_source(source, dsl):
    """Reject unmistakable placeholders before creating any task artifacts."""
    from ..core.source_lang import AST_FAMILY
    if source is None:
        return
    hint = ('seed_source 只收用于 L3 性能基线的完整源码文本。从零实现或修复错误请省略该字段，'
            '用 operator_verify 的 code 或 code_file 提交原稿。可在同一目录重试。')
    if not isinstance(source, str) or not source.strip():
        raise ToolError('seed_source_required', hint)
    if len(source.encode('utf-8')) > SEED_MAX_BYTES:
        raise ToolError('seed_source_too_large', f'seed_source exceeds {SEED_MAX_BYTES} bytes')
    if re.fullmatch(r'(?i)(?:empty|none|null|n/a|todo|placeholder|pass|\.\.\.|无|空)', source.strip()):
        raise ToolError('seed_source_placeholder', hint)
    if re.fullmatch(r'[^()\r\n=#]+\.py', source.strip()):
        raise ToolError('seed_source_path', hint)
    if dsl not in AST_FAMILY:
        return
    try:
        body = ast.parse(source).body
    except (SyntaxError, ValueError, RecursionError) as error:
        raise ToolError('seed_source_invalid', hint) from error

    def stub(statements):
        return all(isinstance(s, ast.Pass) or
                   (isinstance(s, ast.Expr) and isinstance(s.value, (ast.Name, ast.Constant)))
                   for s in statements)

    if stub(body) or any(isinstance(s, ast.FunctionDef) and s.name == 'kernel' and stub(s.body)
                         for s in body):
        raise ToolError('seed_source_placeholder', hint)


def _seal_seed(run, source, contract_hash):
    """Seal the validated starting source once. Never resolve a live path."""
    run = Path(run)
    code_path, manifest_path = run/'seed.py', run/'seed.json'
    if source is None:
        return _read_seed_manifest(run) if manifest_path.exists() else None
    data = source.encode('utf-8')
    digest = hashlib.sha256(data).hexdigest()
    if manifest_path.exists() or code_path.exists():
        existing = _read_seed_manifest(run)
        if existing is None:
            raise ToolError('seed_source_binding', 'seed.py exists without a usable seed.json')
        if existing.get('source_hash') != digest or existing.get('contract_hash') != contract_hash:
            raise ToolError('seed_source_binding', 'This run already sealed a different seed source.')
        return existing
    write_once_artifact(code_path, data)
    manifest = dict(schema=SEED_SCHEMA, source=str(code_path), source_hash=digest,
                    contract_hash=contract_hash, sealed_at=time.time(), bytes=len(data))
    write_once_artifact(manifest_path,
                        json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode('utf-8'))
    return manifest


def _seal_preflight(run, receipt, contract_hash, task, *, validate_only=False):
    """Validate and seal one window-noise receipt; no receipt means the nominal band."""
    run = Path(run)
    path = run/'preflight.json'
    if receipt is None and not path.exists():
        return None
    if receipt is None:
        value = _read_optional_json(path)
        if value is None:
            raise ToolError('preflight_refused', 'preflight.json is not a valid JSON receipt')
    elif isinstance(receipt, (str, Path)):
        candidate = Path(receipt)
        if candidate.is_symlink() or not candidate.is_file():
            raise ToolError('preflight_refused', 'preflight receipt must be an ordinary file')
        data = candidate.read_bytes()
        if len(data) > PREFLIGHT_MAX_BYTES:
            raise ToolError('preflight_refused', f'preflight receipt exceeds {PREFLIGHT_MAX_BYTES} bytes')
        try:
            value = json.loads(data)
        except ValueError as error:
            raise ToolError('preflight_refused', 'preflight receipt is not JSON') from error
    elif isinstance(receipt, dict):
        value = receipt
    else:
        raise ToolError('preflight_refused', 'preflight receipt must be an object or a path')
    if not isinstance(value, dict) or value.get('schema') != PREFLIGHT_SCHEMA:
        raise ToolError('preflight_refused', 'a noise-preflight-v1 receipt is required')
    if value.get('ok') is not True or value.get('action') != 'start' or value.get('test_only') is True:
        raise ToolError('preflight_refused',
                        'preflight must be a real-device action=start receipt; re-measure the window')
    identity = value.get('identity') or {}
    if identity.get('backend') != 'ssh':
        raise ToolError('preflight_refused', 'preflight must come from the ssh backend')
    shape = identity.get('shape')
    wanted = [list(item) for item in task.constraints.shapes]
    if not isinstance(shape, list) or shape not in wanted:
        raise ToolError('preflight_refused', 'preflight shape differs from the frozen task declaration')
    # GPU 身份是**封存的前提**，不是事后补的备注：没有 UUID 的回执只能证明「某台机器
    # 在某个窗口安静」，不能证明「**这张卡**安静」。而正式验收要拿 L3/NCU 的读数与它
    # 配对 —— 卡没写下来，配对就只剩一句"应该是同一张"。2026-11-20 的正式任务就是这样
    # 封了一份缺 device 的回执（identity 里只有 backend/shape），事后无法复核。
    device = identity.get('device')
    device_uuid = str((device or {}).get('uuid') or '').strip() if isinstance(device, dict) else ''
    if not device_uuid:
        unavailable = str(identity.get('device_unavailable') or '').strip()
        raise ToolError(
            'preflight_device_identity',
            'preflight has no GPU UUID (identity.device.uuid): this receipt does not bind a '
            'physical GPU, so a later L3/NCU reading cannot be paired with it'
            + (f' (preflight said: {unavailable})' if unavailable else '')
            + '. Re-run noise_preflight with backend=ssh and OPERATOR_AGENT_REQUIRED_GPU / '
              'OPERATOR_AGENT_REQUIRED_GPU_UUID / OPERATOR_AGENT_REQUIRED_GPU_NAME declared.')
    if not PREFLIGHT_GPU_UUID.match(device_uuid):
        raise ToolError(
            'preflight_device_identity',
            f'preflight identity.device.uuid is not an nvidia-smi UUID: {device_uuid!r}; '
            f'pass the value nvidia-smi --query-gpu=uuid prints')
    band = value.get('effective_band_pct')
    planned = value.get('planned_effect_pct')
    if type(band) not in (int, float) or not math.isfinite(band) or band <= 0:
        raise ToolError('preflight_refused', 'preflight effective_band_pct is missing or invalid')
    if type(planned) not in (int, float) or not math.isfinite(planned) or planned <= band:
        raise ToolError('preflight_refused', 'preflight planned effect does not clear its own band')
    if validate_only:
        return value
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf-8')
    digest = hashlib.sha256(canonical).hexdigest()
    if path.exists():
        existing = _read_optional_json(path)
        if existing is None or json.dumps(existing, ensure_ascii=False,
                                          sort_keys=True).encode('utf-8') != canonical:
            raise ToolError('preflight_binding', 'This run already sealed a different preflight receipt.')
    else:
        write_once_artifact(path, canonical)
    return dict(schema=value['schema'], action='start', channel=value.get('channel'),
                effective_band_pct=float(band), empirical_band_pct=value.get('empirical_band_pct'),
                nominal_band_pct=value.get('nominal_band_pct'),
                band_consistent=value.get('band_consistent'),
                planned_effect_pct=float(planned), created_at=value.get('created_at'),
                device=dict(index=(device or {}).get('index'), uuid=device_uuid,
                            name=(device or {}).get('name')),
                sha256=digest)


# ── 动作 1: prepare ──────────────────────────────────────────────────────
def _seal_framework_inputs(run: Path, inputs, declaration: dict) -> Optional[dict]:
    """把框架输入清单在**准备时**就封进 run_dir（评审 2026-12-08 的 P2）。

    为什么要在 prepare 做：终评之后那一步要「可执行」，就得知道清单在哪。晚到（第一次
    验收时）才封存的话，首次 `next_context` 只能报 `missing=['inputs']`，宿主得自己
    记住路径 —— 交接处就又靠记忆了。这里封存的是**字节**，与 `framework_accept`
    用的是同一套内容寻址，所以之后每次验收量的都是同一份。

    声明里冻结了 `framework_accept.inputs_sha256` 时**必须对得上**，否则拒判：准备时
    就把「判据」和「输入」绑在一起，比等到验收时才发现清单换了要早。
    """
    if inputs is None:
        return None
    from .framework_accept import _seal_inputs
    path = Path(inputs)
    if not path.is_file():
        raise ToolError('framework_inputs_missing', f'框架输入清单不存在: {path}')
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ToolError('framework_inputs_missing', f'读不出框架输入清单: {error}') from error
    frozen = (declaration.get('framework_accept') or {}).get('inputs_sha256') \
        if isinstance(declaration.get('framework_accept'), dict) else None
    digest = hashlib.sha256(data).hexdigest()
    if isinstance(frozen, str) and frozen != digest:
        raise ToolError('framework_contract_drift',
                        '登记的框架输入清单与冻结契约的 inputs_sha256 不一致 —— 拒判',
                        extra={'drift': {'inputs_sha256': {'frozen': frozen, 'current': digest}}})
    try:
        return _seal_inputs(run, data)
    except OSError as error:
        raise ToolError('framework_inputs_unsealed', f'输入清单封不进 run_dir：{error}') from error


def _only_l2_requested(request):
    """Recognize explicit execution limits in older clients' requests, never a bare L2 mention."""
    if not re.search(r'(?<![a-z0-9_])L2(?![a-z0-9_])', request, re.I):
        return False
    remaining, excluded = re.subn(
        r'(?:不做|不进行|不要|无需|禁止)性能(?:测量|测试|评测|基准)'
        r'|\b(?:no performance (?:measurement|testing)|do not measure performance)\b',
        ' ', request, flags=re.I)
    if re.search(r'L3|性能|加速|测速|耗时|延迟|吞吐|benchmark|performance|speedup|timing|latency'
                 r'|(?:不|不是|并非)\s*(?:只|仅)|\bnot\s+(?:only\s+)?L2',
                 remaining, re.I):
        return False
    return bool(excluded or re.search(
        r'(?:只|仅)(?:做|要求|验证|到)?\s*(?:正确性(?:达到|到|至)?)?\s*L2(?![a-z0-9_])'
        r'|\b(?:L2[- ]only|only L2|correctness only to L2)\b', remaining, re.I))


def _prepare_search(request, task, declaration, limits, seed, receipt, plan, stop_after, run):
    from ..core.run_contract import digest
    from ..decide.noise_preflight import run_preflight
    from ..decide.cuda_calibration import CHANNEL
    from ..execute.host_task_budget import _epoch, WINDOW_SPAN_S
    from ..execute.search_policy import freeze, FINAL_SECONDS, VERIFY_SECONDS

    if (not seed or not receipt or plan is not None or stop_after not in (None, 'L3')
            or task.target.dsl != 'triton' or len(task.constraints.shapes) != 1
            or _only_l2_requested(declaration['request'])):
        raise ToolError('search_policy', 'Require a seeded single-shape Triton L3 task with preflight and no fixed plan.')
    pre = _seal_preflight(run, receipt, None, task, validate_only=True)
    costs = pre.get('costs_ms')
    created = _epoch(pre.get('created_at'))
    if (pre['identity'].get('source_hash') != code_hash(seed) or pre.get('channel') != CHANNEL
            or not created or not 0 <= time.time()-created <= WINDOW_SPAN_S-FINAL_SECONDS-2*VERIFY_SECONDS
            or type(costs) is not list or len(costs) != 5
            or pre.get('reps_requested') != 5 or pre.get('reps_completed') != 5
            or not all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in costs)):
        raise ToolError('search_preflight', 'Require five recent measurements of the sealed seed on the L3 channel.')
    checked = run_preflight(iter(costs).__next__, reps=5, planned_effect_pct=pre['planned_effect_pct'])
    stats = pre.get('stats')
    if (checked['action'] != 'start' or type(stats) is not dict
            or any(checked['stats'][k] != stats.get(k) for k in ('n', 'min_ms', 'median_ms', 'max_ms'))
            or not math.isclose(checked['effective_band_pct'], pre['effective_band_pct'], abs_tol=1e-6)):
        raise ToolError('search_preflight', 'Preflight band differs from the recorded samples.')
    try:
        policy = freeze(request, seed, limits, matmul=declaration.get('operator') == 'matmul')
    except (ValueError, SyntaxError, RecursionError) as error:
        raise ToolError('search_policy', str(error)) from error
    return dict(policy, seed_hash=code_hash(seed), preflight_digest=digest(pre)), pre


def _prepare_stop_after(requested, declaration, task, limits, plan, seed, preflight):
    """Execution policy only. Structural performance requirements take precedence over text."""
    if requested not in (None, 'L2', 'L3'):
        raise ToolError('bad_stop_after', 'operator_prepare.stop_after 仅支持 L2 或 L3。')
    performance = (task.constraints.min_speedup > 1 or task.constraints.framework_accept is not None
                   or preflight is not None or limits.attention_experiments
                   or (plan or {}).get('level') == 'L3')
    if requested == 'L2' and performance:
        raise ToolError('stop_after_conflict', 'L2 上限与性能目标、L3 清单或性能验收冲突，请核对任务。')
    if requested is None and not performance and _only_l2_requested(declaration['request']):
        requested = 'L2'
    if requested == 'L2' and seed is not None:
        raise ToolError('stop_after_conflict', 'seed_source 需要 L3 基线。仅做 L2 时省略该字段，'
                        '用 operator_verify 的 code 或 code_file 先验证原稿。')
    return requested


def prepare(declaration: dict, run_dir: str | Path, *, now: Optional[float] = None,
            host_budget: Optional[dict] = None, seed_source: Optional[str] = None,
            search_policy: Optional[dict] = None,
            candidate_plan: Optional[dict] = None, stop_after: Optional[str] = None,
            preflight_receipt: Optional[dict | str] = None,
            framework_inputs: Optional[str] = None) -> dict:
    from ..decide.correctness_profiles import AttentionScopeError
    from ..execute.host_task_budget import (HostTaskBudget, HostTaskBudgetError,
        HostTaskLimits, freeze_candidate_plan, host_task_enabled, initialize_host_task)
    run = Path(run_dir)
    managed = host_budget is not None or host_task_enabled(run)
    if not managed:
        if search_policy is not None:
            raise ToolError('host_task_required', 'Search requires a bounded host task.')
        if stop_after is not None:
            raise ToolError('host_task_required', 'prepare.stop_after requires a bounded host task.')
        if candidate_plan is not None:
            raise ToolError('host_task_required', 'candidate_plan requires a bounded host task.')
        if seed_source is not None or preflight_receipt is not None:
            raise ToolError('host_seed_requires_host_workflow',
                            'seed_source/preflight_receipt require a bounded host task.')
        if framework_inputs is not None:
            raise ToolError('host_task_required',
                            'framework_inputs 需要一个有界宿主任务（它封存到该任务的 run_dir）。')
        return _prepare_unlocked(declaration, run, now=now)
    from .host_workflow import prepare_lock, prepared_task
    try:
        limits = HostTaskLimits.from_dict(host_budget) if host_budget is not None else None
        if limits and limits.attention_experiments and declaration.get('operator') != 'attention':
            raise ValueError('attention_experiments requires an attention declaration')
        task = build_task(declaration)
        _validate_seed_source(seed_source, task.target.dsl)
        with prepare_lock(run):
            seed_hash = code_hash(seed_source) if isinstance(seed_source, str) else None
            if candidate_plan is not None and (run/'seed.json').exists():
                seed_hash = (_read_seed_manifest(run) or {}).get('source_hash')
            rules = None
            plan = freeze_candidate_plan(candidate_plan, limits, seed_hash)
            if (run/'declaration.json').exists():
                _, task, existing = prepared_task(run)
                stored = json.loads((run/'declaration.json').read_text())
                if stored != declaration:
                    raise ToolError('host_task_binding', 'Use the frozen declaration for this host task.')
                if not host_task_enabled(run):
                    raise ToolError('host_task_binding', 'Start a host task in a fresh directory.')
                now = json.loads((run/'run.json').read_text()).get('created_at', now)
                budget = HostTaskBudget(run, existing.hash)
                frozen = budget.snapshot()
                rules = budget.search_policy()
                if search_policy is not None and (not rules or search_policy != {
                        k: rules[k] for k in ('mode', 'count') if k in rules}):
                    raise ToolError('host_task_binding', 'Use the frozen search_policy for this task.')
                if rules and limits is not None:
                    limits = HostTaskLimits.from_dict({**frozen['limits'], **host_budget})
                if seed_source is not None and not frozen.get('seed'):
                    raise ToolError('seed_source_binding', 'Cannot add a seed after prepare.')
                if stop_after is not None and stop_after != frozen.get('stop_after'):
                    raise ToolError('host_task_binding', 'Use the frozen stop_after for this host task.')
                stop_after = frozen.get('stop_after')
            elif search_policy is not None:
                if 'wall_clock_s' not in host_budget:
                    limits = HostTaskLimits.from_dict({'wall_clock_s': 3600, **host_budget})
                rules, preflight_receipt = _prepare_search(search_policy, task, declaration, limits,
                    seed_source, preflight_receipt, plan, stop_after, run)
                stop_after = 'L3'
            elif limits is not None:
                stop_after = _prepare_stop_after(stop_after, declaration, task, limits, plan,
                                                 seed_source, preflight_receipt)
            result = _prepare_unlocked(declaration, run, now=now, task=task)
            result['seed'] = _seal_seed(run, seed_source, result['contract_hash'])
            result['preflight'] = _seal_preflight(run, preflight_receipt, result['contract_hash'], task)
            result['framework_inputs'] = _seal_framework_inputs(run, framework_inputs, declaration)
            if result['seed'] is not None:
                result['next_action'] = 'verify_seed'
            result['host_task'] = (initialize_host_task(run, result['contract_hash'], limits,
                                                        candidate_plan=plan, stop_after=stop_after, search_policy=rules)
                if limits is not None else HostTaskBudget(run, result['contract_hash']).snapshot())
            if rules:
                result['next_action'] = result['host_task']['search']['action']
            result['workflow'] = 'host'
            for case in result['cases']:
                case.pop('seed', None)
            return result
    except HostTaskBudgetError as error:
        raise ToolError(error.code, error.detail) from error
    except AttentionScopeError as error:
        raise ToolError('attention_scope', str(error)) from error
    except (TypeError, ValueError) as error:
        if isinstance(error, ToolError):
            raise
        raise ToolError('invalid_host_budget', str(error)) from error


def _record_prepared(run: Path, task_id: str, contract_hash: str) -> None:
    """在任务账本里写下「这个目录被准备过」——**一次**，且只在这里写。

    为什么是 prepare 而不是别的写者：`task_prepared` 断言的是「这里有契约」。
    谁都可以在缺账本时补一条，那条流就不再能回答「这个目录当初被准备过吗」。
    所以重复 prepare 不追加（幂等），别人的 Job 事件也不许替它补。

    账本坏掉（半行、断号、不认的 schema）时**拒绝准备**：那种流已经不能作为
    这条任务的权威，继续往里写只会让「哪份是对的」更说不清。
    """
    from ..core import task_journal as journal
    try:
        events = journal.read_events(run)
    except journal.JournalError as error:
        raise ToolError('task_journal_unusable',
                        f'已有账本无法读取（{error.code}），拒绝在它上面继续准备') from error
    if not events:
        journal.append(run, 'task_prepared', task_id=task_id, contract_hash=contract_hash)
        return
    phase = journal.fold(events)['task']['phase']
    if phase == 'closed':
        raise ToolError('task_closed',
                        '这个任务目录已经封账（task_closed）；要继续推进请用新的任务目录')


def _prepare_unlocked(declaration: dict, run_dir: str | Path, *, now: Optional[float] = None,
                      task: Optional[TaskSchema] = None) -> dict:
    """把一份声明冻结成「可复算的回合」：契约 + 输入 + 身份，落进 run 目录。"""
    if task is None:
        if (isinstance(declaration, dict) and declaration.get('operator') == 'attention'
                and (Path(run_dir)/'contract.json').is_file()
                and (Path(run_dir)/'declaration.json').is_file()):
            from .host_workflow import prepared_task
            _, task, _ = prepared_task(run_dir)
            if json.loads((Path(run_dir)/'declaration.json').read_text()) != declaration:
                raise ToolError('contract_drift', 'Use the frozen declaration for this task.')
        else:
            task = build_task(declaration)
    try:
        contract = freeze_from_task(task)
    except ValueError as exc:                     # ContractError / BenchCaseError
        raise ToolError("contract_refused", str(exc)) from exc
    if not contract.cases:
        raise ToolError("contract_has_no_inputs",
                        "契约没有派生任何 case（形状分布没被接受）—— 拒绝开始")
    case = contract.cases[0]
    try:
        inputs = case.materialize()
    except ValueError as exc:
        raise ToolError("inputs_not_materializable", str(exc)) from exc

    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    identity_path = run/'run.json'
    identity = json.loads(identity_path.read_text()) if identity_path.is_file() else None
    task_id = identity.get('task_id') if isinstance(identity, dict) else None
    task_id = task_id or getattr(task, 'task_id', '')
    created_at = identity.get('created_at') if isinstance(identity, dict) else None
    payload = {
        "tool_version": TOOL_VERSION,
        "created_at": created_at if created_at is not None else (now if now is not None else time.time()),
        "declaration": declaration,
        "contract": contract.as_dict(),
    }
    _write_json(run / "declaration.json", declaration)
    _write_json(run / "contract.json", {"hash": contract.hash,
                                        "contract": contract.as_dict()})
    if identity is None:
        _write_json(identity_path, {
            "tool": "operator_prepare", "tool_version": TOOL_VERSION,
            "created_at": payload["created_at"],
            "task_id": task_id,
            "contract_hash": contract.hash,
        })
    _record_prepared(run, task_id, contract.hash)

    assumptions = declaration_assumptions(declaration)
    notes = []
    if contract.correctness_profile is None:
        notes.append("任务没有可信的正确性 profile（L2 会按未声明处理，可能判 unknown）")
    for assumption in assumptions:
        notes.append(f"{assumption.field}={assumption.value!r} 取自成文默认值（声明未给出）")

    return {
        "ok": True,
        "run_dir": str(run),
        "run_id": run.name,
        "contract_hash": contract.hash,
        # 哪些字段其实没被声明、取了成文默认值。默认值可以存在，但必须**可见** ——
        # 静默默认正是「宿主以为 A、契约是 B」的另一条通道。
        "assumptions": [a.as_dict() for a in assumptions],
        "generation_spec": generation_spec_identity(),
        "cases": [_case_summary(c) for c in contract.cases],
        "required_cases": list(contract.required_cases),
        # 输入里可能混着**按值直传的标量**（causal/eps）：它们没有 .shape，
        # 也不能被当成数组描述。分两处报，别让"标量"被读成"零维张量"。
        "inputs": {name: {"shape": list(arr.shape), "dtype": str(arr.dtype)}
                   for name, arr in inputs.items() if hasattr(arr, "shape")},
        **({"scalars": {name: value for name, value in inputs.items()
                        if not hasattr(value, "shape")}}
           if any(not hasattr(value, "shape") for value in inputs.values()) else {}),
        "correctness_profile": contract.correctness_profile,
        "judgement": {
            "kernel_type": contract.kernel_type,
            "dtype": contract.dtype_semantics.dtype,
            "max_error": contract.max_error,
            "min_speedup": contract.min_speedup,
            "required_caps": [c.value for c in contract.required_caps],
        },
        "task": {
            "kernel_type": task.source.kernel_type,
            "hardware": task.target.hardware,
            "dsl": task.target.dsl,
            "precision": task.constraints.precision.value,
            "shapes": [list(s) for s in task.constraints.shapes],
        },
        "notes": notes,
    }


def _recommended_final(snapshot, run, submitted_code, override_reason):
    best = snapshot.get('best_candidate') if isinstance(snapshot, dict) else None
    best = best if isinstance(best, dict) else {}
    recommended_hash = best.get('source_hash')
    recommended_round = best.get('round')
    recommended_source = best.get('source')
    if not recommended_source and best.get('evidence'):
        recommended_source = str(Path(best['evidence']).parent / 'candidate.py')
    submitted_hash = (code_hash(submitted_code)
                      if isinstance(submitted_code, str) and submitted_code.strip() else None)
    if not (recommended_hash and recommended_source and Path(recommended_source).is_file()):
        selection = dict(
            schema=FINAL_SELECTION_SCHEMA, policy='no_ledger_recommendation',
            recommended_source=recommended_hash, recommended_round=recommended_round,
            submitted_source=submitted_hash, actual_source=submitted_hash,
            override=False, override_reason=None, reason='no_recommendation',
            created_at=time.time())
        return submitted_code, selection
    recommended_code = Path(recommended_source).read_text(encoding='utf-8')
    if code_hash(recommended_code) != recommended_hash:
        raise ToolError('final_selection_source', 'recommended source no longer matches its ledger hash')
    if submitted_hash == recommended_hash:
        actual, override, reason = submitted_code, False, 'submitted_matches_recommendation'
    elif isinstance(override_reason, str) and override_reason.strip():
        actual, override, reason = submitted_code, True, 'explicit_override'
    else:
        actual, override, reason = recommended_code, False, 'ledger_recommended_default'
    selection = dict(
        schema=FINAL_SELECTION_SCHEMA, policy='ledger_recommended_default',
        recommended_source=recommended_hash, recommended_round=recommended_round,
        recommended_role=best.get('role'), submitted_source=submitted_hash,
        actual_source=code_hash(actual), override=override,
        override_reason=(override_reason if override else None), reason=reason,
        recommended_path=str(recommended_source), created_at=time.time())
    return actual, selection


# ── 动作 2: verify ───────────────────────────────────────────────────────
def verify_option_schema():
    """Common verification options. The MCP adapter adds its own source and wait fields."""
    return {
        'candidate_origin': {'type': 'string', 'enum': list(CANDIDATE_ORIGINS)},
        'stop_after': {'type': 'string', 'enum': list(_STOP_AFTER)},
        'backend': {'type': 'string', 'enum': list(_BACKENDS), 'default': 'mock'},
        'host': {'type': 'string', 'description': 'backend=ssh 必需：主机名或 ~/.ssh/config 别名'},
        'port': {'type': 'integer'},
        'user': {'type': 'string'},
        'key_path': {'type': 'string', 'description': '私钥路径（引用；值不落库）'},
        'work_dir': {'type': 'string'},
        'timeout': {'type': 'integer', 'default': 300},
        'persistent': {'type': 'boolean', 'default': False},
        'target_gflops': {'type': 'number'},
        'override_reason': {'type': 'string',
            'description': '仅 verification_purpose=final：显式覆盖账本推荐源码的理由；省略则使用推荐源码'},
        'verification_purpose': {'type': 'string', 'enum': ['explore', 'final'], 'default': 'explore',
            'description': 'host task 的探索验证或预留的独立终评；final 需相同源码已完整 L2 通过。'},
        'experiment_id': {'type': 'string', 'maxLength': 64,
            'description': '把这个实验标记为已验证（实验 id 来自 operator_context 的 optimization.experiment.id）'},
    }


def check_verify_options(options, *, python=False):
    """Reject malformed options before a worker, reservation or GPU lease can be created."""
    schema = verify_option_schema()
    if python:
        schema['now'] = {'type': 'number'}  # local clock injection, never exposed via MCP
    unknown = options.keys() - schema.keys()
    if unknown:
        # Return only short field names, never the source or argument values.
        fields = sorted(k for k in unknown if isinstance(k, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,63}', k))[:8]
        raise ToolError('invalid_verify_arguments',
                        'operator_verify 不支持这些参数，请移除后重试。未占用验证额度。',
                        extra=dict(unexpected_fields=fields, verification_reserved=False))

    types = {'integer': (int,), 'number': (int, float), 'string': (str,), 'boolean': (bool,)}
    for name, value in options.items():
        if python:
            if value is None and name in ('now', 'host', 'port', 'user', 'key_path', 'work_dir',
                                          'stop_after', 'candidate_origin', 'experiment_id', 'override_reason'):
                continue
            if name == 'stop_after':
                _level_of(value)  # Python also accepts VerificationLevel
                continue
            if name == 'candidate_origin' and value == '':
                continue
            if name in ('key_path', 'work_dir') and isinstance(value, Path):
                continue
        rule = schema[name]
        kind = rule['type']
        valid = type(value) in types[kind]
        if valid and kind in ('integer', 'number'):
            try:
                valid = math.isfinite(value)
            except OverflowError:
                valid = False
        if not valid:
            raise ToolError('invalid_verify_arguments', f'{name} 需要符合 {kind} 约束。未占用验证额度。')
        if 'maxLength' in rule and len(value) > rule['maxLength']:
            raise ToolError('invalid_verify_arguments', f"{name} 最多 {rule['maxLength']} 个字符。未占用验证额度。")
        if 'enum' in rule and value not in rule['enum']:
            error = {'candidate_origin': 'unknown_candidate_origin', 'backend': 'backend_not_wired',
                     'verification_purpose': 'host_task_purpose', 'stop_after': 'bad_stop_after'}[name]
            raise ToolError(error, f"{name} 只接受 {' / '.join(rule['enum'])}。未占用验证额度。")
    port = options.get('port')
    if port is not None and not 1 <= port <= 65535:
        raise ToolError('invalid_verify_arguments', 'port 须在 1 到 65535 之间。未占用验证额度。')
    if options.get('timeout', 300) <= 0:
        raise ToolError('invalid_verify_arguments', 'timeout 必须为正数。未占用验证额度。')
    if options.get('backend') == 'ssh' and not (options.get('host') or '').strip():
        raise ToolError('host_required', 'backend=ssh 需要显式 host，本层不提供 auto 降级。未占用验证额度。')
    if options.get('override_reason') is not None and options.get('verification_purpose') != 'final':
        raise ToolError('override_reason', 'override_reason 仅适用于独立终评。未占用验证额度。')


def _pinned_target(host, port, user):
    gpu = os.environ.get('OPERATOR_AGENT_REQUIRED_GPU_UUID', '').strip()
    if gpu and host:
        return dict(host=host, port=port, user=user, gpu=gpu)


def _reuse_work_dir(run, contract, records, options):
    """Bind a pinned SSH task to its first actual CUDA L2 execution, including JIT failures."""
    from .host_workflow import _verification_materials
    from ..execute.host_task_budget import _verification_round
    target = _pinned_target(options.get('host'), options.get('port'), options.get('user'))
    if options.get('backend') != 'ssh' or not target:
        return None
    for record in records:
        if record.get('status') != 'completed' or not (number := _verification_round(record)):
            continue
        _, result, _ = _verification_materials(run, contract, None, number)
        binding = result['binding']
        directory = binding.get('verified_work_dir')
        if (result['backend'] != 'ssh' or binding.get('pinned_target') != target
                or not isinstance(directory, str) or not directory):
            continue
        if (record['source_hash'] != result['source_hash'] or binding.get('cached_from')
                or not any(v['level'] == 'L2' and v.get('metrics', {}).get('device') == 'cuda'
                           for v in result['verdicts'])):
            raise ToolError('work_dir_binding', 'Missing source-bound CUDA execution for remote directory.')
        requested = options.get('work_dir')
        options['work_dir'] = directory
        return dict(verification_round=number, corrected=bool(requested and requested != directory))


def _guard_host_retry(run, contract_hash, code, purpose, options):
    """Reject redundant pinned agent submissions before reserving a verification."""
    if not os.environ.get('OPERATOR_AGENT_REQUIRED_GPU_UUID', '').strip():
        return
    if options.get('backend', 'mock') in ('mock', 'fake'):
        raise ToolError('pinned_backend_required', 'Pinned GPU task: use backend=ssh. No verification spent.')
    target = _pinned_target(options.get('host'), options.get('port'), options.get('user'))
    if purpose != 'explore' or options.get('backend') != 'ssh' or not target:
        return
    failure = verdict_cache.failed_sources(
        run, target=target, contract_hash=contract_hash, implementation=protocol_identity()
    ).get(code_hash(code))
    level = _level_of(options.get('stop_after'))
    if failure and not (failure['level'] == 'L2' and level == VerificationLevel.L1_COMPILE):
        raise ToolError('unchanged_failed_candidate',
                        f"Already failed {failure['level']} in round {failure['round']}. "
                        f"Use operator_context(phase=repair, verification_round={failure['round']}, "
                        "backend=ssh) and submit modified code. No verification spent.")


def _sealed_final(run, contract, snapshot, options):
    """Read the exact ledger choice. Never infer an evidence directory from a reservation id."""
    from .host_workflow import _verification_materials
    from ..execute.host_task_budget import _verification_round
    item = snapshot.get('best_candidate') or snapshot.get('last_correct_candidate')
    if not item or not item.get('evidence'):
        raise ToolError('host_final_source', 'Independent final requires a complete L2 pass.')
    number = _verification_round(item)
    if not number or Path(item['evidence']) != run/f'verify-{number}'/'result.json':
        raise ToolError('final_selection_source', 'Expected a sealed verification in this task.')
    source, result, directory = _verification_materials(run, contract, options.get('backend', 'mock'), number)
    target = result['binding'].get('pinned_target')
    if (result['round'] != number or code_hash(source) != item['source_hash']
            or (target and target != _pinned_target(options.get('host'), options.get('port'), options.get('user')))):
        raise ToolError('final_selection_source', 'Candidate or pinned verification target changed.')
    if not options.get('stop_after'):
        options['stop_after'] = result.get('stop_after')
    return source, dict(schema=FINAL_SELECTION_SCHEMA, policy='ledger_recommended_default',
        recommended_source=item['source_hash'], recommended_round=number,
        recommended_role=item.get('role'), submitted_source=None, actual_source=item['source_hash'],
        override=False, override_reason=None, reason='sealed_ledger_source',
        recommended_path=str(directory/'candidate.py'), created_at=time.time())


def verify(run_dir: str | Path, code: Optional[str] = None, *, verification_purpose='explore',
           override_reason=None, experiment_id=None, **options) -> dict:
    from ..execute.host_task_budget import HostTaskBudget, HostTaskBudgetError, host_task_enabled
    check_verify_options(dict(options, verification_purpose=verification_purpose,
                              override_reason=override_reason, experiment_id=experiment_id), python=True)
    run = Path(run_dir)
    if not host_task_enabled(run):
        if verification_purpose != 'explore':
            raise ToolError('host_task_required', 'final requires a prepared host task.')
        return _verify_candidate(run_dir, code, verification_purpose=verification_purpose,
                                 **options)
    from .host_workflow import prepared_task
    _, task, contract = prepared_task(run)
    budget = HostTaskBudget(run, contract.hash)
    reservation = None
    final_selection = None
    try:
        if verification_purpose == 'final' and code is None:
            if override_reason is not None:
                raise ToolError('code_required', 'An explicit override needs code or code_file.')
            code, final_selection = _sealed_final(run.resolve(), contract, budget.snapshot(readonly=True), options)
        elif not isinstance(code, str) or not code.strip():
            raise ToolError('code_required', 'verify needs candidate source.')
        elif verification_purpose == 'final':
            code, final_selection = _recommended_final(
                budget.snapshot(readonly=True), run, code, override_reason)
        from .tool_calls import host_context
        owner = host_context(run)
        if owner:
            _guard_host_retry(run, contract.hash, code, verification_purpose, options)
        reused = None
        level = _level_of(options.get('stop_after'))
        admission = None
        if options.get('backend') == 'ssh':
            from ..execute.search_policy import shared_gpu
            state = budget.snapshot(readonly=True)
            if os.environ.get('OPERATOR_AGENT_REQUIRED_GPU_UUID'):
                reused = _reuse_work_dir(run.resolve(), contract, state['records'], options)
            if shared_gpu.enabled(state, 'ssh'):
                try:
                    admission = shared_gpu.admit(budget, state, task.source.kernel_type, options,
                                                 verification_purpose == 'final', owner)
                except shared_gpu.Unavailable as error:
                    raise ToolError(error.reason,
                        '固定卡验证未派发，未扣验证额度。先查看 operator_status，保留同卡和终评预算。',
                        extra=dict(verification_reserved=False, device_event=dict(
                            stage='admission', reason=error.reason, **error.facts))) from error
        reservation = budget.reserve(code_hash(code), purpose=verification_purpose,
            stop_after=level.value if level else None,
            code=code, experiment_id=experiment_id, timeout=options.get('timeout', 300),
            backend=options.get('backend'),
            owner_invocation_id=owner['invocation_id'] if owner else None,
            final_selection=final_selection,
            lease_host=options.get('host') if options.get('backend') == 'ssh' else None)
        if reservation.get('stop_after') is not None:
            options['stop_after'] = reservation['stop_after']
        if admission:
            options['_admission'] = admission
        result = _verify_candidate(run_dir, code, verification_purpose=verification_purpose,
                                   **options)
        if reused:
            result['work_dir_binding'] = reused
        if final_selection is not None:
            result['final_selection'] = final_selection
        snapshot = budget.finish(reservation['id'], result=result)
        reservation = None
        result['verification_purpose'] = verification_purpose
        if verification_purpose == 'final':
            _attach_framework_step(run, result, options)
        if experiment_id is not None:
            # 实验记录是**记录面**，不是判据：写不进去不能把一次已经跑完的验证变成失败。
            # 但也不能静默——记账失败会在这里露出来（调用方看得见 result 里没有配对）。
            from .host_workflow import _record_experiment_verification
            experiment = _record_experiment_verification(
                run, experiment_id, code, result, records=snapshot.get('records') or [],
                contract=contract, backend=options.get('backend'))
            if experiment and os.environ.get("OPERATOR_AGENT_EXPERIMENT_NO_PROFILE") != "1":
                from ..generate.optimize_diagnoser import experiment_feedback
                result['experiment_feedback'] = experiment_feedback(experiment)
        # 对外只给**预算视图**，不给账本快照（2026-12-08）。
        # 为什么：外层模型是**直接读**这个 JSON 的，而账本每轮长一条 —— 把快照整本塞进
        # 回包，回包就随轮次线性长大（第一轮就 13.6 KB），而模型要回答的是「还能不能再验、
        # 下一步做什么」。逐条回执在 `verify-N/`，账本在 `journal.jsonl`，都可按需查。
        # 与 `operator_context` / `operator_resume` 用的是同一个投影口径。
        from .host_workflow import _context_budget
        result['host_task'] = _context_budget(snapshot)
        return result
    except HostTaskBudgetError as error:
        raise ToolError(error.code, error.detail) from error
    except BaseException:
        if reservation is not None:
            budget.finish(reservation['id'], outcome='failed')
        raise


def _attach_framework_step(run, result, options):
    """终评之后的下一步：契约声明了框架验收，就给出**可执行**的那一步。

    终评回包与 `resume` 必须给同一份 —— 宿主在终评后读到「可以交付」、恢复后读到另一套
    参数，这条链就断在交接处（2026-12-08）。给不出下一步不阻断终评：终评本身已经跑完，
    它的证据与账本事实不依赖这一格。
    """
    try:
        from .framework_accept import plan
        step = plan(run, target=dict(
            backend=options.get('backend'), host=options.get('host'),
            user=options.get('user'), port=options.get('port'),
            key_path=options.get('key_path'), work_dir=options.get('work_dir'),
            timeout=options.get('timeout')))
    except Exception:                                  # noqa: BLE001 — 见 docstring
        return
    if step:
        result['next_action'] = step['action']
        result['next_context'] = step


def _require_full_l2(verification: dict, contract, verification_round: int) -> None:
    verdicts = [row for row in verification.get('verdicts') or []
                if isinstance(row, dict) and row.get('level') == 'L2']
    levels = verification.get('levels') or {}
    if levels.get('L2') is not True or len(verdicts) != 1 or verdicts[0].get('passed') is not True:
        raise ToolError('profile_l2_required',
                        f'verification_round {verification_round} has no completed full L2 pass')
    cases = (verdicts[0].get('metrics') or {}).get('correctness', {}).get('cases')
    suite = getattr(contract, 'correctness_suite', None)
    if suite is not None:
        required = sorted(case.case_id for case in suite.cases)
        if (not isinstance(cases, list) or not required
                or any(not isinstance(case, dict) for case in cases)
                or sorted(case.get('case_id') for case in cases) != required
                or not all(case.get('verdict') == 'passed' for case in cases)):
            raise ToolError('profile_l2_required',
                            f'verification_round {verification_round} did not pass the full L2 suite')
    elif not isinstance(cases, list) or not all(
            isinstance(case, dict) and case.get('verdict') == 'passed' for case in cases):
        raise ToolError('profile_l2_required',
                        f'verification_round {verification_round} has no complete L2 case list')


def _profile_logical_bytes(case) -> int:
    total = 0
    for tensor in case.tensors:
        itemsize = _PROFILE_DTYPE_BYTES.get(str(tensor.dtype).lower())
        if itemsize is None:
            return 0
        count = 1
        for dim in tensor.shape:
            count *= int(dim)
        total += count * itemsize
    return total


def profile(run_dir: str | Path, verification_round: int, *, case_index: int = 0,
            backend: str = 'ssh', host: Optional[str] = None, port: Optional[int] = None,
            user: Optional[str] = None, key_path: Optional[str] = None,
            work_dir: Optional[str] = None, timeout: int = 300,
            ncu_path: Optional[str] = None, metric_group: str = 'basic', kind: str = 'ncu') -> dict:
    """Capture one on-demand NCU or NSYS profile for an already-L2-passed candidate."""
    from .host_workflow import _verification_materials, prepared_task
    from ..execute.host_task_budget import HostTaskBudget, host_task_enabled
    from ..execute.profile_budget import ProfileBudget, ProfileBudgetError
    from ..execute.profiling import ncu_profile
    from ..decide.bench_cases import profile_case_spec, profile_input_matches
    if not isinstance(metric_group, str) or metric_group not in ncu_profile.METRIC_GROUPS:
        raise ToolError('profile_metric_group', 'Choose basic or extended metrics')
    if os.environ.get('OPERATOR_AGENT_EXPERIMENT_NO_PROFILE') == '1':
        raise ToolError('profile_disabled', 'Profiling disabled for this control arm')
    timeline = kind == 'nsys'
    if kind not in ('ncu', 'nsys') or (timeline and (ncu_path or metric_group != 'basic')):
        raise ToolError('profile_kind', 'Choose ncu or nsys without NCU options')
    metric_names = ncu_profile.METRIC_GROUPS[metric_group]
    if backend != 'ssh':
        raise ToolError('profile_backend',
                        'operator_profile currently requires backend=ssh (real GPU)')
    if not isinstance(host, str) or not host.strip():
        raise ToolError('host_required',
                        'backend=ssh needs host (a ~/.ssh/config alias or hostname)')
    if type(timeout) is not int or not 1 <= timeout <= 300:
        raise ToolError('profile_timeout_setting', 'timeout must be an integer in [1, 300] seconds')
    run, task, contract = prepared_task(run_dir)
    if not host_task_enabled(run):
        raise ToolError('host_task_required', 'operator_profile requires a bounded host task')
    source, verification, directory = _verification_materials(
        run, contract, backend, verification_round)
    _require_full_l2(verification, contract, verification_round)
    budget = HostTaskBudget(run, contract.hash).snapshot()
    if budget.get('search') and (not budget['can_reserve_exploration']
            or budget['search']['seconds_left'] < budget['search']['final_seconds'] + timeout + 20):
        raise ToolError('search_profile_budget', 'Profiling would consume the independent final reserve.')
    target_options = dict(backend=backend, host=host, user=user, port=port, work_dir=work_dir)
    _reuse_work_dir(run, contract, budget['records'], target_options)
    work_dir = target_options['work_dir']
    # `terminal_deferred` 也算终态：终评已经跑完，只是账本在等框架验收那一步。
    # 对剖析来说两者是一回事 —— 不再有「还在开发中的候选」可剖。
    if budget['terminal'] or budget.get('terminal_deferred'):
        raise ToolError('profile_task_terminal', 'the host task already reached a terminal phase')
    if budget['expired'] or budget['remaining_s'] < 1:
        raise ToolError('profile_deadline', 'the host task deadline leaves no room for a profile')
    if budget.get('unfinished'):
        raise ToolError('profile_task_busy',
                        'a verification is in flight on this task; wait for it to settle '
                        'before starting a profile')
    if type(case_index) is not int or not 0 <= case_index < len(contract.cases):
        raise ToolError('profile_case',
                        f'case_index must be in [0, {len(contract.cases) - 1}]')
    case = contract.cases[case_index]
    spec = profile_case_spec(case)
    logical_bytes = _profile_logical_bytes(case)
    l3 = [row for row in verification.get('verdicts') or []
          if isinstance(row, dict) and row.get('level') == 'L3']
    metrics = (l3[0].get('metrics') or {}) if len(l3) == 1 else {}
    gpu = metrics.get('selected_gpu')
    baseline_performance = (budget.get('baseline') or {}).get('performance') or {}
    cache = ncu_profile.cache_conditions(metrics, baseline_performance)
    if type(gpu) is not int:
        raise ToolError('profile_gpu_unknown',
                        'the verification receipt has no selected GPU; cannot guarantee the same card')
    runtime = (((metrics.get('timing_receipt') or {}).get('calibration_identity') or {})
               .get('runtime') or {})
    gpu_uuid = runtime.get('gpu_uuid') if isinstance(runtime.get('gpu_uuid'), str) else None
    arm = (metrics.get('arm_identity') or {}).get('candidate') or {}
    gpu_name = (arm.get('name') if isinstance(arm.get('name'), str) and arm.get('name')
                else 'NVIDIA H20')
    ledger = ProfileBudget(run)
    try:
        profiles = ledger.snapshot()
    except ProfileBudgetError as error:
        raise ToolError(error.code, error.detail) from error
    if profiles['in_flight']:
        raise ToolError('profile_in_flight', 'another profile is still in flight')
    if profiles['nsys_remaining' if timeline else 'remaining'] <= 0:
        raise ToolError('profile_budget', f'{kind} profile budget exhausted')
    if float(budget['remaining_s']) < 60:
        raise ToolError('profile_deadline',
                        'the remaining task wall clock is too short for a profile (minimum 60 s)')
    wall_cap = min(float(timeout), float(budget['remaining_s']))
    deadline = time.monotonic() + wall_cap
    from . import tool_calls as _tool_calls
    owner_context = _tool_calls.profile_context(run)
    owner = owner_context.get('invocation_id') if isinstance(owner_context, dict) else None
    try:
        reservation = ledger.reserve(timeout_s=wall_cap, kind=kind, owner_invocation_id=owner,
                                     lease_host=host, lease_gpu_uuid=gpu_uuid)
    except ProfileBudgetError as error:
        raise ToolError(error.code, error.detail) from error
    profile_id = reservation['id']
    profile_dir = run / f'profile-{profile_id}'
    started = time.time()
    required_env = {'OPERATOR_AGENT_REQUIRED_GPU': str(gpu),
                    'OPERATOR_AGENT_REQUIRED_GPU_UUID': gpu_uuid or '',
                    'OPERATOR_AGENT_REQUIRED_GPU_NAME': gpu_name or ''}
    previous_env = {key: os.environ.get(key) for key in required_env}
    settled = False
    backend_obj = None
    cleanup = None
    cleanup_s = None
    cleanup_grace_s = None

    def failed(code, detail):
        nonlocal settled
        if not settled:
            ledger.finish(profile_id, status='failed',
                          wall_s=time.time() - started, error=f'{code}: {detail}',
                          cleanup=cleanup, cleanup_s=cleanup_s,
                          cleanup_grace_s=cleanup_grace_s)
            settled = True
        return ToolError(code, detail)

    try:
        profile_dir.mkdir(parents=True, exist_ok=True)
        for key, value in required_env.items():
            if value:
                os.environ[key] = value
            else:
                os.environ.pop(key, None)
        (backend_obj, resolution), backend_log = _quiet(
            _make_backend, backend, host=host, port=port, user=user,
            key_path=key_path, work_dir=work_dir, timeout=int(wall_cap))
        if (Cap.NSYS_PROFILE if timeline else Cap.NCU_PROFILE) not in backend_obj.capabilities:
            raise failed('profile_backend', 'the selected backend lacks this profiler')
        result = backend_obj.profile(source, spec, artifact_dir=profile_dir,
                                     timeout=int(wall_cap), ncu_path=ncu_path,
                                     deadline=deadline,
                                     **({'kind': kind} if timeline else {}),
                                     **({'metric_group': metric_group} if metric_group != 'basic' else {}))
        cleanup = result.get('cleanup')
        cleanup_s = result.get('cleanup_s')
        cleanup_grace_s = result.get('cleanup_grace_s')
        if not result.get('ok'):
            if timeline:
                raise failed(result.get('error') or 'nsys_capture', result.get('detail') or 'NSYS failed')
            log = ((profile_dir / 'ncu.log').read_text(encoding='utf-8', errors='replace')
                   if (profile_dir / 'ncu.log').is_file() else '')
            raw = profile_dir / 'raw.csv'
            if raw.is_file():
                with raw.open(encoding='utf-8', errors='replace') as stream:
                    log += stream.read(4096)
            if 'ERR_NVGPUCTRPERM' in log or 'permission' in log.lower():
                raise failed('ncu_permission', 'NCU cannot read GPU performance counters under this identity')
            if 'ERR_NVGPUCTR' in log or 'resource is unavailable' in log.lower():
                raise failed('ncu_busy', 'GPU counters are busy')
            if 'metric' in log.lower() and any(word in log.lower() for word in
                                                ('unsupported', 'not found', 'unknown', 'unrecognized')):
                raise failed('ncu_metric_unsupported', 'NCU does not support this metric group')
            if 'no kernels were profiled' in log.lower():
                raise failed('ncu_empty', 'No kernels in the capture range')
            if 'command not found' in log or 'No such file' in log:
                raise failed('ncu_missing', result.get('detail') or 'ncu executable not found')
            raise failed(result.get('error') or 'profile_failed',
                         result.get('detail') or log[:400] or 'NCU run failed')
        if timeline:
            import sqlite3
            from ..execute.profiling.nsys_profile import analyze
            try:
                ranges = analyze(profile_dir / 'report.sqlite')
            except (OSError, ValueError, sqlite3.Error, TypeError) as error:
                raise failed('nsys_unreadable', str(error))
            target = [r for r in ranges if r['range'] == 'candidate']
            if len(target) != 1 or target[0]['attribution'] != 'matched':
                raise failed('nsys_unattributed', 'Expected one attributed candidate range')
            summary = dict(launches=ranges, totals=target[0], range_ok=True, decoy_seen=False)
            comparison = dict(match=None, reasons=[])
        else:
            required_files = ('raw.csv', 'report.ncu-rep', 'reexport.csv', 'result.json', 'rc')
            missing = [name for name in required_files if not (profile_dir / name).is_file()]
            if missing:
                raise failed('profile_report_missing',
                             'missing NCU artifacts: ' + ', '.join(missing))
            try:
                launches = ncu_profile.parse_raw_csv(
                    (profile_dir / 'raw.csv').read_text(encoding='utf-8'), metric_group=metric_group)
                reexport = ncu_profile.parse_raw_csv(
                    (profile_dir / 'reexport.csv').read_text(encoding='utf-8'), metric_group=metric_group)
            except ncu_profile.NcuReportError as error:
                raise failed('ncu_empty' if error.code in ('no_header', 'no_launches')
                             else 'profile_report_unreadable', str(error))
            except (OSError, UnicodeError, ValueError) as error:
                raise failed('profile_report_unreadable', str(error))
            summary = ncu_profile.summarize(launches, range_name='candidate',
                                            logical_bytes=logical_bytes or None)
            if summary['decoy_seen']:
                raise failed('profile_decoy_captured',
                             f'decoy kernels reached the range: {summary["decoy_kernels"]}')
            if not summary['range_ok']:
                raise failed('profile_range_mismatch',
                             'some captured launches are outside the candidate NVTX range')
            comparison = ncu_profile.compare(launches, reexport)
            if not comparison['match']:
                raise failed('profile_reexport_mismatch',
                             '; '.join(comparison['reasons'][:4]) or 're-export differs')
        runner_path = profile_dir / 'result.json'
        runner = json.loads(runner_path.read_text(encoding='utf-8'))
        if runner.get('success') is not True:
            raise failed('profile_runner_failed', runner.get('error') or 'candidate did not run')
        if not profile_input_matches(case, runner):
            raise failed('profile_input_drift', 'Captured BF16 input or device readback differs from contract')
        capture = result.get('capture_identity') or {}
        if capture:
            from ..execute.gpu_lease import full_uuid
            if (not full_uuid(gpu_uuid) or full_uuid(gpu_uuid) != full_uuid(capture['uuid'])
                    or full_uuid(gpu_uuid) != full_uuid(runner.get('gpu_uuid'))
                    or capture['driver'] != runtime.get('driver')
                    or any(runner.get(k) != runtime.get(k) for k in ('torch', 'triton'))):
                raise failed('profile_target_drift', 'Capture and verification environments differ')
        environment = dict(host=host, port=port or 22, uid=capture.get('uid'),
                           driver=capture.get('driver'), cuda=runtime.get('cuda'),
                           torch=runner.get('torch'), triton=runner.get('triton'))
        files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in sorted(profile_dir.iterdir()) if path.is_file()}
        receipt = dict(
            schema='operator-profile-v1', tool_version=TOOL_VERSION,
            created_at=time.time(), run_dir=str(run), contract_hash=contract.hash,
            verification_round=verification_round, source_hash=code_hash(source),
            source=str(directory / 'candidate.py'),
            source_evidence=str(directory / 'result.json'),
            case=dict(index=case_index, name=getattr(case, 'name', None),
                      seed=int(case.seed),
                      tensors=[tensor.to_dict() for tensor in case.tensors],
                      digest=spec.get('digest'), logical_bytes=logical_bytes),
            gpu=dict(index=gpu, uuid=gpu_uuid, name=gpu_name),
            ncu=dict(path=result.get('ncu'), version=result.get('ncu_version'),
                     args=result.get('command'), metrics=list(metric_names),
                     metric_group=metric_group, units='bytes-ns-sectors-pct-v1',
                     environment=environment,
                     replay='kernel', cache_control='none', clock_control='none',
                     nvtx_range='candidate'),
            cache_conditions=cache,
            launches=summary['launches'], totals=summary['totals'],
            decoy_seen=summary['decoy_seen'], range_ok=summary['range_ok'],
            reexport=dict(match=comparison['match'], reasons=comparison['reasons']),
            runner=dict(success=runner.get('success'), warmup=runner.get('warmup'),
                        decoy=runner.get('decoy'), checksum=runner.get('checksum')),
            wall_s=time.time() - started, cleanup=cleanup, cleanup_s=cleanup_s,
            cleanup_grace_s=cleanup_grace_s, profile_id=profile_id, hashes=files)
        if timeline:
            receipt.update(schema='operator-nsys-v1', kind=kind,
                           nsys=dict(version=result['version'], command=result['command'],
                                     environment=environment))
            for key in ('ncu', 'cache_conditions', 'reexport', 'decoy_seen'):
                receipt.pop(key)
        receipt_path = profile_dir / 'receipt.json'
        write_once_artifact(receipt_path, json.dumps(receipt, ensure_ascii=False,
                                                     sort_keys=True).encode('utf-8'))
        members = dict(files)
        members['receipt.json'] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        binding = dict(source_hash=code_hash(source), contract_hash=contract.hash,
                       verification_round=verification_round,
                       case_digest=spec.get('digest'), profile_id=profile_id)
        complete_path = profile_dir / 'complete.json'
        write_once_artifact(complete_path, json.dumps(
            dict(schema='operator-profile-complete-v1', evidence_complete=True,
                 binding=binding, files_sha256=members),
            ensure_ascii=False, sort_keys=True).encode('utf-8'))
        ledger.finish(profile_id, status='completed', receipt=str(receipt_path),
                      wall_s=time.time() - started, cleanup=cleanup, cleanup_s=cleanup_s,
                      cleanup_grace_s=cleanup_grace_s)
        settled = True
        if timeline:
            return dict(receipt, ok=True, workflow='host', receipt=str(receipt_path),
                        evidence=str(complete_path), hashes=members, profiles=ledger.snapshot(),
                        host_task=HostTaskBudget(run, contract.hash).snapshot(),
                        backend_resolution=resolution, model_calls=0, context_owner='host')
        return dict(ok=True, workflow='host', run_dir=str(run),
                    contract_hash=contract.hash, verification_round=verification_round,
                    source_hash=code_hash(source), profile_id=profile_id,
                    receipt=str(receipt_path), evidence=str(complete_path),
                    case=receipt['case'], gpu=receipt['gpu'], ncu=receipt['ncu'],
                    cache_conditions=cache,
                    launches=summary['launches'], totals=summary['totals'],
                    range_ok=receipt['range_ok'], decoy_seen=receipt['decoy_seen'],
                    reexport=receipt['reexport'], hashes=members,
                    cleanup=cleanup, cleanup_s=cleanup_s,
                    cleanup_grace_s=cleanup_grace_s,
                    profiles=ledger.snapshot(),
                    host_task=HostTaskBudget(run, contract.hash).snapshot(),
                    backend_resolution=resolution, model_calls=0, context_owner='host')
    except ToolError as error:
        if not settled:
            ledger.finish(profile_id, status='failed', wall_s=time.time() - started,
                          error=f'{getattr(error, "code", "profile_failed")}: '
                                f'{getattr(error, "detail", str(error))}',
                          cleanup=cleanup, cleanup_s=cleanup_s,
                          cleanup_grace_s=cleanup_grace_s)
            settled = True
        raise
    except Exception as error:                   # noqa: BLE001 - receipt must stay truthful
        if not settled:
            ledger.finish(profile_id, status='failed', wall_s=time.time() - started,
                          error=f'profile_failed: {type(error).__name__}: {error}',
                          cleanup=cleanup, cleanup_s=cleanup_s,
                          cleanup_grace_s=cleanup_grace_s)
            settled = True
        raise ToolError('profile_failed', f'{type(error).__name__}: {error}') from error
    finally:
        if not settled:
            cleanup = 'not_started'
            cleanup_started = time.monotonic()
            if backend_obj is not None and callable(getattr(backend_obj, 'cleanup_profile', None)):
                try:
                    cleanup = backend_obj.cleanup_profile(profile_dir)
                except Exception as error:       # noqa: BLE001 - best effort
                    cleanup = f'failed:{type(error).__name__}'
            cleanup_s = time.monotonic() - cleanup_started
            try:
                ledger.finish(profile_id, status='cancelled',
                              wall_s=time.time() - started,
                              error=f'interrupted; cleanup={cleanup}',
                              cleanup=cleanup, cleanup_s=cleanup_s)
            except Exception:                    # noqa: BLE001 - keep the original failure
                pass
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _environment_of(backend_obj) -> dict:
    """缓存键用的环境身份。探测失败 ⇒ 空身份 ⇒ 本次缓存关闭（fail closed）。"""
    try:
        hw_info, _ = _quiet(backend_obj.get_hardware_info)
    except Exception:
        hw_info = {}
    return verdict_cache.environment_identity(
        hw_info, getattr(backend_obj, 'fingerprint_label', ''))


def _replay_failure_knowledge(evidence, full: dict, source_hash: str) -> dict:
    """回放路径的失败知识: 原判定已经记过的那几条 + 此刻的近失清单。

    **不重复写库**: 回放没有产生新的失败, 再写一次只是把同一条更新一遍。

    ⚠️ **它坏了也不能拦住回执落盘** (评审 P1): 这一段是**附加诊断**, 不是回执的前提。
    它读的是**磁盘上别的轮次**的回执 —— 一份无关的、更早的坏回执 (合法 JSON 但不是
    对象, 比如 `null`) 就足以让整段炸掉, 而炸掉的后果是**这一轮的回执也没写出来**
    (实测: 命中缓存的那一轮, result.json 与 complete.json 都没落盘)。

    所以: 出错就降级成一条 `error` 说明, 回执照常落盘 (判决与回执才是主流程)。
    """
    original = full.get("failure_knowledge") or {}
    try:
        near_miss = verdict_cache.failed_sources(evidence.run).get(source_hash)
    except Exception as exc:                            # noqa: BLE001 — 附加诊断不该拖垮主流程
        return dict(recorded=list(original.get("recorded") or []),
                    near_miss={},
                    known=list(original.get("known") or []),
                    error='%s: %s' % (type(exc).__name__, exc))
    return dict(recorded=list(original.get("recorded") or []),
                near_miss=near_miss or {},
                known=list(original.get("known") or []))


def _replay_cached(evidence, cached, *, source, contract, backend, resolution,
                   origin, level, environment, backend_log) -> dict:
    """命中缓存：新证据目录 + 原判定逐字回放，标清来源；不执行候选。

    预算门要求每次派发独立证据，所以回放也占一个完整证据目录；`cache_hit` 与
    `cached_from` 让审计能走回原始执行。预算照扣（单位是派发，不是 GPU 秒）。

    ⚠️ **先组装, 后落盘** (评审 P1): 组装这一步只读那份命中回执的内容 (裁
    `message`、裁 `metrics`、拼 payload) —— 它要是结构不对, 这里就会抛。而**落盘是
    write-once 的**: `report.md` 写出去就收不回来 ⇒ 炸在半路的话, 这一轮既没有回执、
    也不能重新验证 (同一份 `report.md` 写第二次会撞上 write-once)。所以组装不出来
    ⇒ 返回 None ⇒ **当作没有缓存命中, 让本轮重新验证**。
    """
    full = cached["payload"]
    cached_from = dict(round=cached["round"], evidence=cached["evidence"],
                       source_hash=full.get("source_hash"),
                       created_at=full.get("created_at"))
    try:
        verdicts = full.get("verdicts") or []
        compact = [{"level": v.get("level"), "passed": v.get("passed"),
                    "message": (v.get("message") or "")[:600],
                    "metrics": _selected_metrics(v.get("metrics") or {})} for v in verdicts]
        # 报告不照抄：归因是**本次提交**的声明，旧报告里的来源/轮次/生成时间属于另一轮。
        report_text = (
            "# 判定回放（cache hit）\n\n"
            f"- 候选来源: `{origin}` (调用方**声明**的归因, 不进判据)\n"
            f"- 本轮未执行候选；判定逐字回放自 verify-{cached['round']}\n"
            f"- 原始证据: {cached['evidence']}\n"
            f"- 原始报告: {full.get('report') or '(无)'}\n"
            f"- 契约哈希: `{contract.hash}`\n"
            f"- 源码哈希: `{source['source_hash']}`\n"
            f"- 判定: {json.dumps(full.get('levels'), ensure_ascii=False)}\n")
        log = backend_log + f"[cache] 命中 verify-{cached['round']} 的判定，未执行候选\n"
        payload = {
            "ok": True,
            **tool_context(backend),
            "run_id": evidence.run.name,
            "round": evidence.index,
            "contract_hash": contract.hash,
            "backend": backend,
            "backend_resolution": resolution,
            "stop_after": level.value if level else None,
            "candidate_origin": origin,
            "levels": full.get("levels"),
            "passed": full.get("passed"),
            "verdicts": compact,
            "route": full.get("route"),
            "eligibility": full.get("eligibility"),
            "validity": full.get("validity"),
            "conflict": full.get("conflict"),
            "log": str(evidence.run / f"verify-{evidence.index}.log"),
            "evidence": str(evidence.path / "result.json"),
            **source,
            "environment": environment,
            "notes": [],
            "cache_hit": True,
            "cached_from": cached_from,
            # 回放也要说得出「这份源码已经判死过」: 命中缓存的那一次本身就是一份失败,
            # 宿主看不到这条就会以为「再验一遍也许能过」—— 而结论不会变。
            "failure_knowledge": _replay_failure_knowledge(evidence, full, source["source_hash"]),
        }
    except Exception as error:            # noqa: BLE001 — 组装不出来 ⇒ 当作没有命中
        # 说得出它坏在哪 (写进绑定 ⇒ 落进回执): 「静默地不缓存」与「查过了没缓存」
        # 长得一样, 而后者会让宿主以为「这份判定复现不了」。
        evidence.binding["cache_replay_error"] = "%s: %s" % (type(error).__name__, error)
        return None
    # ── 落盘从这里开始 (write-once: 过了这一段就不许再退回「重新验证」) ──
    evidence.binding["cached_from"] = cached_from
    report_path = evidence.write_text("report.md", report_text)
    payload["report"] = report_path
    evidence.write_text("execution.log", log)
    evidence.finish({**payload, "verdicts": verdicts},
                    legacy_payload=payload, legacy_log=log)
    return payload


def _bind_prepared_tolerance(task, contract, recorded_payload):
    frozen = (recorded_payload.get("contract") or {}).get("tolerance")
    if frozen is None:
        # 老载荷缺少容差时，运行时判定和证据都按未冻结处理。
        return replace(contract, tolerance=None), None

    current = contract.tolerance
    if isinstance(frozen, dict) and current is not None:
        differing = sorted(key for key in frozen.keys() | current.keys()
                           if type(frozen.get(key)) not in (int, float)
                           or frozen[key] != current.get(key))
        if not differing:
            task.constraints.bind_frozen_tolerance(frozen)
            return replace(contract, tolerance=frozen), None
        frozen = {key: frozen.get(key) for key in differing}
        current = {key: current.get(key) for key in differing}
    return contract, {
        "ok": False, "error": "judge_tolerance_drift",
        "detail": "prepare 时记录的容差与当前判据不一致，拒绝验证",
        "frozen": frozen, "current": current,
    }


def _case_shapes(contract) -> tuple:
    """主用例的输入形状与 dtype ({名字: 形状} / {名字: dtype})。

    它是「这次读数发生在哪个形状上」的身份 —— 曲线按形状索引时靠它把两次读数认成
    「同一个形状」。契约没声明具体输入 ⇒ 取不到 ⇒ 空 dict (不猜)。
    """
    shapes, dtypes = {}, {}
    for case in (getattr(contract, "cases", None) or ()):
        for tensor in (getattr(case, "tensors", None) or ()):
            name = getattr(tensor, "name", "")
            if not name:
                continue
            shapes[name] = [int(d) for d in (getattr(tensor, "shape", None) or ())]
            dtypes[name] = str(getattr(tensor, "dtype", "") or "")
        break
    return shapes, dtypes


def _case_rooflines_of(l3_metrics: dict, primary_axes) -> dict:
    """这一轮里**每个形状**各一条的轴与读数 (逐 case 账本 ⇒ 曲线按形状索引)。

    为什么**不**拆成多条轮次: 轮次表 (`core/report._rounds`) 与跨轮的尺子一致性
    (`decide/measurement.cross_round_ruler`) 都按**轮**算分母, 多塞几条会改它们的
    分母 —— 那是判据, 不是这一片的读者。所以逐形状的读数挂在**同一轮**的另一格里。

    为什么**去重主 case**: 账本里主 case 那一行是主读数的**副本**, 连它一起收就是
    同一次测量数两遍。而「样本够不够」正是那道门 (`core/achievable.MIN_SAMPLES_FOR_PCT`),
    重复计数会把门提前打开 —— 那是判据被绕过, 不是曲线变厚。

    去重按**读数**判 (轴相同且 gflops 相同 = 同一次测量), 不按 case 键判: 两个不同
    的形状完全可能给出一样的轴与速率, 那是**两次**测量, 该收两次。
    """
    cases = (l3_metrics or {}).get("cases") or {}
    if not isinstance(cases, dict):
        return {}
    primary_gflops = (l3_metrics or {}).get("gflops")
    out = {}
    for case_key, row in cases.items():
        if not isinstance(row, dict):
            continue
        axes = row.get("roofline_analysis")
        if not isinstance(axes, dict) or not axes:
            continue
        gflops = row.get("gflops")
        if primary_axes is not None and axes == primary_axes and gflops == primary_gflops:
            continue                       # 主 case 的副本: 同一次测量, 不收第二遍
        out[str(case_key)] = {"roofline": dict(axes), "gflops": gflops,
                              "measurement_validity": row.get("measurement_validity")}
    return out


def _hardware_constraints(task) -> dict:
    """目标硬件的结构约束清单 (**同一个生产者**, 生成侧与回执侧共用)。

    为什么回执也要带它: 产物里若只有源码与判决, 事后的人说不清「这个核当时是在
    什么约束下写的」—— 而约束变了 (换了卡 / 改了档) 时, 同一个核的处境就变了。
    生产者在 `generate/structural_constraints` (那里才有 smem 上界的同一个口径);
    这里只引用, 不复制第二份实现。
    """
    from ..generate.structural_constraints import structural_constraints
    return structural_constraints(getattr(task, "target", None))


def _backend_kind(backend_obj, requested: str) -> str:
    """这一轮**实际**用的后端身份 (kind): `'fake'` / `'mock'` / `'local'` / `'ssh'`。

    为什么不能拿 `label` 当身份: label 是**给人看的实例描述**
    (`SSHExecutor@host (cuda 12.1)` / `LocalExecutor (CPU)` / `NoisyBackend`), 而读侧
    (生成上下文) 手里只有**请求的后端** (`'ssh'`)。两者逐字不等 ⇒ 资产面按 backend
    过滤会**永远匹配不上**, 于是隔离「看起来生效了」(其实一条都没发出去); 反过来,
    哪天 label 恰好撞上, mock 与真机就串了 —— 评审 P2 说的正是这件事。

    ⚠️ `resolution.resolved` 里装的是 **label** (不是种类!) —— `Resolution` 那两个字段
    的分工是: `requested` = 解析出来的**mode**, `resolved` = 解析到的**显示名**。拿
    `resolved` 当种类会得到一个永远不匹配的串, 于是过滤静默失效。

    所以身份取 **mode** (`RemoteExecutor.resolution.requested`: 'local' / 'ssh' /
    'auto'); 认不出 (mock / fake 没有解析记录) ⇒ 退回**请求**的那个 ——
    `make_backend` 是 name→后端 的一一映射, 两者本来就一致。

    ⚠️ 降级 (`auto` → 本机 CPU) 按**实际跑的**记 `'local'`: 那次读数是本机 CPU 的
    读数, 把它算进真机的语料就是拿控制机的数冒充现场。
    """
    resolved = getattr(backend_obj, "resolution", None)
    mode = str(getattr(resolved, "requested", "") or "")
    degraded = bool(getattr(resolved, "degraded", False))
    if mode in ("fake", "mock", "local", "ssh"):
        return mode
    if mode == "auto" and degraded:
        return "local"
    name = str(requested or "")
    return name if name in ("fake", "mock", "local", "ssh") else ""


def _failure_knowledge(run: Path, task, contract, results, route, source_hash: str,
                       source: str = "", backend: str = "") -> dict:
    """失败知识: 这一次失败被记成了什么, 以及此前已知的同类失败。

    三块, 各有各的来源与门 —— 混在一起就成了「一句说不清的话」:

    * `recorded` —— 这一次写进负样本库的那几条 (性质 / 签名 / 形状)。**写者**:
      负样本库一直有落盘、有复发门、有检索面, 却没有任何东西往里写 (旧内层循环
      退役时那个写者跟着没了) —— 于是「同类失败在几个任务上出现过」永远数不到 3,
      复发门永远不开, 负样本库恒为空。
    * `near_miss` —— **这份源码**在本次运行里已经决定性失败过的那一次。外部一手
      (arXiv:2608.02712) 把「编过了但算错了」叫 near-miss, 而那一篇的核心结论是
      「**修**它, 别**重生成**它」。它是**事实** (不是教训), 所以不受复发门约束。
    * `known` —— 负样本库里这个算子**已经知道的**失败 (**不含本轮刚写的那几条**,
      它们已经在 `recorded` 里)。从**磁盘重放**回来的记录过两道门
      (`FailureDatabase.usable`: 跨任务复发门 + 可复用门), 所以数值容差类的近失
      不会从这里进来 —— 让语料去教模型放宽数值门是在给 reward hacking 建库。
      **本进程内新写的记录不过门** (那是本轮自己刚发生的事, 不是「历史教训」)。

    设施类与静默类失败**不记**: 那不是候选的错, 记下来会变成「上次这个算子失败过」
    的假先验。

    ⚠️ **它坏了也不能拦住回执落盘** (评审 P1): 失败知识是**附加诊断**, 不是回执的
    前提。语料坏了 (一行 `null` 就能让重放炸掉) 也不能让一次验证白跑 —— 那等于把
    一次成功的验证变成「什么都没有」。所以这里把错误**说清楚**并返回, 验证照常落盘。
    """
    from ..core.kernel_db import (case_identity as kdb_case_identity, failure_db,
                                  failure_outcome_of, failure_state_of,
                                  record_verification_failure)
    from ..core.run_contract import semantics_id as _contract_semantics_id
    from ..core.run_contract import stable_task_id as _run_stable_task_id
    try:
        db = failure_db()
    except Exception as exc:                            # noqa: BLE001 — 语料读不出来 ≠ 回执落不了盘
        return dict(recorded=[], near_miss={}, known=[], by_state={},
                    error='%s: %s' % (type(exc).__name__, exc))
    kind = getattr(route, "kind", "") or ""
    outcome = failure_outcome_of(kind)
    # 契约冻结后只剩 kernel_type (目标硬件与 DSL 留在任务上) —— 负样本是按
    # (算子, 硬件, DSL) 检索的, 所以三样都要。
    kernel_type = (getattr(contract, "kernel_type", "")
                   or getattr(getattr(task, "source", None), "kernel_type", "") or "")
    hardware = getattr(getattr(task, "target", None), "hardware", "") or ""
    dsl = getattr(getattr(task, "target", None), "dsl", "") or ""
    # **稳定**任务 ID (prepare 定的那个): 每次 verify 都重建 TaskSchema, 它的 id 是
    # 现生成的 ⇒ 同一任务里连烧三轮会被记成三个任务, 复发门当场烧穿 (评审 P2)。
    # 认不出 (run.json 与任务账本都没有) ⇒ **空串** = 身份未知 ⇒ 该记录不参与跨任务
    # 复发计数 (见 `FailureDatabase.recurrence`)。
    task_id = _run_stable_task_id(run)
    precision = str(getattr(getattr(getattr(task, "constraints", None), "precision", None),
                            "value", "") or "")
    semantics_id = _contract_semantics_id(contract)
    recorded = []
    identities_total = 0       # 这一轮**见到**的失败身份数 (去重后)
    identities_written = 0     # 实际写进库里的那些
    if outcome:
        # **先收集, 再统一排序与截断** —— 截断的顺序很重要 (见下面那条纪律)。
        candidates = []
        for r in results:
            if getattr(r, "passed", True):
                continue
            text = (getattr(r, "error_log", "") or getattr(r, "message", "") or "")
            # 形状归因: 用**失败的那几组**的 case 身份 (verifier 把它写进了结果的
            # metrics 的 `failed_cases`); 判不出来 ⇒ **未知** (空串), 不拿首个用例顶 ——
            # 多形状任务里 32×32 通过、64×64 失败时, 记成 32×32 就是把这份失败
            # 发给了另一个形状的任务 (评审 P2)。编译失败与形状无关 ⇒ 也是未知。
            #
            # ⚠️ **一份失败可能有几处身份**: 主输入过了、套件里的边界形状没过 ⇒ 失败在
            # 套件的那一条 (评审 P2)。只记第一处的话, 剩下的那处就永远取不到。
            #
            # ⚠️ **去重的键是 (形状, 用例身份), 不是形状** (评审 P2): 同一形状下有
            # 多份套件用例 (contiguous 与 strided 各一份), 核可能只在其中一份上挂 ——
            # 只按形状去重会把「在 strided 上挂过」与「在 contiguous 上挂过」并成一条,
            # 而**丢掉 case_id 与 layout** ⇒ 读侧分不出哪一份是当前故障的同类起点,
            # 只能按形状混排 (评审实测: 与当前故障同一 strided 用例的那份被挤到后面,
            # 给出去的是两份在 contiguous 用例上死过的源码)。
            metrics = getattr(r, "metrics", None) or {}
            identities = metrics.get("failed_cases")
            usable = ([i for i in identities if isinstance(i, dict)]
                      if isinstance(identities, list) else [])
            if not usable:
                # 清单**在但全是坏条目** ⇒ 退回便捷写法那一格, 而不是「什么都不记」:
                # 静默不记 = 这条失败从语料里消失 = 少一条负样本 (缺证据 ≠ 0, 但
                # 「有一条便捷身份」是证据, 不用白白丢掉)。
                usable = [dict(shape_key=str(metrics.get("failed_case_key") or ""))]
            seen_keys = set()
            for identity in usable:
                failed_shape = str(identity.get("shape_key") or "")
                # **用例身份** (case_id + layout): 形状逐字相同但布局不同的两份套件
                # 用例要分开记 (见上面的警告)。生产者是 `core.kernel_db.case_identity`
                # —— 一个事实一处生产。
                identity_key = kdb_case_identity(identity.get("case_id"),
                                                 identity.get("layout"))
                dedup_key = (failed_shape, identity_key)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                candidates.append((failed_shape, identity_key,
                                   getattr(getattr(r, "level", None), "value", "") or "",
                                   text, kind))
        identities_total = len(candidates)
        # ⚠️ **截断先保形状覆盖** (评审外的自查): 顺序截断会把「某个形状**唯一**的
        # 那一处」切掉 ⇒ 那份形状在语料里就一条都不剩 ⇒ 形状级的检索也断了。而
        # 「每个形状至少留一处」正是切片前那版（「按形状记一条」）的保证 ⇒ 顺序覆盖
        # 不得比它差。所以: 每个形状的第一处先留, 剩下的名额再按顺序补。
        picked = []
        seen_shapes = set()
        for index, item in enumerate(candidates):
            if item[0] not in seen_shapes:
                seen_shapes.add(item[0])
                picked.append(index)
        chosen = set(picked)
        for index in range(len(candidates)):
            if len(picked) >= MAX_FAILURE_IDENTITIES_PER_ROUND:
                break
            if index not in chosen:
                chosen.add(index)
                picked.append(index)
        for index in picked[:MAX_FAILURE_IDENTITIES_PER_ROUND]:
            failed_shape, identity_key, level, text, route_kind = candidates[index]
            rec = record_verification_failure(
                db, task_id=task_id, kernel_type=kernel_type, hardware=hardware,
                dsl=dsl, level=level,
                error_text=text, route_kind=route_kind, shape_key=failed_shape,
                source=source, source_hash=source_hash,
                backend=backend, precision=precision, semantics_id=semantics_id,
                case_identity=identity_key)
            if rec is not None:
                identities_written += 1
                recorded.append(dict(outcome=rec.outcome, signature=rec.signature,
                                     level=rec.level, shape_key=rec.shape_key,
                                     case_identity=rec.case_identity,
                                     failure_id=rec.failure_id))
    near_miss = verdict_cache.failed_sources(run).get(source_hash)
    mine = {row["failure_id"] for row in recorded}
    known = []
    for rec in db.search_by_context(kernel_type=kernel_type, dsl=dsl,
                                    hardware=hardware, limit=3):
        if rec.failure_id in mine:
            continue          # 本轮刚记的那几条已经在 `recorded` 里, 不重复报
        known.append(dict(outcome=rec.outcome, signature=rec.signature, level=rec.level,
                          shape_key=rec.shape_key, root_cause=rec.root_cause,
                          lessons=list(rec.lessons)[:3]))
    # 按**状态**分组: 宿主下一轮要什么知识, 取决于「刚发生什么」——
    # 编译失败要的是写法规则, 数值失败要的是边界与误差形态, 跑慢要的是轴与余量。
    # 分组只是**把已有的条目按性质摆好**, 不新增判断。
    #
    # 分组键是**失败状态** (`failure_route.Route.kind` 那一档: compile / numeric /
    # performance), 不是失败性质 —— 因为宿主拿到回执里的 `route.kind` 就能直接
    # 当键取用, 也正好是技能装配 (`generate/prompt_manager._SKILL_SECTION_STATES`)
    # 认的那个词: 两个机制这样才接得上。归不出来的归到 `unclassified` (不是 route
    # kind 里的任何一档, 所以不会与某个状态撞名)。
    by_state = {}
    for row in list(known) + list(recorded):
        state = failure_state_of(row.get("outcome") or "") or FAILURE_STATE_UNCLASSIFIED
        by_state.setdefault(state, []).append(row)
    return dict(recorded=recorded, near_miss=near_miss or {}, known=known,
                by_state=by_state,
                identities_total=identities_total,
                # **没写下的那几处也要说得出** (缺证据 ≠ 0): 「记了 16 处」与「只有 16
                # 处」是两件事 —— 前者还剩几处没记, 不说出来的话宿主会以为全记下了。
                identities_dropped=identities_total - identities_written,
                **_corpus_note(db))


def _corpus_note(db) -> dict:
    """语料本身的状态: **坏行被跳过了几行**。

    为什么: 语料坏了不该拖垮回执 (评审 P1), 但「跳过了 3 行」与「语料本来就是空的」
    也不该长得一样 —— 前者是**这次没读全**, 后者是**本来就没有**。不说出来的
    后果是: 宿主以为「没有同类失败」, 于是重新生成一份 (而语料里其实有)。
    """
    skipped = int(getattr(db, "disk_skipped_lines", 0) or 0)
    return {"corpus_skipped_lines": skipped} if skipped else {}


def _failure_knowledge_safe(*args, **kwargs) -> dict:
    """失败知识的**兜底**: 它坏了也不能拦住验证回执落盘 (评审 P1)。

    为什么要有这一层: 失败知识读的是**磁盘上的语料**, 而语料可能坏 (一行 `null`
    就够 —— 重放时 `ev.get("event")` 直接 AttributeError)。它在**验证执行完成之后、
    `evidence.finish` 之前**被调用, 于是它一炸, 结果是 result.json 与
    complete.json **都没写出来**: 一次跑完的验证白跑了, 而连回执都没有 —— 那是最贵
    的那种丢失 (实测: 语料里只有一行 `null` 时, **正确**候选也抛异常, 产物为空)。

    所以: 失败知识是**附加诊断**, 它的异常降级成「一条说明 + 空的失败知识」,
    判决与回执照常落盘。
    """
    try:
        return _failure_knowledge(*args, **kwargs)
    except Exception as exc:                            # noqa: BLE001 — 附加诊断不该拖垮主流程
        return dict(recorded=[], near_miss={}, known=[], by_state={},
                    identities_total=0, identities_dropped=0,
                    error='%s: %s' % (type(exc).__name__, exc))


def _verify_candidate(run_dir: str | Path, code: str, *, stop_after: Any = None,
           backend: str = "mock", target_gflops: float = 0.0,
           host: Optional[str] = None, port: Optional[int] = None,
           user: Optional[str] = None, key_path: Optional[str] = None,
           work_dir: Optional[str] = None, timeout: int = 300,
           persistent: bool = False,
           candidate_origin: Optional[str] = None,
           verification_purpose: str = 'explore',
           now: Optional[float] = None, _admission=None) -> dict:
    """对**这一回合**的候选源码做判定；不做候选生成、不做修复、不做搜索。

    `candidate_origin` 只是**归因**：记这份源码自称是谁写的（见 `CANDIDATE_ORIGINS`）。
    它不参与任何判定，省略时记为 `undeclared`。
    """
    if not isinstance(code, str) or not code.strip():
        raise ToolError("code_required", "verify 需要候选源码文本")
    origin = _origin_of(candidate_origin)
    run = Path(run_dir)
    decl_path = run / "declaration.json"
    if not decl_path.is_file():
        raise ToolError("run_not_prepared", f"{decl_path} 不存在；先 prepare")

    declaration = json.loads(decl_path.read_text(encoding="utf-8"))
    recorded_payload = json.loads((run / "contract.json").read_text(encoding="utf-8"))
    recorded = recorded_payload["hash"]
    task = rebuild_prepared_task(run, declaration, recorded_payload)
    try:
        contract = freeze_from_task(task)
    except ValueError as exc:
        raise ToolError("contract_refused", str(exc)) from exc
    if contract.hash != recorded:
        # 与 `workload_codegen_h20` 的「执行必须等于被授权的计划」同一条纪律：
        # 判据在 prepare 之后被改过 ⇒ 这一回合不可比，拒绝而不是「按新的判据继续」。
        return {
            "ok": False, "error": "contract_drift",
            "detail": "run 目录里的契约与当前声明重新冻结出来的哈希不同 —— 判据在回合之间被改过",
            "recorded_hash": recorded, "current_hash": contract.hash,
            **tool_context(backend),
        }

    contract, drift = _bind_prepared_tolerance(task, contract, recorded_payload)
    if drift is not None:
        return {**drift, **tool_context(backend)}

    level = _level_of(stop_after)
    with RoundEvidence(run, "verify", declaration, contract, tool_version=TOOL_VERSION,
                       stop_after=level.value if level else None, now=now) as evidence:
        run = evidence.run
        source = evidence.source("candidate.py", code)
        evidence.binding["source_hash"] = source["source_hash"]
        inputs = [case.materialize() for case in contract.cases]
        # ⚠️ 后端构造/解析**也会 print**（`[RemoteExecutor] SSH 连接成功: …`）。2026-10-18
        # 第一次真机 L1 就撞上了：那行跑到 stdout，把整份 JSON 变成不可解析（真事）。
        # 所以这里与 verify 同一条纪律：库的 stdout 一律收进日志，不进协议流。
        from ..execute.search_policy import shared_gpu
        from ..execute.remote_executor import BackendUnavailable
        try:
            (backend_obj, resolution), backend_log = _quiet(_make_backend,
                backend, host=host, port=port, user=user, key_path=key_path,
                work_dir=work_dir, timeout=timeout, persistent=persistent)
            if _admission:
                card, facts = _admission
                _quiet(lambda: backend_obj.backend.confirm_shared_gpu(card, facts['minimum_mib']))
        except (shared_gpu.Unavailable, BackendUnavailable) as error:
            if not _admission:
                raise
            reason = error.reason if isinstance(error, shared_gpu.Unavailable) else 'gpu_probe_error'
            raise ToolError(reason, '预留后设备复核失败，未启动验证，额度已计入。请查看 operator_status。',
                            extra=dict(verification_reserved=True, device_event=dict(
                                stage='launch', reason=reason, **getattr(error, 'facts', {})))) from error
        environment = _environment_of(backend_obj)
        evidence.binding["environment"] = environment
        if backend == 'ssh' and (target := _pinned_target(host, port, user)):
            evidence.binding['pinned_target'] = target
        lease_path = run/'gpu-lease.json'
        if lease_path.is_file() and backend_obj.selected_gpu_uuid:
            from ..execute.gpu_lease import GpuLeaseBusy, upgrade as upgrade_lease
            lease = json.loads(lease_path.read_text(encoding='utf-8'))
            try:
                upgrade_lease(run, lease['owner'], backend_obj.selected_gpu_uuid)
            except GpuLeaseBusy as error:
                raise ToolError('host_gpu_busy', str(error)) from error
        if verification_purpose == 'explore' and level is not None and level.value in ('L1', 'L2'):
            try:
                cached = verdict_cache.lookup(
                    run, contract_hash=contract.hash, source_hash=source["source_hash"],
                    stop_after=level.value, environment=environment,
                    implementation=evidence.implementation,
                    pinned_target=evidence.binding.get("pinned_target"))
            except Exception as error:                # noqa: BLE001 — 缓存层不许拖垮验证层
                # **坏回执不许挡掉落盘** (评审 P1 那一类): 查找缓存时读到的是**别的轮次**
                # 的回执, 它坏成什么形状都不该让**这一轮**没有回执 —— 一次跑完的验证
                # 白跑, 连回执都没有, 是最贵的那种丢失。
                # 查不到就当**没有缓存** (重新验一遍), 并把这件事**说进日志**。
                cached = None
                backend_log += ("[cache] 跳过缓存查找 (%s: %s); 本轮重新执行\n"
                                % (type(error).__name__, error))
            if cached is not None:
                replayed = _replay_cached(evidence, cached, source=source, contract=contract,
                                          backend=backend, resolution=resolution, origin=origin,
                                          level=level, environment=environment,
                                          backend_log=backend_log)
                if replayed is not None:
                    return replayed
                # **命中项组装不出来** ⇒ 当作**没有缓存命中** (见 `_replay_cached`):
                # 落盘是 write-once 的, 半份回放既没有回执也不能重来 ⇒ 这一轮重新验证。
                backend_log += "[cache] 命中项组装不出来; 本轮重新执行\n"
        verifier = Verifier(backend_obj)
        install_level_recorder(verifier, evidence.path)
        results, verify_log = _quiet(verifier.verify, code, task, inputs, None,
                                     float(target_gflops), None, level)
        # This binding lives only in the sealed local evidence. A failed SSH
        # setup, L1-only run or verdict-cache replay cannot establish it.
        if ('pinned_target' in evidence.binding and any(
                r.level is VerificationLevel.L2_FUNCTION and (r.metrics or {}).get('device') == 'cuda'
                for r in results)):
            evidence.binding['verified_work_dir'] = work_dir or os.environ.get('REMOTE_WORK_DIR', '~/operator_agent')
        log = backend_log + verify_log

        route = classify(results, source=code)
        eligibility = _eligibility_of(results)
        validity = _validity_of(results)
        conflict = _conflict(route, eligibility, validity)

        index = evidence.index
        evidence.write_text("execution.log", log)

        l3 = next((r for r in results if r.level is VerificationLevel.L3_PERFORMANCE), None)
        # 这一轮的**分母原料**: 算术强度与两侧达成率必须**穿过落盘边界** ——
        # 否则「这台卡按形状索引的可达曲线」没有新数据 (doc 42/51 那条曲线自旧内层
        # 循环退役后就只剩历史产物里那批, 再没有新点进来)。
        l3_metrics = dict(getattr(l3, "metrics", None) or {})
        round_record = {
            "round": index,
            "action": "verify",
            "candidate_origin": origin,
            "levels_passed": {r.level.value: r.passed for r in results},
            "speedup": l3_metrics.get("speedup_vs_baseline"),
            "gflops": l3_metrics.get("gflops"),
            "stop_after": level.value if level else None,
            "kernel_type": getattr(getattr(task, "source", None), "kernel_type", "") or "",
        }
        # **缺键 ≠ 空块**: 这一轮没走到 L3 就没有轴 —— 写成空块等于把「没测过」说成
        # 「测了, 值是空」(doc 47 / doc 49 §7.9 同一条纪律)。
        _axes = l3_metrics.get("roofline_analysis")
        if isinstance(_axes, dict) and _axes:
            # 整块复制, **不挑键**: doc 48 那次给落盘键做白名单 (只挑 7 个), 于是算好
            # 的轴在落盘前被丢掉, 那批真机数据的重复基率永久没了、只能重跑。白名单的
            # 问题不是漏了哪几个键, 而是「每加一个键都要记得来这里加一次, 而忘记的
            # 代价是静默的」。
            round_record["roofline"] = dict(_axes)
        _validity = l3_metrics.get("measurement_validity")
        if _validity:
            # 档位是**读数的有效性**: 没有它, 聚合器分不出「这个点有资格定义天花板」
            # 与「这个点是派发开销」(只有 valid 档有资格, doc 50 §7.4)。
            round_record["measurement_validity"] = _validity
        _shapes, _dtypes = _case_shapes(contract)
        if _shapes:
            round_record["input_shapes"] = _shapes
            round_record["input_dtypes"] = _dtypes
        # 逐 case 的读数: 同一轮里**每个形状**各有一条 ⇒ 曲线才真的是「按形状」的
        # (只收主 case 的话, 曲线只长一个形状, 而「按 shape 索引」正是 doc 42 那条
        # 曲线当年长不出来的原因)。
        _case_rooflines = _case_rooflines_of(l3_metrics, round_record.get("roofline"))
        if _case_rooflines:
            round_record["case_rooflines"] = _case_rooflines
        artifact = KernelArtifact(
            kernel_id=f"{run.name}-v{index}",
            task_id=getattr(task, "task_id", ""),
            code=code,
            language="triton" if "import triton" in code else "python",
            verification_results=list(results),
            benchmark_data=l3_metrics,
            iteration_history=[round_record],
        )
        report_path = evidence.write_text("report.md", build_report(artifact=artifact, task=task))

        payload = {
            "ok": True,
            **tool_context(backend),
            "run_id": run.name,
            "round": index,
            "contract_hash": contract.hash,
            "backend": backend,
            "backend_resolution": resolution,
            "stop_after": level.value if level else None,
            "candidate_origin": origin,
            "levels": {r.level.value: bool(r.passed) for r in results},
            "passed": all(r.passed for r in results),
            "verdicts": [{"level": r.level.value, "passed": bool(r.passed),
                          "message": (r.message or "")[:600],
                          "metrics": _selected_metrics(getattr(r, "metrics", None) or {})}
                         for r in results],
            "route": route.as_dict(),
            "eligibility": eligibility,
            "validity": validity,
            "conflict": conflict,
            "report": str(report_path),
            "log": str(run / f"verify-{index}.log"),
            "evidence": str(evidence.path / "result.json"),
            **source,
            "environment": environment,
            "notes": _judgement_notes(contract, getattr(l3, "metrics", None) or {}) if l3 else [],
            # 失败知识: 这一次失败被记成了什么 + 此前已知的同类失败 + 这份源码
            # 在本 run 里是否已经判死过 (近失清单)。**它不改变任何判决** ——
            # 它是给宿主看的下一轮素材 (改源码 / 走修复, 别重生成同一份)。
            #
            # ⚠️ **它坏了也不能拦住回执落盘** (评审 P1): 失败知识是**附加诊断**,
            # 语料坏了 (一行 `null` 就能让重放炸掉) 也不能让一次验证白跑 —— 那等于
            # 把一次成功的验证变成「什么都没有」(result.json 与 complete.json 都没
            # 写出来)。所以这里兜一层: 出错就把错误**说清**并让回执照常落盘。
            "failure_knowledge": _failure_knowledge_safe(
                run, task, contract, results, route, source["source_hash"], code,
                _backend_kind(backend_obj, backend)),
        }
        # `iteration_history` 进**结果文件** (不只进 artifact): 「这台卡按形状索引的
        # 可达曲线」那张表的原料就在这里 (core/achievable.py 读的就是 `result.json`
        # 里的 `iteration_history`) —— 不落这一份, 曲线就只有历史那批点。
        #
        # `hardware_constraints` 也**只**进结果文件, 不进工具回包: 回包是外层模型**直接
        # 读**的 (钉着 < 12 KB), 而约束清单是给**事后**看产物的人用的 —— 产物里若只有
        # 源码与判决, 说不清「这个核当时是在什么约束下写的」。同一份清单, 同一个
        # 生产者 (`generate/structural_constraints`), 生成侧从上下文里读到它。
        full_verdicts = verification_data(results)
        if _admission:
            payload['gpu_admission'] = _admission[1]
            if issue := shared_gpu.measurement_fault(full_verdicts):
                payload['device_event'] = dict(stage='verification', reason=issue)
        evidence.finish({**payload, "verdicts": full_verdicts,
                         "iteration_history": artifact.iteration_history,
                         "hardware_constraints": _hardware_constraints(task)},
                        legacy_payload=payload, legacy_log=log)
        return payload


# ── 动作 0（只读）: capabilities ─────────────────────────────────────────
def _shape_probe_plan(op, dims, dtype, causal=False):
    """(输入占位, 通道标签) —— 让"探哪条通道"只有一处决定。

    标签进回执的 `channel`, 而预登记（R2）按 channel 绑定门控读数: 所以标签必须
    同时说清算子、尺寸、精度与 mask 形态, 否则 matmul 的带宽会被读成 attention 的。
    """
    import numpy as np
    element = np.float16 if dtype == 'fp16' else np.float32
    if op == 'layernorm':
        m, n = dims
        return {"X": np.empty((m, n), dtype=element)}, f'layernorm-{m}x{n}-{dtype}'
    if op == 'fused_layernorm_residual':
        m, n = dims
        return ({"X": np.empty((m, n), dtype=element), "R": np.empty((m, n), dtype=element)},
                f'fused-layernorm-residual-{m}x{n}-{dtype}')
    if op == 'attention':
        b, h, s, d = dims
        inputs = {"Q": np.empty((b, h, s, d), dtype=element),
                  "K": np.empty((b, h, s, d), dtype=element),
                  "V": np.empty((b, h, s, d), dtype=element),
                  "causal": bool(causal)}
        mask = 'causal' if causal else 'nocausal'
        return inputs, f'attention-{b}x{h}x{s}x{d}-{dtype}-{mask}'
    m, n, k = dims
    return ({"A": np.empty((m, k), dtype=element), "B": np.empty((k, n), dtype=element)},
            f'matmul-{m}x{n}x{k}-{dtype}')


def noise_preflight(*, backend='local', reps=5, planned_effect_pct=None, shape=None,
                    op='matmul', dtype='fp16', repeat=8, causal=False,
                    host=None, port=None, user=None, key_path=None, work_dir=None,
                    timeout=300, persistent=False) -> dict:
    """一条命令回答: 这个窗口现在能不能给出可判的性能读数。

    只量**这台机器围绕一个参照核的重复散布**, 不判任何候选、不发任何信用。回执里的
    `action` 三个值: start / hold / refuse —— hold 是「窗口太吵」而不是「候选不行」。

    `shape=[M,N,K]`（matmul）/ `[B,H,S,D]`（attention）给出时改用**目标尺寸的 triton** 探针, 走远端 CUDA event
    通道 (与候选核同一条计时路径)。不给则用小参照核, 那只覆盖计时通道本身 ——
    真机实测: 24×24 参照核在 SSH 上落在远端 `perf_counter` 分支, 量的是主机 CPU。
    """
    from ..decide import calibration
    from ..decide.noise_preflight import MIN_REPS, probe_source, run_preflight
    if type(reps) is not int or reps < MIN_REPS:
        raise ToolError("bad_reps", f"reps 必须是 >= {MIN_REPS} 的整数（当前 {reps!r}）")
    dims = None
    if op in ('attention', 'fused_layernorm_residual') and dtype != 'fp16':
        # attention 目前只有 fp16 profile（`builtin-attention-fp16-cuda-v1`）。
        # 探针可以量别的精度，但那会给出"这个窗口对这个算子可判"的印象，
        # 而那个算子今天根本判不了 —— 直接拒绝，比事后解释便宜。
        raise ToolError("preflight_dtype",
                        f"attention 探针只支持 fp16（当前 {dtype!r}）")
    if shape is not None:
        want = {'layernorm': 2, 'fused_layernorm_residual': 2, 'attention': 4}.get(op, 3)
        if not isinstance(shape, (list, tuple)) or len(shape) != want:
            raise ToolError("bad_shape",
                            f"shape 必须是 {want} 个整数 ("
                            f"{ {2: 'M,N', 4: 'B,H,S,D'}.get(want, 'M,N,K') }), 当前 {shape!r}")
        if any(type(value) is not int for value in shape):
            raise ToolError("bad_shape", f"shape 必须全是整数, 当前 {shape!r}")
        if op == 'attention':
            # 逐位给界: B=1、H=16 是 Scope A 的**正常**取值, 用 matmul 那条
            # [16, 65536] 会把它们判非法（第一次跑就被自己的校验拦住了）。
            b, h, s, d = shape
            if not (1 <= b <= 4096 and 1 <= h <= 4096 and 16 <= s <= 8192):
                raise ToolError("bad_shape",
                                f"attention 探针要求 1<=B<=4096, 1<=H<=4096, 16<=S<=8192"
                                f"（S² 的工作量: S=8192 已是被测任务的 4 倍), 当前 {shape!r}")
            if not (16 <= d <= 256 and d & (d - 1) == 0):
                # 探针用 tl.arange(0, D) 与 (BLOCK_M, D) 的累加器: D 必须是 2 的幂。
                raise ToolError("bad_shape",
                                f"attention 探针的 D 必须是 [16, 256] 内的 2 的幂, 当前 {d!r}")
        elif any(not 16 <= value <= 65536 for value in shape):
            raise ToolError("bad_shape",
                            f"shape 必须是 {want} 个 [16, 65536] 的整数, 当前 {shape!r}")
        dims = list(shape)
        if backend != "ssh":
            # 其它后端的计时不是这张卡的; 尺寸一上 4096 纯 Python 也跑不动。
            # **不静默换成小核** —— 那会把「没量到这张卡」说成合格。
            raise ToolError("preflight_shape_backend",
                            "shape 探针只支持 backend=ssh: 其它后端量不到这张卡的 CUDA event 通道")
    (backend_obj, resolution), _build_log = _quiet(
        _make_backend, backend, host=host, port=port, user=user, key_path=key_path,
        work_dir=work_dir, timeout=timeout, persistent=persistent)
    notes = ["measures the machine around one reference kernel, not any candidate"]
    if dims is None:
        bench = calibration.backend_bench_fn(backend_obj)
        call = lambda: bench(calibration.known_good_kernel, calibration.default_inputs())
        channel = f'backend:{resolution.get("resolved") or backend}'
        notes.append("small reference kernel: this exercises the timing channel, not the GPU; "
                     "pass shape=[M,N,K] to probe a real workload size")
    else:
        # 本地只占位拿 shape/dtype: SSH 侧按 spec 在远端生成数据, 不传几十 MB。
        # 标量（`causal`）走 `_serialize_inputs` 的 scalars 通道按值直传。
        inputs, label = _shape_probe_plan(op, dims, dtype, causal)
        # 每个 episode 内部采 `repeat` 个样本, 再用**各 episode 的中位**算跨轮散布:
        # 与 L3 的做法一致 (真机一次 L3 是 30~46 样本)。reps=5 且每个 episode 只采
        # 1 个样本时, iqr 只是 5 个点上的顺序统计量, 会把手抖放大成 6% 的判决带宽
        # —— 2026-11-07 真机现场就是这个数 (真值 ~0.1%)。
        bench = calibration.source_bench_fn(backend_obj, probe_source(op),
                                            warmup=2, repeat=repeat)
        call = lambda: bench(inputs)
        channel = f'{label}-cuda-event'
        notes.append("the remote runner times the kernel with CUDA events and flushes L2 per run")
    if backend in ("fake", "mock"):
        notes.append("test_only: 这个后端的计时来自模拟或控制机 CPU, 不构成真机窗口证据")
    try:
        receipt, _log = _quiet(
            run_preflight, call, reps=reps, planned_effect_pct=planned_effect_pct,
            channel=channel, identity=dict(resolution, backend=backend, shape=dims),
            notes=notes)
    except ValueError as error:
        raise ToolError("preflight_refused", str(error)) from error
    receipt["test_only"] = backend in ("fake", "mock")
    return receipt


def reconcile_usage(run_dir, arm_a_path, *, plugin_arm='B') -> dict:
    """对账两臂的模型计量: B 读插件账本, A 读声明的 arm log。

    这里只做**读数与判定**, 不推断费用、不把缺失计数当 0、也不因为两边数字接近就
    升级成「同口径」。`sampling_comparability` 要求采样身份逐项**已记录且相等**,
    未记录的字段会以 `unrecorded_sampling` 点名。
    """
    from ..decide.arm_metering import (MeteringError, compare, normalize_arm_document,
                                       normalize_host_ledger)
    run = Path(run_dir)
    policy_path, ledger_path = run/'host-task-policy.json', run/'host-model-budget.json'
    arm_path = Path(arm_a_path)
    for path in (policy_path, ledger_path, arm_path):
        if not path.is_file():
            raise ToolError('usage_input', f'缺少对账输入: {path}')
    try:
        policy = json.loads(policy_path.read_text(encoding='utf-8'))
        state = json.loads(ledger_path.read_text(encoding='utf-8'))
        document = json.loads(arm_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        raise ToolError('usage_input', f'对账输入读不出来: {error}') from error
    try:
        receipt = compare(normalize_arm_document(document),
                          normalize_host_ledger(state, policy, arm=plugin_arm))
    except MeteringError as error:
        raise ToolError(error.code, error.detail) from error
    receipt['inputs'] = dict(run_dir=str(run), policy=str(policy_path),
                             ledger=str(ledger_path), arm_a=str(arm_path))
    receipt['ok'] = True
    return receipt


def capabilities() -> dict:
    """不跑活、不联网：只回答「这台机器上这个壳能做什么」。

    SSH / 本地执行后端**只报存在性与是否接线**，不尝试连接 —— 探测会在无人值守的
    场景里变成一次真实的网络动作，而调用方只是想知道「能不能」。
    """
    from .. import __version__
    from ..decide.bench_cases import known_layouts
    from ..decide.correctness_profiles import (ATTENTION_FAMILY, FUSED_LN_RESIDUAL_FAMILY,
                                               OPERATORS, PROFILE_VERSION)

    def _spec(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            return False

    return {
        "ok": True,
        "version": __version__,
        "tool_version": TOOL_VERSION,
        "backends": {
            "fake": {"wired": True, "requires": ["numpy"], "test_only": True,
                     "notes": ["始终离线；CPU 执行 Python 候选；固定性能值不具备 GPU 验收资格",
                               "只用于验证执行侧，不产生模型调用（写核在外层模型那边）"]},
            "mock": {"wired": True, "requires": [],
                     "notes": ["控制机 numpy；最快，也是唯一默认"]},
            "local": {"wired": True, "requires": [],
                      "limits": ["没有执行侧输入回读协议 ⇒ 带正确性套件的任务 L2 判 unknown"
                                 "（那不是「候选错了」）；要全量 L2 用 mock 或真机"]},
            "ssh": {"wired": True,
                    "requires": ["host（~/.ssh/config 别名即可）"],
                    "env_present": any(k.startswith("REMOTE_SSH_")
                                       for k in os.environ),
                    "limits": ["本函数不做连接探测；连接失败在 verify 时以 ToolError 报出"]},
        },
        "runtime": {
            "python": os.sys.version.split()[0],
            "numpy": bool(_spec("numpy")),
            "torch_installed": bool(_spec("torch")),
            "triton_installed": bool(_spec("triton")),
            "nvidia_smi": bool(shutil.which("nvidia-smi")),
        },
        "kernel_types_with_input_layout": list(known_layouts()),
        # `operators` 是**二维 axis 生成器**的词表，不是支持清单。别把两者混读：
        # 2026-11-08 一次会话开场看到这里只有四个算子，就以为 attention 不支持，
        # 而它当时已经有 profile、参考、8 条 case 与一套 L2/L3 判定。
        "correctness_profiles": {"version": PROFILE_VERSION,
                                 "operators": list(OPERATORS),
                                 "operators_scope": "二维 axis 生成器覆盖的算子；不是支持清单",
                                 "families": {"attention": dict(ATTENTION_FAMILY),
                                              "fused_layernorm_residual":
                                                  dict(FUSED_LN_RESIDUAL_FAMILY)}},
        "notes": [
            "capabilities 不做网络探测（含 SSH）",
            "backend=ssh 需要显式 host；本层不提供 auto 降级（「以为在真机上、其实在控制机」是这里最贵的误读）",
        ],
    }


# ── 动作 3: 整段自动化（Phase 3）───────────────────────────────────────────
SUMMARY_FILE = "conductor.json"
CONFIG_FILE = "autonomous.json"




def _pid_alive(pid: int) -> bool:
    """`execute/exec_guard.pid_alive` 的转发 —— 名字留在本模块是为了可 patch。"""
    from ..execute.worker_supervision import pid_alive
    return pid_alive(pid)




def _call_directories(run: Path) -> list:
    """`tool-calls/` 下已发出过的调用目录。

    用 `launch.json` 认，不用状态文件认：状态文件已经不是权威了，
    拿它当「这条调用存在过」的凭据，会让下一次迁移又把这条判据搬一遍。
    """
    directory = run/'tool-calls'
    return sorted(p for p in directory.glob('*')
                  if p.is_dir() and (p/'launch.json').is_file())


def _journal_call_status(directory: Path) -> Optional[dict]:
    """一次调用在任务账本里的样子，拼成与旧状态文件同形的 dict。

    账本里没有这条 invocation 时返回 None —— 那种目录要么是账本之前的老调用
    （仍可读它当年写的状态文件），要么根本没开始过。两种都不该由这里替它编。"""
    from ..execute.task_cancellation import read_json
    launch = read_json(directory/'launch.json') or {}
    invocation = launch.get('invocation_id') or directory.name
    from ..core import task_journal
    view = task_journal.invocation_view(directory, invocation)
    if view is None:
        return None
    status = dict(kind='tool_call', phase=view['phase'], stage=view['stage'],
                  tool=view.get('tool') or launch.get('tool'),
                  invocation_id=view.get('invocation') or invocation,
                  run_dir=str(task_journal.task_root(directory)),
                  pid=view.get('pid'), pid_identity=view.get('pid_identity'),
                  started_at=view.get('started_at'), finished_at=view.get('finished_at'),
                  stopped_reason=view.get('stopped_reason') or '',
                  cleanup=view.get('cleanup'), journal_phase=view['journal_phase'],
                  result_state=view.get('result') or 'none',
                  result_reason=view.get('result_reason') or '')
    if isinstance(launch.get('execution_context'), dict):
        status['execution_context'] = launch['execution_context']
    return status


def _record_task_end(run, invocation_id, outcome, *, reason='', **facts):
    """记下这次运行的终态。**不抛给调用方**：调用方正在报它自己的错。"""
    from ..core import task_journal as journal
    try:
        if not journal.read_events(run):
            return None
        return journal.append(run, 'task_closed', invocation=invocation_id,
                             outcome=outcome, reason=reason,
                             **{key: value for key, value in facts.items() if value is not None})
    except (journal.JournalError, ValueError, OSError):
        return None


def _live_budget(run: Path, view: dict):
    """预算的**现值**：从预算账本现算，不从任何状态文件抄。

    墙钟要跨进程算：事件里带着 `started_monotonic`（监督者那一侧的单调钟）与
    `started_at`（epoch）。两个时钟各自都不能跨进程比较，这个组合可以。
    """
    from ..execute.task_budget import TaskBudgetConfig, snapshot
    from ..execute.task_cancellation import read_json
    try:
        config = read_json(run/'autonomous.json') or {}
        if 'task_budget' not in config:
            return None          # 没有冻结的预算策略 ⇒ 没有可报的预算（不拿默认值凑）
        policy = TaskBudgetConfig.from_dict(config['task_budget'])
        started_monotonic = view.get('started_monotonic')
        started_at = view.get('started_at')
        if type(started_monotonic) not in (int, float) or type(started_at) not in (int, float):
            return None
        now = started_monotonic + max(0.0, time.time() - started_at)
        return snapshot(run, policy, started_monotonic, now=now)
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _journal_task_status(run: Path) -> Optional[dict]:
    """整段运行（autonomous）在任务账本里的样子，拼成与旧状态文件同形的 dict。

    账本里没有这次运行就返回 None —— 那要么是账本之前的老目录，要么根本没开始过。
    """
    from ..core import task_journal
    view = task_journal.task_view(run)
    if view is None:
        return None
    status = dict(kind=None, phase=view['phase'], stage=view.get('stage'),
                  invocation_id=view.get('invocation') or '',
                  pid=view.get('pid'), pid_identity=view.get('pid_identity'),
                  started_at=view.get('started_at'), finished_at=view.get('finished_at'),
                  duration_s=view.get('duration_s'),
                  backend=view.get('backend'), max_rounds=view.get('max_rounds'),
                  task_budget=view.get('task_budget'),
                  stopped_reason=view.get('reason') or '',
                  error=view.get('error'), detail=view.get('detail'),
                  cleanup=view.get('cleanup'),
                  generation_evidence=view.get('generation_evidence'),
                  execution_context=view.get('execution_context'))
    if view['terminal'] and isinstance(view.get('budget'), dict):
        # 结束时的现值**冻在事件里**（监督者收工那一刻算的），读的人不重算。
        status['budget'] = view['budget']
    else:
        status['budget'] = _live_budget(run, view)
    if (status['duration_s'] is None and status['finished_at'] is not None
            and status['started_at'] is not None):
        status['duration_s'] = round(status['finished_at'] - status['started_at'], 3)
    return status


def _no_journal_answer(run: Path) -> dict:
    """没有任务账本时怎么回答：**两种都不是「还在跑」**，而且都不猜。"""
    legacy = [name for name in ('autonomous.json', 'conductor.json', 'worker-result.json')
              if (run/name).exists()]
    if legacy:
        return dict(ok=False, error='legacy_run_directory', run_dir=str(run), read_only=True,
                    detail=('这个目录没有任务账本（journal.jsonl）—— 它在账本之前创建。'
                            '用产生它的那个版本查它的运行状态；本版本能读回的是契约、'
                            '两本账和交付源码（见 operator_resume）。'))
    return dict(ok=False, error='run_not_started',
                detail=f"{run/'journal.jsonl'} 不存在（这个目录还没被 prepare 过）")


def autonomous_status(run_dir: str | Path, invocation_id: Optional[str] = None) -> dict:
    """Query autonomous/foreground invocation; missing owners are explicitly lost."""
    run = Path(run_dir)
    from ..execute.host_task_budget import HostTaskBudget, host_task_enabled
    if invocation_id is None and host_task_enabled(run):
        from .host_workflow import framework_readback, prepared_task
        _, _, contract = prepared_task(run)
        budget = HostTaskBudget(run, contract.hash).snapshot()
        calls = _call_directories(run)
        latest = next((record for record in reversed(budget['records'])
            if record['status']=='completed' and record.get('source') and record.get('report')
            and record.get('accepted_by_supervisor') is not False), None)
        framework_decision, framework_receipt = framework_readback(run, contract.hash, budget)
        return dict(ok=True, workflow='host', phase=budget['phase'], run_dir=str(run),
            host_task=budget, calls=[autonomous_status(p) for p in calls],
            last_correct_candidate=budget.get('last_correct_candidate'),
            seed=budget.get('seed'), baseline=budget.get('baseline'), best_candidate=budget.get('best_candidate'),
            final_selection=budget.get('final_selection'),
            candidates=budget.get('candidates'), noise_band=budget.get('noise_band'),
            selection=budget.get('selection'), formal_delivery=budget.get('formal_delivery'),
            latest_verification=({key:latest.get(key) for key in ('id','source_hash','source','report',
                'evidence','full_l2_passed','validity')} if latest else None),
            # 框架验收那一格以前只有 resume 读得到；status 是宿主与用户最常查的入口，
            # 它读不到就等于「回执在 run_dir 里，但谁也查不回来」。
            framework_decision=framework_decision, framework_receipt=framework_receipt,
            context_owner='host', model_calls='host_owned_see_verified_model_budget_receipt')
    from ..execute.task_cancellation import read_json, cancellation, partial_artifacts, valid_invocation
    if invocation_id is not None:
        if not valid_invocation(invocation_id):
            return dict(ok=False, error='invocation_mismatch', detail='Invalid invocation identity.')
        if (read_json(run/'launch.json') or {}).get('invocation_id') != invocation_id:
            run = run/'tool-calls'/str(invocation_id)
            if (read_json(run/'launch.json') or {}).get('invocation_id') != invocation_id:
                return dict(ok=False, error='invocation_mismatch', detail='No matching invocation.')
    from ..core.task_journal import JournalError
    status = None
    try:
        if invocation_id is None:
            # 没点名要看哪一次：这里是一个装着多次调用的运行目录。列出来，不去
            # 冒充「整段运行」的相位 —— 那两个问题不一样。
            calls = _call_directories(run)
            if calls:
                return dict(ok=True, phase='tool_calls',
                            calls=[autonomous_status(p) for p in calls])
        if (read_json(run/'launch.json') or {}).get('kind') == 'tool_call':
            status = _journal_call_status(run)      # 一次调用：Job 层
        if status is None:
            status = _journal_task_status(run)      # 整段运行：任务层
    except JournalError as error:
        return dict(ok=False, error='task_journal_unusable',
                    detail=f'{error.code}: {error.detail}', run_dir=str(run))
    if status is None:
        return _no_journal_answer(run)
    if not status.get('pid'):
        owner = read_json(run/'supervisor.json') or {}
        if owner.get('invocation_id') == status.get('invocation_id'):
            status.update(pid=owner.get('pid'), pid_identity=owner.get('pid_identity'))
    phase = str(status.get("phase") or "unknown")
    alive = (_pid_alive(status.get("pid")) if phase == "running" and status.get('pid') else None)
    if alive and status.get('pid_identity'):
        from ..execute.worker_supervision import process_identity
        actual = process_identity(status['pid'])
        if actual and actual != status['pid_identity']:
            alive = False  # reused PID is not this task's owner
    if phase == "running" and alive is False:
        # 进程没了但没写终态：**不许读成"还在跑"**，也不许猜成"失败" —— 单独一档。
        phase = "lost"
    summary = None
    if (run / SUMMARY_FILE).is_file():
        summary = json.loads((run / SUMMARY_FILE).read_text(encoding="utf-8"))
    result = None
    if status.get('kind') == 'tool_call' and (run / 'result.json').is_file():
        try:
            result = json.loads(json.loads(
                (run / 'result.json').read_text(encoding='utf-8'))['content'][0]['text'])
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            result = None
    tail = []
    log_path = run / ("execution.log" if status.get('kind') == 'tool_call' else "autonomous.log")
    if log_path.is_file():
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
        except OSError:
            tail = []
    return {
        "ok": True, "phase": phase, "process_alive": alive,
        "invocation_id": status.get('invocation_id'), "stage": status.get('stage'),
        "pid": status.get("pid"), "started_at": status.get("started_at"),
        "finished_at": status.get("finished_at"),
        "duration_s": status.get("duration_s"),
        "backend": status.get("backend"), "max_rounds": status.get("max_rounds"),
        "execution_context": status.get('execution_context') or (summary or {}).get('execution_context'),
        "error": status.get("error"), "detail": status.get("detail"),
        "generation_evidence": (status.get('generation_evidence')
                                or (summary or {}).get('generation_evidence')),
        "task_budget": status.get('task_budget') or (summary or {}).get('task_budget'),
        "budget": status.get('budget') or (summary or {}).get('budget'),
        "stopped_reason": status.get('stopped_reason') or (summary or {}).get('stopped_reason'),
        "cleanup": status.get('cleanup') or (dict(status='cleanup_unknown',
            remote_execution='unknown', provider_call='unknown') if phase == 'lost' else None),
        "partial_artifacts": status.get('partial_artifacts') or partial_artifacts(run),
        "cancellation": status.get('cancellation') or cancellation(run, status.get('invocation_id')),
        "summary": summary, "result": result, "log_tail": tail,
    }


def cancel_task(run_dir: str | Path, invocation_id: str) -> dict:
    from ..execute.task_cancellation import request_cancel
    try:
        return request_cancel(run_dir, invocation_id)
    except ValueError as exc:
        raise ToolError('cancellation_refused', str(exc)) from exc
