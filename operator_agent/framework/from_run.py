"""从**冻结的验证证据**里取候选，交给框架适配器 —— 框架验收的第二段。

PR1 解决的是「候选进没进调用点」。这一段解决「进的是不是那一份」：

    run_dir + verification_round  →  verify-N/candidate.py + complete.json
                                  →  逐字节核对 + 契约核对
                                  →  适配器的候选入口
                                  →  与参考臂成对测量后给出采用/保留/待重测

为什么不能只给一个路径就加载：`verify-N/candidate.py` 是**可写的普通文件**。没有
`complete.json` 里的 `files_sha256` 与 run 目录的 `contract.json` 做绑定，谁都能把
一份没验过的源码放进去，而回执长得一样。这里把三件事分别核：

1. **完整性**：`complete.json` 的 schema 与 `evidence_complete`；
2. **内容**：`candidate.py` 的 sha256 必须等于 `complete.json` 记的那个；
3. **判据**：`result.json` 的 `contract_hash` 必须等于 run 的契约 hash，且 L2 已通过。

任一条不成立就**拒绝加载**（`CandidateLoadError`，带稳定 code），不返回「近似可用」的候选。

⚠️ 加载会 `exec` 候选源码（评估器在执行侧本来就要跑它）。这是**被评估方的代码**，
只在框架验收这个本地/可信环境里执行，不构成本仓「候选不许有执行入口」那条纪律的例外 ——
那条讲的是工具调用方不能借参数注入代码。
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import next_action as next_action_module

EVIDENCE_COMPLETE_SCHEMA = "operator-tool-evidence-complete-v1"
EVIDENCE_SCHEMA = "operator-tool-evidence-v1"

#: 决策词表（闭合）。「证据不足」与「保留参考」是两件事：前者没得判，后者判了。
DECISION_ADOPT = "adopt_candidate"
DECISION_KEEP = "keep_reference"
DECISION_INSUFFICIENT = "insufficient_evidence"
DECISIONS = (DECISION_ADOPT, DECISION_KEEP, DECISION_INSUFFICIENT)

#: 候选入口的形参名 → 语义槽。生成的核用 `K/Q/V/causal` 这类短名，
#: 手写的可能用 `key/query/value`。**认不出就拒**，不按位置猜：
#: 在多头注意力里 Q/K/V 是三份不同的投影，猜错位置等于换了算子。
_SLOTS = {
    "k": "k", "key": "k", "keys": "k",
    "q": "q", "query": "q", "queries": "q",
    "v": "v", "value": "v", "values": "v",
    "causal": "causal", "is_causal": "causal",
    # 单张量算子（softmax / 逐元素）：适配器用 `CANDIDATE_SLOTS = ("x",)` 声明。
    "x": "x", "input": "x", "inputs": "x", "logits": "x", "tensor": "x",
}

#: 没有声明时的缺省槽集（历史行为：注意力）。
DEFAULT_CANDIDATE_SLOTS = ("q", "k", "v", "causal")


class CandidateLoadError(RuntimeError):
    """可归因的拒绝。`code` 是给机器读的稳定 token。"""

    def __init__(self, code: str, detail: str = "", **extra):
        self.code, self.detail, self.extra = code, detail or code, dict(extra)
        super().__init__(f"{code}: {self.detail}")

    def as_dict(self) -> dict:
        return dict(ok=False, error=self.code, detail=self.detail, **self.extra)


@dataclass(frozen=True)
class CandidateSource:
    """一份**已绑定**的候选：源码、哈希、契约、以及它来自哪一轮。"""
    run_dir: str
    verification_round: int
    evidence_dir: str
    source: str
    source_hash: str
    contract_hash: str
    levels: dict = field(default_factory=dict)
    final_selection: Optional[dict] = None

    def as_dict(self) -> dict:
        return dict(run_dir=self.run_dir, verification_round=self.verification_round,
                    evidence_dir=self.evidence_dir, source_hash=self.source_hash,
                    contract_hash=self.contract_hash, levels=dict(self.levels),
                    final_selection=self.final_selection)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_candidate(run_dir, verification_round) -> CandidateSource:
    """读 `verify-<round>` 并逐条核对；任何一条不成立都抛 `CandidateLoadError`。"""
    run = Path(run_dir).resolve()
    if not run.is_dir():
        raise CandidateLoadError("run_dir_missing", f"run 目录不存在: {run}")
    try:
        round_number = int(verification_round)
    except (TypeError, ValueError):
        raise CandidateLoadError("bad_round", f"verification_round 必须是整数: {verification_round!r}")
    if round_number < 1:
        raise CandidateLoadError("bad_round", f"verification_round 从 1 开始: {round_number}")

    try:
        contract_hash = json.loads((run / "contract.json").read_text(encoding="utf-8"))["hash"]
    except (OSError, ValueError, KeyError) as exc:
        raise CandidateLoadError("run_not_prepared", f"读不出 run 的契约: {exc}") from exc

    directory = run / f"verify-{round_number}"
    if not directory.is_dir():
        raise CandidateLoadError("evidence_missing",
                                 f"没有第 {round_number} 轮验证的证据目录: {directory}")
    if directory.is_symlink():
        raise CandidateLoadError("evidence_refused", "证据目录是软链 —— 内容可能落在别处")

    complete_path = directory / "complete.json"
    try:
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CandidateLoadError("evidence_incomplete",
                                 f"缺 complete.json 或读不出来（这一轮没有收口）: {exc}") from exc
    if complete.get("schema") != EVIDENCE_COMPLETE_SCHEMA:
        raise CandidateLoadError("evidence_incomplete",
                                 f"complete.json 的 schema 不认识: {complete.get('schema')!r}")
    if complete.get("evidence_complete") is not True:
        raise CandidateLoadError("evidence_incomplete", "complete.json 自己说证据不完整")

    members = complete.get("files_sha256") or {}
    if not isinstance(members, dict) or "candidate.py" not in members:
        raise CandidateLoadError("evidence_incomplete",
                                 "complete.json 没有记 candidate.py 的哈希")

    contents = {}
    for name in ("candidate.py", "result.json", "report.md"):
        if name not in members:
            raise CandidateLoadError("evidence_incomplete", f"complete.json 缺 {name} 的哈希")
        path = directory / name
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise CandidateLoadError("evidence_incomplete", f"读不出 {name}: {exc}") from exc
        if path.is_symlink() or _sha256(data) != members[name]:
            raise CandidateLoadError("evidence_drift",
                                     f"{name} 与 complete.json 记的哈希不同 —— 证据被改过",
                                     member=name, expected=members[name], actual=_sha256(data))
        contents[name] = data

    try:
        result = json.loads(contents["result.json"])
    except ValueError as exc:
        raise CandidateLoadError("evidence_incomplete", f"result.json 解析失败: {exc}") from exc
    if result.get("schema") != EVIDENCE_SCHEMA:
        raise CandidateLoadError("evidence_incomplete",
                                 f"result.json 的 schema 不认识: {result.get('schema')!r}")
    if result.get("contract_hash") != contract_hash:
        raise CandidateLoadError(
            "contract_drift",
            "这一轮验的契约与 run 目录里的契约不是同一份 —— 判据在回合之间被换过",
            recorded=result.get("contract_hash"), current=contract_hash)
    levels = dict(result.get("levels") or {})
    if levels.get("L2") is not True:
        raise CandidateLoadError("l2_not_passed",
                                 f"这一轮的 L2 没有通过，不能进框架验收: {levels}",
                                 levels=levels)

    source = contents["candidate.py"].decode("utf-8")
    return CandidateSource(run_dir=str(run), verification_round=round_number,
                           evidence_dir=str(directory), source=source,
                           source_hash=members["candidate.py"], contract_hash=contract_hash,
                           levels=levels,
                           final_selection=result.get("final_selection"))


def _materialise_source(source: str) -> str:
    """把候选源码落到一个**真实**的 `.py` 上，返回它的路径。

    为什么不能只 `compile(source, "<candidate>", "exec")`：纯 torch 候选够用，但
    Triton 候选的 `@triton.jit` 在**装饰期**就要 `inspect.getsourcelines` 读回函数
    源码，而 `inspect` 只认真实文件 —— 一个不存在的文件名会让它当场拒绝：

        CandidateLoadError: candidate_unloadable: @jit functions should be defined
        in a Python file

    这一层本来就把 Triton 源码排在「试跑探针」之外（`probe_entry` 里
    `if "triton" in source: return`），也就是说它**假定** Triton 候选能被装载。
    文件名是这条链上唯一的缺口：2026-12-07 在 H20 上跑 softmax 的终评证据时，
    整链就是卡在这里，而不是卡在测量或判据。

    内容寻址：同一份源码恒定落在同一个文件，重复加载不堆垃圾；先写临时名再
    `os.replace`，并发加载同一份源码也不会读到半截文件。
    """
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    path = Path(tempfile.gettempdir()) / f"operator-candidate-{digest}.py"
    if not path.is_file():
        staging = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        staging.write_text(source, encoding="utf-8")
        os.replace(staging, path)
    return str(path)


def bind_candidate(source: str, *, slots=DEFAULT_CANDIDATE_SLOTS) -> Callable:
    """把候选源码绑成按 `slots` 收参的入口。

    形参名必须能对上语义槽（`K/Q/V/causal`、`key/query/value/is_causal`，单张量算子是
    `x`/`logits`）；认不出就拒绝 —— 在多头注意力里 Q/K/V 是三份不同的投影，
    按位置猜等于换了算子。

    槽集由**适配器声明**（`CANDIDATE_SLOTS`），绑定层不猜算子该收什么。
    """
    slots = tuple(slots)
    namespace = {"__name__": "operator_candidate", "__builtins__": __builtins__}
    try:
        exec(compile(source, _materialise_source(source), "exec"), namespace)  # noqa: S102 - 见模块 docstring
    except Exception as exc:                                      # noqa: BLE001
        raise CandidateLoadError("candidate_unloadable", f"候选源码执行失败: {exc}") from exc
    entry = namespace.get("kernel")
    if not callable(entry):
        raise CandidateLoadError("candidate_kernel_missing", "候选源码里没有可调用的 kernel")

    try:
        parameters = list(inspect.signature(entry).parameters.values())
    except (TypeError, ValueError) as exc:
        raise CandidateLoadError("unsupported_candidate_signature",
                                 f"读不出 kernel 的签名: {exc}") from exc
    found = []
    for parameter in parameters:
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        slot = _SLOTS.get(str(parameter.name).lower())
        if slot is None:
            raise CandidateLoadError(
                "unsupported_candidate_signature",
                f"形参 {parameter.name!r} 对不上语义槽（认得的: {sorted(_SLOTS)}）")
        found.append(slot)
    if sorted(found) != sorted(slots):
        raise CandidateLoadError(
            "unsupported_candidate_signature",
            f"kernel 的形参必须正好对上 {sorted(slots)}，实际 {sorted(found)}")

    def call(*values):
        bound = dict(zip(slots, values))
        return entry(*[bound[slot] for slot in found])

    call.__name__ = "candidate_entry"
    call.__slots__ = tuple(slots)
    return call


def bind_candidate_entry(source: str) -> Callable:
    """注意力的历史入口（`(q, k, v, causal)`）。保留是因为已有调用点按这个名字找它。"""
    return bind_candidate(source, slots=DEFAULT_CANDIDATE_SLOTS)


#: 接缝检查用的探针形状：按槽集给最小可跑的输入。
_PROBE_SHAPES = {
    ("q", "k", "v", "causal"): (1, 1, 2, 2),   # (B, H, S, D)
    ("x",): (2, 2),
}


def probe_entry(entry, slots, *, source: str = "") -> None:
    """把绑好的入口在一枚极小张量上试跑一次：它能不能在**这个调用点**的运行时里跑。

    为什么需要这一道：算子级证据的运行时与框架调用点的运行时**可以不同**。CPU 上
    算子契约的候选是 numpy（`backend=mock/local` 都把 numpy 数组交给 kernel），
    而模型调用点（`nn.MultiheadAttention` 的权重、`nn.Linear` 的投影）是 torch。
    一份 numpy 软件 max 放进 torch 调用点，会在整层前向跑到一半才炸，而且报的是
    torch 内部的类型错误 —— 读不出「你把两种运行时接错了」。

    `triton` 源码跳过：它要编译，试跑一次不是「极小代价」，而它的运行时就由算子级
    L1/L2 在那台设备上验证过了。
    """
    import torch
    if "triton" in (source or ""):
        return
    shape = _PROBE_SHAPES.get(tuple(slots))
    if shape is None:
        return
    probe = torch.zeros(shape, dtype=torch.float32)
    arguments = {slot: probe for slot in slots}
    arguments["causal"] = False
    try:
        with torch.no_grad():
            entry(*[arguments[slot] for slot in slots])
    except Exception as exc:                          # noqa: BLE001 — 就是要看它怎么炸
        raise CandidateLoadError(
            "candidate_runtime_mismatch",
            f"候选源码在这个调用点的运行时里跑不起来（槽集 {tuple(slots)}）: "
            f"{type(exc).__name__}: {exc}") from exc


def candidate_slots(adapter_factory, manifest) -> tuple:
    """问适配器「候选入口该收哪些槽」。**适配器声明，绑定层不猜算子**。"""
    probe = adapter_factory("reference", manifest)
    try:
        declared = getattr(probe, "CANDIDATE_SLOTS", DEFAULT_CANDIDATE_SLOTS)
        return tuple(declared)
    finally:
        closer = getattr(probe, "close", None)
        if callable(closer):
            closer()


def factory_from_source(source: CandidateSource, *, adapter_factory):
    """返回 `run_acceptance` 用的 factory：候选臂从证据里加载，参考臂用原生实现。"""
    def build(implementation, manifest):
        if implementation == "reference":
            return adapter_factory(implementation, manifest)
        slots = candidate_slots(adapter_factory, manifest)
        entry = bind_candidate(source.source, slots=slots)
        probe_entry(entry, slots, source=source.source)
        return adapter_factory(implementation, manifest, candidate=entry)
    build.__qualname__ = f"from_run:{Path(source.run_dir).name}"
    return build


def _band(validity):
    """档位 → 这条读数能分辨的最小差异（比率）。表只有一处，认不出的档位返回 None。"""
    if validity is None:
        return None
    from operator_agent.decide.measurement import Validity, noise_band_for
    try:
        return noise_band_for(Validity(validity))
    except (ValueError, TypeError):
        return None


def _measurement_gate(candidate, reference):
    """Read the paired measurement's validity, when the receipts carry one.

    Returns ``None`` for receipts produced before block interleaving — an old
    receipt has no measurement block, and "not observed" must not become
    "checked and clean". A block that *is* present is binding: ``UNINFORMATIVE``
    refuses the verdict (a contested shared card is a reason to **re-measure**,
    not a reason to edit the candidate's source), while ``DEGRADED`` still
    decides but widens the band that separates "no gain" from "slower".

    Two receipts that came from **different windows** are refused even when each
    block on its own looks clean: that is the framework-side analogue of the
    operator level's `pairing_conflict` (`observed_windows`), and the only way a
    stale/hand-assembled receipt can pass looks-clean-but-isn't.
    """
    blocks = [receipt["measurement"] for receipt in (candidate, reference)
              if isinstance(receipt, dict) and isinstance(receipt.get("measurement"), dict)]
    if not blocks:
        return None
    block = blocks[0]
    validity = block.get("overall_validity")
    can_gate = block.get("overall_can_gate")
    from operator_agent.decide.measurement import Validity
    if validity not in {item.value for item in Validity}:
        # 档位不在闭合词表里 = 这份块不是本仓产的（手写 / 旧版 / 被改过）。
        # 这时**不许**兜一个 can_gate=True 出来 —— 「认不出」偏保守的那一侧。
        can_gate = False
    elif can_gate is None:
        can_gate = validity != "uninformative"
    reasons = [row for row in block.get("overall_reasons") or []
               if isinstance(row, str)]
    pairing = block.get("pairing") if isinstance(block.get("pairing"), dict) else {}
    windows = [row.get("window") for row in blocks]
    if len(set(windows)) > 1:
        can_gate = False
        reasons = reasons + ["pairing_conflict:两臂回执来自不同窗口 "
                            + " vs ".join(repr(row) for row in windows)]
    facts = dict(protocol=block.get("protocol"), window=block.get("window"),
                 samples=block.get("samples"),
                 block_samples=block.get("block_samples"),
                 overall_validity=validity, can_gate=can_gate, reasons=reasons,
                 device_match=block.get("device_match"),
                 device_scope=pairing.get("device_scope"),
                 pairing_reason=pairing.get("pairing_reason"),
                 noise_band=block.get("noise_band"),
                 gauges_not_established=list(block.get("gauges_not_established") or []))
    return dict(validity=validity, can_gate=can_gate, reasons=reasons, facts=facts)


def decide(candidate: dict, reference: dict, *, min_forward_gain_pct: float = 1.0) -> dict:
    """由两份回执给出采用决定。三态：采用 / 保留参考 / 证据不足。

    「保留参考」是**判过之后的结论**（候选更慢或没有可分辨收益），
    「证据不足」是**没得判**（缺回执、测量无效、候选没进调用点）。两者不许混。
    测量有效性只在候选的质量/回退都成立后才看 —— 一份算错的源码要改，
    不能因为机器同时在抖就被说成「先重测」。
    """
    def forward_p50(receipt):
        value = ((receipt or {}).get("forward_ms") or {}).get("p50")
        return float(value) if isinstance(value, (int, float)) else None

    def kernel_p50(receipt):
        value = ((receipt or {}).get("kernel_ms") or {}).get("p50")
        return float(value) if isinstance(value, (int, float)) else None

    reasons = []
    for name, receipt in (("candidate", candidate), ("reference", reference)):
        if not isinstance(receipt, dict) or forward_p50(receipt) is None:
            reasons.append(f"{name}_receipt_missing")
    if reasons:
        return dict(decision=DECISION_INSUFFICIENT, reasons=reasons,
                    detail="缺一份可用的框架回执，无法下采用决定")

    call_site = (candidate.get("call_site") or {})
    if call_site.get("reached") is not True:
        return dict(decision=DECISION_INSUFFICIENT, reasons=["candidate_not_reached"],
                    detail="候选没有在整层前向里被调用 —— 这次测量的不是候选",
                    call_site=call_site)

    quality_ok = all(row.get("passed") for row in candidate.get("quality") or [])
    kernel_quality_ok = all(row.get("passed")
                            for row in candidate.get("kernel_quality") or [])
    fallback = candidate.get("fallback") or {}
    fallback_ok = (not fallback
                   or (fallback.get("passed") is True
                       and fallback.get("candidate_not_called_after_switch", True) is not False))
    gate = None
    if quality_ok and kernel_quality_ok and fallback_ok:
        gate = _measurement_gate(candidate, reference)
        if gate is not None and gate["can_gate"] is False:
            return dict(
                decision=DECISION_INSUFFICIENT,
                reasons=gate["reasons"] or [f"measurement_{gate['validity']}"],
                detail=("这次测量不足以支撑采用/保留决定（共享卡干扰或样本在抖）—— "
                        "先重测，不要改源码"),
                measurement=gate["facts"])
    measurement_facts = gate["facts"] if gate else None

    if candidate.get("ok") is not True:
        # 走到这里说明候选**跑过**且没进调用点的问题已排除；ok=False 只可能是质量/回退/
        # 上限中的一项，逐条报出来，不笼统说「不达标」。
        failed = []
        if not quality_ok:
            failed.append("layer_quality")
        if not kernel_quality_ok:
            failed.append("kernel_quality")
        if fallback and fallback.get("passed") is not True:
            failed.append("fallback_unavailable")
        if candidate.get("limit_failures"):
            failed.append("latency_limit")
        return dict(decision=DECISION_KEEP, reasons=failed or ["candidate_not_ok"],
                    detail="候选在框架验收里不成立，保留参考实现",
                    measurement=measurement_facts)

    candidate_forward = forward_p50(candidate)
    reference_forward = forward_p50(reference)
    if reference_forward <= 0:
        return dict(decision=DECISION_INSUFFICIENT, reasons=["reference_forward_invalid"],
                    detail="参考臂的整层读数不是正数，无法比较",
                    measurement=measurement_facts)
    gain_pct = (reference_forward - candidate_forward) / reference_forward * 100.0
    # 档位决定「多大的差异才可分辨」。判据表在 `measurement.NOISE_BAND`，这里不另设阈值；
    # 老回执没有测量块 ⇒ band=None ⇒ 与改动前逐字相同（不追签一条带宽）。
    band = _band(measurement_facts.get("overall_validity")) if measurement_facts else None
    band_pct = band * 100.0 if band is not None else None
    distinguishable = band_pct is None or abs(gain_pct) > band_pct
    evidence = dict(candidate_forward_p50_ms=candidate_forward,
                    reference_forward_p50_ms=reference_forward,
                    forward_gain_pct=gain_pct,
                    candidate_kernel_p50_ms=kernel_p50(candidate),
                    reference_kernel_p50_ms=kernel_p50(reference),
                    min_forward_gain_pct=float(min_forward_gain_pct),
                    measurable_gain_pct=band_pct,
                    distinguishable=distinguishable,
                    measurement=measurement_facts)
    if gain_pct >= float(min_forward_gain_pct) and distinguishable:
        return dict(decision=DECISION_ADOPT, reasons=[],
                    detail=f"整层 p50 改善 {gain_pct:.2f}%，达到门槛 {min_forward_gain_pct:.2f}%",
                    **evidence)
    if gain_pct < 0 and distinguishable:
        # 「没收益」与「更慢」是两件事：一个说明改的方向不对（可以放着），
        # 一个说明这条改法**把整层拖慢了**（得回退或重来）。混成一个 reason,
        # 下游的下一步就会把 51% 的倒退说成「没有可分辨改善」。
        return dict(decision=DECISION_KEEP, reasons=["forward_regression"],
                    detail=(f"整层 p50 **变慢** {-gain_pct:.2f}% —— 候选把整层拖慢了，"
                            "保留参考实现"),
                    **evidence)
    if gain_pct < 0:
        # 负号落在本轮档位的带宽内：这**不是**回归，是这台机器分辨不出 0.x% 的差别。
        # 归到「没收益」而不是「更慢」，下一步才不会被劝去解释一个不存在的回归。
        return dict(decision=DECISION_KEEP, reasons=["no_forward_gain"],
                    detail=(f"整层 p50 差 {-gain_pct:.2f}%，落在本轮档位 "
                            f"({measurement_facts.get('overall_validity')}) 的可分辨带宽 "
                            f"±{band_pct:.2f}% 内 —— 没有可分辨的收益或回退，保留参考实现"),
                    **evidence)
    return dict(decision=DECISION_KEEP, reasons=["no_forward_gain"],
                detail=(f"整层 p50 改善 {gain_pct:.2f}%，未达门槛 {min_forward_gain_pct:.2f}%"
                        " —— 保留参考实现（kernel 更快不等于整层更快）"),
                **evidence)

def budget_facts(run_dir, contract_hash: str) -> Optional[dict]:
    """取任务预算里与「还能不能再来一次」有关的两格。没账本就返回 None（未确立）。"""
    from operator_agent.execute.host_task_budget import HostTaskBudget
    try:
        snapshot = HostTaskBudget(Path(run_dir), contract_hash).snapshot()
    except Exception:                                  # noqa: BLE001 — 老目录没有 host 账
        return None
    return dict(expired=snapshot.get("expired"),
                remaining_verifications=snapshot.get("remaining_verifications"))


def _load_adapter_factory(spec: str):
    """`module:factory`，缺省是本仓那份 MHA 适配器。"""
    import importlib
    if ":" not in spec:
        raise ValueError(f"adapter 要写成 module:factory，收到 {spec!r}")
    module_name, attribute = spec.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute)
    if not callable(factory):
        raise ValueError(f"{spec} 不是可调用对象")
    return factory


def run_from_source(source: CandidateSource, inputs, *, adapter: str, warmup: int = 3,
                    repeat: int = 20, min_forward_gain_pct: float = 1.0,
                    inputs_bytes: Optional[bytes] = None) -> dict:
    """一份证据 → 两侧回执 → 决定 → 下一步。CLI 与工具面**共用这一份**。"""
    import platform

    from . import model_forward as forward

    adapter_factory = _load_adapter_factory(adapter)
    factory = factory_from_source(source, adapter_factory=adapter_factory)
    # 两臂在**同一扇窗**里按块交错测：顺序测会让共享卡上的邻居插队只落进其中一臂，
    # 给出一个方向固定、不随样本数收敛的偏置（docs/research/36）。
    candidate, reference, measurement = forward.run_paired_acceptance(
        factory, inputs, warmup=warmup, repeat=repeat, check_fallback=True,
        inputs_bytes=inputs_bytes)
    decision = decide(candidate, reference, min_forward_gain_pct=min_forward_gain_pct)
    action = next_action_module.next_action(
        dict(decision=decision, candidate=candidate, reference=reference),
        budget=budget_facts(source.run_dir, source.contract_hash))
    return dict(schema="operator-v09-framework-decision-v1",
                candidate_source=source.as_dict(),
                decision=decision, next_action=action,
                candidate=candidate, reference=reference,
                measurement=measurement,
                environment=dict(platform=platform.platform(),
                                 python=platform.python_version()),
                note=("框架级验证：整层前向必须实际调用候选（call_site.reached）；"
                      "kernel 更快不等于整层更快，采用决定只认整层读数；"
                      "两臂按块交错测量，测量有效性不足时给 retest 而不是改源码。"))


def main(argv=None) -> int:
    """兼容旧的框架模块命令，转发到应用层的验收入口。"""
    from ..app.framework_accept import main as accept_main

    return accept_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
