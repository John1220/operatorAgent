"""判定缓存：run 目录里的 write-once 证据就是缓存的读取面，不新建存储层。

缓存键 = 契约哈希 × 源码哈希 × 判定深度 × 环境身份 × 实现身份。五条全等才命中；
任何一条缺失（旧证据没有环境身份格）按不命中处理 —— 缺证据不等于比过了。

只回放 **L1/L2 的决定性判定**：
* L3 永不缓存 —— 性能读数是测量窗口绑定的，回放等于把上一窗的读数冒充本窗；
* unknown / 执行未完成 / 证据不完整永不缓存 —— 设施故障不该被冻成永久判定；
* `purpose=final` 的独立终评永不走缓存（调用方保证），否则终评失去独立性。

命中也写一份**新的**证据目录（预算门要求每次派发独立证据），标 `cache_hit` 与
`cached_from` 指回原始执行；预算照扣 —— 登记单位本来就是派发，不是 GPU 秒。
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ..core.environment import FINGERPRINT_KEYS, fingerprint_of
from .measurement import TRANSPORT_KEY, TRANSPORT_UNKNOWN

#: 指纹五键之外，缓存键**机会性**再收这三个执行身份量（hw_info 里有才收，不填默认值）。
#: SSH 后端当前不产出这三键（runner 与 executor 均未采集），故 SSH 上的有效环境身份是
#: **GPU 型号级**（name+device+cc+torch+triton+backend），不绑到具体卡 UUID —— 这是已接受
#: 的设计边界（2026-11-15 用户定）：缓存只回放决定性 L1/L2，同型号同栈正确性一致。要绑卡
#: 实例需在 runner+executor 两层补采集，届时这三键自动生效，无需改本模块。
_EXTRA_IDENTITY_KEYS = ("driver_version", "cuda_version", "gpu_uuid")

_CACHEABLE_LEVELS = ("L1", "L2")

_VERIFY_DIR = re.compile(r"verify-(\d+)")


def environment_identity(hw_info, backend_label: str = "") -> dict:
    """缓存用的环境身份：规范指纹 + 驱动/CUDA/GPU UUID（**后端产出才收**）。

    SSH 后端当前只产出型号级字段（name/device/cc/torch/triton），不产出驱动/CUDA/UUID，
    故 SSH 上的有效身份是 GPU 型号级、不绑卡实例（已接受的边界，见 _EXTRA_IDENTITY_KEYS）。
    探测失败（`hw_info` 空）时返回空字典或只剩 backend 键 —— 调用方据此**关闭**
    本次缓存，而不是拿一个残缺身份去匹配。
    """
    fp = fingerprint_of(hw_info, backend_label)
    for key in _EXTRA_IDENTITY_KEYS:
        if key in (hw_info or {}):
            fp[key] = hw_info[key]
    return fp


def _metrics_of(verdict: dict) -> dict:
    """判定里的 metrics 格; **不是对象就当没有** (缺证据 ≠ 0)。

    为什么: 回执是磁盘上的文件, 别的写者 (或一次写坏了的落盘) 可能把 `metrics` 留成
    列表 —— `metrics.get(...)` 于是炸 AttributeError。而这条读取面挂在**验证路径**
    上: 它一炸, 连**这一轮**的回执都落不了盘 (评审 P1 那一类失效, 只是坏法不同)。

    所以: 读不出对象 ⇒ 按「没有 metrics 格」处理, 不猜不炸。
    """
    metrics = (verdict or {}).get("metrics")
    return metrics if isinstance(metrics, dict) else {}


def _unknown(verdict: dict) -> bool:
    """判定是否被标为 unknown（设施缺口/传输没答话），而非候选的决定性胜负。

    标记来自 verifier 的各 unknown 生产者：`correctness.verdict` /
    `correctness_primary_verdict`（正确性预检/参考身份未确立）、`reference_identity_unknown`、
    `transport_outcome=outcome_unknown`（传输没答话）、`compile_status=transport_unknown`。
    这些回执的 `passed` 可能被写成 `False`，但语义是「不知道」——缓存绝不能把它冻成永久判定，
    否则同源码重试会回放那次 unknown 而不重新执行。
    """
    metrics = _metrics_of(verdict)
    correctness = metrics.get("correctness")
    correctness = correctness if isinstance(correctness, dict) else {}
    return (correctness.get("verdict") == "unknown"
            or metrics.get("correctness_primary_verdict") == "unknown"
            or metrics.get("reference_identity_unknown") is True
            or metrics.get(TRANSPORT_KEY) == TRANSPORT_UNKNOWN
            or metrics.get("compile_status") == "transport_unknown")


def _decisive(full: dict) -> bool:
    """判定是否「决定性」：ok、只有 L1/L2、每一级 passed 都是真 bool 且非 unknown。

    ⚠️ `metrics` **不是对象**的那一级不算决定性 (缺证据 ≠ 0): 读不出它的 unknown
    标记 ⇒ 说不准它是不是「不知道」⇒ 不许冻成永久判定 (那是缓存层的职责: 只回放
    决定性判定)。
    """
    if full.get("ok") is not True:
        return False
    verdicts = full.get("verdicts")
    if not isinstance(verdicts, list) or not verdicts:
        return False
    return all(isinstance(v, dict) and v.get("level") in _CACHEABLE_LEVELS
               and type(v.get("passed")) is bool
               and isinstance(v.get("metrics") or {}, dict)
               and not _unknown(v) for v in verdicts)


def _identified(environment: dict) -> bool:
    """环境身份是否含真实硬件指纹键（而非只剩 backend）。

    探测失败时 `fingerprint_of({}, label)` 只产出 `{backend: label}`；这种残缺身份
    必须 fail-closed（与 `environment_identity` docstring 一致），不能拿去匹配缓存。
    """
    return any(key in (environment or {}) for key in FINGERPRINT_KEYS)


def _receipt(path):
    """读一份回执; **不是对象就当没有** (缺证据 ≠ 0)。

    为什么: 回执是磁盘上的文件, 别的写者 (或一次写坏了的落盘) 可能留下 `null` 这种
    **合法 JSON 但不是对象**的内容。它一进 `dict.get` 就是 AttributeError —— 而读回执
    的这两条路 (缓存查找 / 近失清单) 都挂在**验证路径**上: 它一炸, 连回执都落不了盘
    (评审 P1: 一份无关的、更早的坏回执把后面那一轮整个挡掉)。

    所以: 解析不出对象 ⇒ **跳过这一轮**, 不猜、不炸。
    """
    payload, _digest = _receipt_and_digest(path)
    return payload


def _receipt_and_digest(path):
    """读一份回执, 连同它的 sha256; 读不出**对象** ⇒ (None, 摘要)。

    为什么连摘要一起读: `complete.json` 里记着每个成员文件的 sha256 (它是**最后**
    写的那个收据), 核对这个哈希 = 「这份回执自落盘以来没被改过」—— 而回放要用的
    正是 `result.json` 的内容。
    """
    try:
        raw = path.read_bytes()
    except OSError:
        return None, ""
    digest = hashlib.sha256(raw).hexdigest()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, digest
    return (payload if isinstance(payload, dict) else None), digest


def _integrity_ok(complete, digest: str) -> bool:
    """`complete.json` 里记的 `result.json` 哈希 == 实际内容的哈希。

    为什么要有这一关 (评审 P1): 回执是 write-once 的产物, `complete.json` 最后写,
    里面记着每个成员文件的 sha256。核对它 = 认出「这份回执**自落盘以来没被改过**」。
    命中轮的那份 `result.json` 被改成 `failure_knowledge` 是列表 / `message` 是整数
    ⇒ 回放抛异常 ⇒ 新轮两份回执**都没写出**。哈希对不上 ⇒ 那份回执不可信 ⇒ 跳过它,
    **让本轮重新验证** (而不是拿一份坏回执去回放)。

    没有哈希可核 ⇒ 不信 (缺证据 ≠ 0): 核不了就不许当缓存用。
    """
    members = complete.get("files_sha256")
    if not isinstance(members, dict):
        return False
    expected = members.get("result.json")
    return isinstance(expected, str) and bool(expected) and expected == digest


def _replayable(full) -> bool:
    """这份缓存项**回放时不会被结构绊倒**。

    回放要读的那几格: `failure_knowledge` (必须是对象), 每条 verdict 的 `message`
    (必须是串, 回放要裁它) 与 `metrics` (必须是对象; 里面的 `correctness` 与它的
    `cases` 行也得是对象/列表 —— 回放要把它裁成工具回包那份 compact)。任何一格
    形状不对 ⇒ 回放抛异常 ⇒ **这一轮连回执都写不出来** (评审 P1: 与「找不到
    缓存」不同, 那是「找到了却不能用」)。

    所以: 在**开始回放写入之前**就拒掉它 —— 让本轮重新验证, 而不是炸在半路。
    """
    knowledge = full.get("failure_knowledge")
    if knowledge is not None and not isinstance(knowledge, dict):
        return False
    verdicts = full.get("verdicts")
    if not isinstance(verdicts, list):
        return False
    for verdict in verdicts:
        if not isinstance(verdict, dict):
            return False
        message = verdict.get("message")
        if message is not None and not isinstance(message, str):
            return False
        metrics = verdict.get("metrics")
        if metrics is None:
            continue
        if not isinstance(metrics, dict):
            return False
        correctness = metrics.get("correctness")
        if correctness is None:
            continue
        if not isinstance(correctness, dict):
            return False
        cases = correctness.get("cases")
        if cases is None:
            continue
        if not isinstance(cases, list) or any(not isinstance(row, dict) for row in cases):
            return False
    return True


def _binding(receipt) -> dict:
    """回执里的**绑定身份**; 不是对象就当没有 (缺证据 ≠ 0)。

    为什么 `_receipt` 不够: `_receipt` 只保证**顶层**是对象, 而 `binding` 是**嵌在**
   里面的 —— 一份写坏了的回执可能把 `binding` 留成列表 (`["nope"]`), 于是
    `binding.get("contract_hash")` 炸 AttributeError。

    而 `lookup` 挂在**验证路径**上 (它一炸, 那一轮的 result.json / complete.json
    **都没写出来** —— 与评审 P1 同一个失效模式, 只是坏法不同)。所以嵌套格也要
    fail-closed: 不是对象 ⇒ 那一轮当作**没有缓存命中**, 不炸。

    ⚠️ 两边都要过这一关: `binding` 与 `complete["binding"]` **都得是对象**才谈得
    上「一致」; 一边是对象一边是列表 ⇒ 不一致 ⇒ 跳过这一轮。
    """
    binding = (receipt or {}).get("binding")
    return binding if isinstance(binding, dict) else {}


def lookup(run_dir, *, contract_hash: str, source_hash: str, stop_after,
           environment: dict, implementation: dict, pinned_target=None):
    """在同一 run 目录里找可回放的判定；找不到返回 None。

    取**最新**一轮匹配（轮号大者优先）。读不动/读不懂的证据目录一律跳过，
    绝不让缓存层的故障变成验证层的故障。

    ⚠️ **命中之前还要过两关** (评审 P1): ① `complete.json` 里记的 `result.json`
    哈希要与实际内容逐字一致 (回执自落盘以来没被改过); ② 这份缓存项**回放得动**
    (结构上不会在半路炸)。任一关不过 ⇒ 跳过这一轮 ⇒ **本轮重新验证** ——
    「找到了却不能用」不能变成「这一轮没有回执」。
    """
    if stop_after not in _CACHEABLE_LEVELS or not _identified(environment) or not implementation:
        return None
    run = Path(run_dir)
    candidates = []
    try:
        entries = list(run.iterdir())
    except OSError:
        return None
    for path in entries:
        match = _VERIFY_DIR.fullmatch(path.name)
        if match and path.is_dir():
            candidates.append((int(match.group(1)), path))
    for index, path in sorted(candidates, reverse=True):
        full, digest = _receipt_and_digest(path / "result.json")
        complete = _receipt(path / "complete.json")
        if full is None or complete is None:
            continue                   # 不是对象的回执 ⇒ 当作没有 (不炸)
        binding = _binding(full)
        if (full.get("evidence_complete") is not True
                or complete.get("evidence_complete") is not True
                or binding != _binding(complete)
                or binding.get("contract_hash") != contract_hash
                or binding.get("source_hash") != source_hash
                or binding.get("stop_after") != stop_after
                or binding.get("pinned_target") != pinned_target
                or binding.get("environment") != environment
                or full.get("implementation") != implementation
                or not _decisive(full)):
            continue
        if not _integrity_ok(complete, digest):
            continue                   # 回执自落盘以来被改过 ⇒ 不可信 (评审 P1)
        if not _replayable(full):
            continue                   # 找到了却回放不了 ⇒ 让本轮重新验证 (评审 P1)
        return dict(payload=full, evidence=str(path / "result.json"), round=index)
    return None


def failed_sources(run_dir, *, target=None, contract_hash=None, implementation=None) -> dict:
    """run 目录里**决定性失败过**的源码哈希 → 那一次的失败摘要 (近失清单)。

    为什么要有这一面: 判定缓存只回放**命中缓存键**的那些次 (同契约 / 同环境 /
    同深度), 而「同一份源码已经判死过一次」这件事本身没有读取面 —— 于是宿主可以把
    一份已经失败的源码再验一遍: 白花一轮预算与机时, 结论不会变。

    **只收 L1/L2 的决定性失败** (编译错 / 数值错), 理由有两条:
    ① L3 是**性能不足**, 不是源码的错 —— 读数是测量窗口绑定的, 重测可能给出不同
       的数 (本模块 `lookup` 同样拒绝缓存 L3, 理由一模一样);
    ② `unknown` 与基础设施类失败**不入清单**: 那是设施的问题, 把它们冻成「这份
       源码不行」是错的。

    ⚠️ **按失败路由过滤** (评审 P2): 上面第 ② 条只排掉了 **verdict 上**的 unknown,
    **排不掉**回执里 `route.kind` 是 infra/silent 的那些 —— 硬件探针超时与「这份源码
    编不过」在 verdict 上长得一样 (L1 压根没跑 ⇒ 没有 unknown 标记), 于是「这份源码
    不行」这个结论被安到一个**设施故障**上。所以只收**候选自己的**失败
    (compile / numeric)。

    ⚠️ **保留最新合格的那次** (评审 P2): 此前从新到旧扫却**无条件覆盖**同一个哈希
    ⇒ 最后写进去的其实是**最旧**那次 (而 docstring 写的是「留下最近一次」)。两份
    回执一叠加, 较早的硬件探针超时会盖掉较晚的编译失败 —— 近失清单于是指向错的
    一次失败。现在从旧到新扫, **只在新记录合格时**才替换。

    ⚠️ **完整回执校验** (与 `lookup` 同一条): 证据没写完的那一次不算数 ——
    半份回执里的 verdict 可能还没定下来。
    """
    run = Path(run_dir)
    out = {}
    try:
        entries = list(run.iterdir())
    except OSError:
        return out
    candidates = []
    for path in entries:
        match = _VERIFY_DIR.fullmatch(path.name)
        if match and path.is_dir():
            candidates.append((int(match.group(1)), path))
    for index, path in sorted(candidates):          # 从旧到新 ⇒ 新的覆盖旧的
        full, digest = _receipt_and_digest(path / "result.json")
        complete = _receipt(path / "complete.json")
        if full is None or complete is None:
            continue                   # 不是对象的回执 ⇒ 当作没有 (不炸)
        binding = _binding(full)
        source_hash = binding.get("source_hash")
        verdicts = full.get("verdicts")
        if not isinstance(source_hash, str) or not source_hash:
            continue
        if not isinstance(verdicts, list) or not verdicts:
            continue
        if (full.get("evidence_complete") is not True
                or complete.get("evidence_complete") is not True
                or binding != _binding(complete)):
            continue                       # 半份回执不算数 (与 `lookup` 同一条)
        if not _integrity_ok(complete, digest):
            continue                       # 被改过的回执不可信 (与 `lookup` 同一条)
        if target is not None and (
                binding.get('pinned_target') != target or binding.get('contract_hash') != contract_hash
                or full.get('implementation') != implementation or full.get('backend') != 'ssh'
                or not isinstance(binding.get('environment'), dict)
                or not _identified(binding['environment'])
                or not _decisive(full) or not _replayable(full)):
            continue
        route = full.get("route")
        kind = str(route.get("kind") or "") if isinstance(route, dict) else ""
        if kind not in ("compile", "numeric"):
            continue                       # 设施类/静默类不是候选的错
        failed = [v for v in verdicts
                  if isinstance(v, dict) and v.get("level") in _CACHEABLE_LEVELS
                  and v.get("passed") is False
                  and isinstance(v.get("metrics") or {}, dict)
                  and not _unknown(v)]
        if not failed:
            continue
        out[source_hash] = dict(round=index, level=failed[0].get("level"),
                                message=str(failed[0].get("message") or "")[:400],
                                evidence=str(path / "result.json"))
    return out
