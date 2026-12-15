"""控制端到启动器的接线：开关、请求、回执判读。

设计 §5.11 / §5.10。这一层**只在控制机上跑**，不部署到 GPU 主机 —— 与同包的
`profile` / `framing` / `selfcheck` 不同，那三个是「两侧都要」的裸模块。

三条纪律：

1. **开关只有两个值，未知值直接抛。** 没有 `auto`/`prefer`：探测不到运行时就是
   `sandbox_unavailable`，不降级到无沙箱。把未知值读成 `off` 等于「拼错了就悄悄不沙箱」。
2. **请求是闭合的。** 调用方只能给任务载荷、任务号、卡的 UUID 和墙钟；宿主命令、
   挂载、容器参数由启动器自己构造（§4.2）。
3. **回执判读不猜。** `state != enforced` 一律拒绝，并把逐项读数带出去 —— 「没有证据」
   与「证据表明没落实」在回执里是同一个结论（拒判），但原因必须写得出来。
"""
from __future__ import annotations


import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

#: 开关的环境变量。取值只有下面两个；未设置视同 `off`（现状），未知值抛。
ENV_SWITCH = "OPERATOR_AGENT_SANDBOX"
ENV_LAUNCHER = "OPERATOR_AGENT_SANDBOX_LAUNCHER"
ENV_CONFIG = "OPERATOR_AGENT_SANDBOX_CONFIG"
#: `1` = 走**强制命令入口**：sshd 已经把这个 key 钉在启动器上，所以控制端**不许**
#: 再发任何宿主命令行 —— 发什么都会进 `SSH_ORIGINAL_COMMAND` 并被启动器拒绝（§4.1）。
#: 这个模式下「就绪核对」与「有哪些卡」也改成问启动器（`action="ready"`）。
ENV_FORCED = "OPERATOR_AGENT_SANDBOX_FORCED_ENTRY"

MODE_OFF = "off"
MODE_REQUIRE = "require"
MODES: Tuple[str, ...] = (MODE_OFF, MODE_REQUIRE)

DEFAULT_LAUNCHER = "~/.local/bin/operator-sandbox-launch"
DEFAULT_WALL_SECONDS = 1800.0

#: 启动器回执里的状态（与 `remote_scripts/sandbox_launch.py` 同一词汇）。
STATE_ENFORCED = "enforced"
STATE_NOT_ENFORCED = "sandbox_not_enforced"
STATE_UNAVAILABLE = "sandbox_unavailable"
STATE_BUSY = "gpu_busy"
STATES = (STATE_ENFORCED, STATE_NOT_ENFORCED, STATE_UNAVAILABLE, STATE_BUSY)

ACTION_ONCE = "once"
ACTION_SESSION = "session"
ACTION_RECEIPT = "receipt"


class SandboxModeError(RuntimeError):
    """`OPERATOR_AGENT_SANDBOX` 的取值不认识。**不许当 off 处理。**"""


class SandboxRefused(RuntimeError):
    """这一次执行拿不到判定资格。

    `not_enforced` / `enforcement` 的字段名与 `execute/exec_guard.GuardRefusal` 对齐，
    这样「本地被拦下」与「远端没落实」在上层可以用同一套读者处理。
    """

    def __init__(self, message: str, *, state: str,
                 not_enforced: Tuple[str, ...] = (),
                 enforcement: Tuple[Any, ...] = (),
                 reason: str = "") -> None:
        super().__init__(message)
        self.state = state
        self.not_enforced = not_enforced
        self.enforcement = enforcement
        self.reason = reason or message
        self.executor = "sandbox"


class SandboxUnavailable(SandboxRefused):
    """`require` 模式下拿不到启动器 / 运行时 / 租约卡。"""


def mode_from_environ(environ: Optional[Mapping[str, str]] = None) -> str:
    """读开关。未设置或空串 = `off`；其余必须是 `MODES` 之一。"""
    env = os.environ if environ is None else environ
    raw = str(env.get(ENV_SWITCH, "") or "").strip().lower()
    if not raw:
        return MODE_OFF
    if raw not in MODES:
        raise SandboxModeError(
            f"{ENV_SWITCH}={raw!r} 不认识；只接受 {MODES}。"
            f"没有 auto/prefer —— 探测不到运行时是 sandbox_unavailable，不是降级")
    return raw


def request_for(payload: Mapping[str, Any], *, task_id: str, gpu_uuid: str,
                wall_seconds: float = DEFAULT_WALL_SECONDS) -> dict:
    """构造发往启动器的请求。**只有这四个键 + action**，多一个都会被启动器拒。"""
    if not isinstance(payload, Mapping):
        raise TypeError("payload 必须是映射")
    return {
        "action": ACTION_ONCE,
        "task_id": str(task_id),
        "gpu_uuid": str(gpu_uuid),
        "payload": dict(payload),
        "wall_seconds": float(wall_seconds),
    }


def session_request(*, task_id: str, gpu_uuid: str,
                    wall_seconds: float = DEFAULT_WALL_SECONDS) -> dict:
    """常驻会话的握手请求。**不带 payload** —— 请求在放行之后才走流。"""
    return {
        "action": ACTION_SESSION,
        "task_id": str(task_id),
        "gpu_uuid": str(gpu_uuid),
        "wall_seconds": float(wall_seconds),
    }


def receipt_request(*, task_id: str) -> dict:
    """取最终回执。会话的回执不能挤进转发流，所以单独一个只读动作。"""
    return {"action": ACTION_RECEIPT, "task_id": str(task_id)}


def read_session_header(line: Any) -> Receipt:
    """会话放行头：`{"sandbox_session": {...}}`。

    它与 `read_receipt` 的区别只有一个：外层键是 `sandbox_session` 而不是
    `sandbox`，且**没有** `result`（会话的结果在流里）。判读规则完全相同 ——
    `state != enforced` 一律拒。
    """
    if isinstance(line, str):
        line = json.loads(line)
    if not isinstance(line, Mapping) or "sandbox_session" not in line:
        raise SandboxRefused("会话头缺失", state=STATE_UNAVAILABLE,
                             reason=f"首行不是沙箱会话头: {str(line)[:200]}")
    return read_receipt({"sandbox": line["sandbox_session"], "result": None})


def new_task_id(prefix: str = "call") -> str:
    """一次调用一个任务号。用随机后缀：回执与封存记录按任务号归档，重名会撞封存。"""
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class Receipt:
    """启动器回执的只读视图。**缺字段不补默认值**，缺就是缺。"""

    state: str
    result: Optional[dict] = None
    enforcement: Tuple[dict, ...] = ()
    not_enforced: Tuple[str, ...] = ()
    reason: str = ""
    judge_isolated: bool = True
    result_origin: str = ""
    #: 租约卡的**物理** UUID。容器内卡号恒为 0（§5.4），所以跨边界唯一可比的绑定是它。
    gpu_uuid: str = ""
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def enforced(self) -> bool:
        return self.state == STATE_ENFORCED

    def as_metrics(self) -> dict:
        """进 `VerificationResult.metrics` 的形状。"""
        return {
            "sandbox_state": self.state,
            "sandbox_enforced": self.enforced,
            "sandbox_judge_isolated": self.judge_isolated,
            "sandbox_gpu_uuid": self.gpu_uuid,
            "sandbox_result_origin": self.result_origin,
            "sandbox_not_enforced": list(self.not_enforced),
            "sandbox_enforcement": list(self.enforcement),
            "sandbox_reason": self.reason,
        }


def read_receipt(raw: Any) -> Receipt:
    """把启动器送来的一行 JSON 读成 `Receipt`。

    不认识的 `state` 也算拒判：一个新状态名意味着协议变了，而旧读者不能假装读懂了。
    """
    if not isinstance(raw, Mapping):
        raise SandboxRefused("回执不是 JSON 对象", state=STATE_UNAVAILABLE,
                             reason=f"拿到 {type(raw).__name__}")
    sandbox = raw.get("sandbox")
    if not isinstance(sandbox, Mapping):
        raise SandboxRefused("回执里没有 sandbox 段", state=STATE_UNAVAILABLE,
                             reason="启动器回执缺少 sandbox")
    state = str(sandbox.get("state") or "")
    if state not in STATES:
        raise SandboxRefused(f"不认识的沙箱状态: {state!r}", state=STATE_UNAVAILABLE,
                             reason=str(sandbox.get("reason") or ""))
    rows = sandbox.get("enforcement")
    enforcement: Tuple[dict, ...] = ()
    entries: List[str] = []
    if isinstance(rows, list):
        enforcement = tuple(row for row in rows if isinstance(row, dict))
        entries = [str(row.get("item")) for row in enforcement
                   if row.get("state") != "enforced"]
    result = raw.get("result")
    if not isinstance(result, dict):
        result = None
    return Receipt(
        state=state,
        result=result,
        enforcement=enforcement,
        not_enforced=tuple(entries),
        reason=str(sandbox.get("reason") or ""),
        judge_isolated=bool(sandbox.get("judge_isolated", False)),
        result_origin=str(sandbox.get("result_origin") or ""),
        gpu_uuid=str(sandbox.get("gpu_uuid") or ""),
        raw=dict(raw),
    )


def refusal_of(receipt: Receipt) -> Optional[SandboxRefused]:
    """合格返回 `None`；不合格返回一条带逐项读数的拒绝。"""
    if receipt.enforced:
        return None
    message = f"{receipt.state}: {receipt.reason or '未说明'}"
    if receipt.not_enforced:
        message += f"（未成立: {','.join(receipt.not_enforced)}）"
    klass = SandboxUnavailable if receipt.state in (STATE_UNAVAILABLE, STATE_BUSY) else SandboxRefused
    return klass(message, state=receipt.state, not_enforced=receipt.not_enforced,
                 enforcement=receipt.enforcement, reason=receipt.reason)


#: 摊到结果顶层的沙箱键。`oracle` 读的是 metrics 顶层，只放在嵌套的 `sandbox` 里等于没人读。
FLATTEN_KEYS = ("sandbox_enforced", "sandbox_judge_isolated", "sandbox_state",
                "sandbox_result_origin", "sandbox_not_enforced", "sandbox_gpu_uuid")


def attach(result: dict, metrics: Mapping) -> dict:
    """把沙箱度量挂到一次结果的**顶层**（同时保留嵌套的 `sandbox`）。

    一次性与会话共用这一处：会话模式下容器只有一个，所以整段会话共用同一份回执 ——
    每个回复都要挂，否则「L3 拿到的是没有资格覆盖的读数」会在会话路径上重演一遍。
    """
    out = dict(result or {})
    if not metrics:
        return out
    out.setdefault("sandbox", dict(metrics))
    for key in FLATTEN_KEYS:
        out.setdefault(key, metrics.get(key))
    return out


def unwrap(raw: Any) -> dict:
    """回执 → 结果载荷。不合格就抛，合格就把 `sandbox` 记进结果。"""
    receipt = read_receipt(raw)
    problem = refusal_of(receipt)
    if problem is not None:
        raise problem
    return attach(dict(receipt.result or {}), receipt.as_metrics())


def last_json_line(text: str) -> Any:
    """远端输出里最后一行 JSON。**只用于启动器自己的回执**（单行、我们自己写的）。"""
    for line in reversed(str(text or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise SandboxRefused("启动器没有输出回执", state=STATE_UNAVAILABLE,
                         reason=f"stdout 末尾: {str(text or '')[-300:]}")


def forced_entry(environ: Optional[Mapping[str, str]] = None) -> bool:
    env = os.environ if environ is None else environ
    return str(env.get(ENV_FORCED, "") or "").strip() in ("1", "true", "yes")


def remote_command(environ: Optional[Mapping[str, str]] = None) -> str:
    """要发给 ssh 的远端命令。

    强制入口下必须是**空串**：sshd 会用 `command=` 覆盖它，而留下的
    `SSH_ORIGINAL_COMMAND` 只要非空就会被启动器拒绝。空串是唯一合法的「什么都不说」。
    """
    return "" if forced_entry(environ) else launcher_command(environ)


def ready_request() -> dict:
    return {"action": "ready"}


def readiness(raw: Any) -> dict:
    """读 `action="ready"` 的回答。不合格就抛 —— 与回执同一条规矩。"""
    sandbox = (raw or {}).get("sandbox") if isinstance(raw, Mapping) else None
    if not isinstance(sandbox, Mapping):
        raise SandboxUnavailable("启动器没有回答就绪自检", state=STATE_UNAVAILABLE,
                                 reason=str(raw)[:200])
    if not sandbox.get("ready"):
        raise SandboxUnavailable("沙箱部署不就绪: " + str(sandbox.get("reason") or ""),
                                 state=STATE_UNAVAILABLE,
                                 reason=str(sandbox.get("reason") or ""))
    return dict(sandbox)


def pick_card(cards, required_uuid: str = "", required_index=None):
    """选卡：利用率优先、显存次之 —— 与老路径 `_pinned_gpu` 同一条策略。

    换到启动器这边答，是因为受强制命令约束后控制端**问不了宿主**；而「按利用率选卡」
    这条策略本身没变，所以判决仍然可比。
    """
    usable = []
    for card in cards or ():
        try:
            index, free, util = int(card["index"]), int(card["free_mb"]), int(card["util_pct"])
        except (KeyError, TypeError, ValueError):
            continue
        if required_uuid:
            if card.get("uuid") == required_uuid:
                return dict(card)
            continue
        if required_index is not None and index != required_index:
            continue
        if free < 1024:                      # 与老路径同一个门槛：低于 1 GB 不选
            continue
        usable.append(((-util, free), card))
    if required_uuid or required_index is not None:
        return None
    if not usable:
        return None
    return dict(max(usable, key=lambda item: item[0])[1])


def launcher_command(environ: Optional[Mapping[str, str]] = None) -> str:
    """启动器调用行。配置路径与启动器路径都由环境给，**不从任务载荷里取**。"""
    env = os.environ if environ is None else environ
    launcher = str(env.get(ENV_LAUNCHER) or DEFAULT_LAUNCHER)
    config = str(env.get(ENV_CONFIG) or "")
    parts = []
    if config:
        parts.append(f"OPERATOR_AGENT_SANDBOX_CONFIG={_quote(config)}")
    parts.append(_quote(launcher))
    return " ".join(parts)


def _quote(text: str) -> str:
    import shlex
    return shlex.quote(os.path.expanduser(str(text)))