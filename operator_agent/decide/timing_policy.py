"""L3 的采样协议身份 —— 「这个数是怎么量出来的」要能被核对，不能只留在代码常量里。

问题：`warmup` / `repeat` / 时间预算 / L2 flush 这些参数分散在三处（本地验证器、
远端 runner、成对标定），而回执里只有**运行时身份**（GPU UUID、torch/triton/CUDA
版本）。于是：

* 谁把 `REPEAT_MS_BUDGET` 调一下，同一个核的 p50 就变了，而两份回执的
  `timing_identity_hash` 一模一样 —— 看不出差别；
* 本地用「固定 2 次预热 / 5 次计时」，远端用「时间预算折算成次数」，**本来是两套
  协议**，却都写进同一个 `measurement_validity` 字段。

这里给出一份**可核对的协议身份**：`schema` + `mode` + 参数 + 有效轮数。
`mode` 是关键的一格 —— `fixed_counts`（本地/mock）与 `time_budget`（远端）在语义上
不可互换，前者「跑 5 次」，后者「至少跑 5 次，快核会被自动加采样直到时间预算用满」。

⚠️ 远端的身份由**远端自己报**（它知道自己的预算常量），控制端只负责搬运与展示。
控制端不猜远端的常量：抄一份就会漂，而漂了没有任何东西会响。
"""
from __future__ import annotations

from typing import Optional

#: 协议身份的 schema 号。参数语义一变就换号。
SCHEMA = "timing-policy-v1"

#: 「固定次数」——本地控制机与 mock 后端用的那条。有效轮数恒等于 `repeat`。
MODE_FIXED_COUNTS = "fixed_counts"
#: 「按时间预算折算次数」——远端 runner 用的那条；有效轮数由**估时**决定。
MODE_TIME_BUDGET = "time_budget"
#: 后端自己负责测量（fixture / 假后端）。控制端不对它的采样说任何话。
MODE_BACKEND_OWNED = "backend_owned"

MODES = (MODE_FIXED_COUNTS, MODE_TIME_BUDGET, MODE_BACKEND_OWNED)


def local(warmup: int = 2, repeat: int = 5, runs: Optional[int] = None) -> dict:
    """本地/mock 那条的协议身份。`runs` 缺省等于 `repeat`（固定次数没有折算）。"""
    return dict(schema=SCHEMA, mode=MODE_FIXED_COUNTS, warmup=int(warmup),
                repeat=int(repeat), effective_runs=int(repeat if runs is None else runs))


def backend_owned() -> dict:
    """fixture / 假后端：测量由后端自己完成，控制端只知道「不是我量的」。"""
    return dict(schema=SCHEMA, mode=MODE_BACKEND_OWNED)


def problems(identity) -> list:
    """形状校验。返回空表 = 这份身份可用于比对；否则逐条说明。

    只校验**能校验的**：控制端不认识远端预算的取值，所以不检查数值范围，
    只要求「说了是哪套协议」以及「有效轮数是正数」。
    """
    if not isinstance(identity, dict):
        return [f"timing_policy 必须是对象: {type(identity).__name__}"]
    errors = []
    if identity.get("schema") != SCHEMA:
        errors.append(f"timing_policy.schema 不认识: {identity.get('schema')!r}")
    mode = identity.get("mode")
    if mode not in MODES:
        errors.append(f"timing_policy.mode 不在词表里: {mode!r}")
    if mode in (MODE_FIXED_COUNTS, MODE_TIME_BUDGET):
        for key in ("warmup", "repeat"):
            value = identity.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                errors.append(f"timing_policy.{key} 必须是非负整数: {value!r}")
        runs = identity.get("effective_runs")
        if runs is not None and (not isinstance(runs, int) or isinstance(runs, bool)
                                 or runs <= 0):
            errors.append(f"timing_policy.effective_runs 必须是正整数: {runs!r}")
    return errors


def comparable(left, right) -> Optional[bool]:
    """两组读数是否同一套协议。

    `None` = **判不了**（任一侧没报身份，或身份本身不自洽）—— 三态，不是「相同」。
    这是本项目一贯的处理：缺证据不等于证据成立。
    """
    if problems(left) or problems(right):
        return None
    if left.get("mode") != right.get("mode"):
        return False
    key = ("schema", "mode", "warmup", "repeat")
    if any(left.get(k) != right.get(k) for k in key):
        return False
    return True


def describe(identity) -> str:
    """给报告/日志的一句话。缺身份时说「没报」，不说「默认」。"""
    if problems(identity):
        return "采样协议未确立（该读数没有协议身份）"
    mode = identity["mode"]
    if mode == MODE_BACKEND_OWNED:
        return "采样协议：后端自有（控制端未参与采样）"
    runs = identity.get("effective_runs")
    tail = f"，有效 {runs} 轮" if isinstance(runs, int) and not isinstance(runs, bool) else ""
    label = "固定次数" if mode == MODE_FIXED_COUNTS else "按时间预算折算"
    return f"采样协议：{label}（预热 {identity['warmup']} / 计时 {identity['repeat']}{tail}）"