"""把框架验收的结论翻成**下一步**，并把触发它的那条观测一起带上。

分工：插件只给事实与准入（这条观测支持哪个动作、为什么不支持别的），
**假设与决定由 DSH 主会话写**。所以这里不生成"我猜该试 swap 而不是 merge"这种话 ——
那需要看代码；它只给 `action` + `trigger` + 预算事实，让宿主在握有源码与上下文时决定。

五个动作（闭合词表）：

    deliver   证据成立且达到门槛 → 走交付
    fix       候选本身不成立（整层质量/核质量/回退/上限）→ 改源码
    optimize  候选成立但**整层没有可分辨改善** → 让宿主提一个可证伪的优化假设
    retest    读数不可用（参考缺失、测量不可信、共享卡干扰）→ 先去重测，**别改源码**
    stop      预算耗尽或任务已关 → 保存证据并停止

两条纪律：

* **「没得判」不是「没问题」**：`insufficient_evidence` 绝不映射成 `deliver`；
* **「测量无效」不是「候选更慢」**：共享卡干扰/读数不可用只会进 `retest`，
  不会进 `fix` —— 否则一次抖动就会让宿主去改一份没错的源码。
"""
from __future__ import annotations

from typing import Optional

ACTION_DELIVER = "deliver"
ACTION_FIX = "fix"
ACTION_OPTIMIZE = "optimize"
ACTION_RETEST = "retest"
ACTION_STOP = "stop"
ACTIONS = (ACTION_DELIVER, ACTION_FIX, ACTION_OPTIMIZE, ACTION_RETEST, ACTION_STOP)

#: 需要设备阶段证据的触发源：今天没有量具，显式记「未确立」，不假装检查过。
DEVICE_TRIGGERS = ("shared_device_contamination", "measurement_uninformative")


def _forward(receipt):
    return ((receipt or {}).get("forward_ms") or {}).get("p50")


def _worst_quality(candidate):
    """整层质量里最该被看的那一格：非有限值优先，其次坏元素数。"""
    rows = [row for row in (candidate or {}).get("quality") or [] if isinstance(row, dict)]
    if not rows:
        return None
    nonfinite = max((row.get("candidate_nonfinite") or 0) for row in rows)
    bad = max((row.get("bad_elements") or 0) for row in rows)
    worst = max(rows, key=lambda row: (row.get("candidate_nonfinite") or 0,
                                       row.get("bad_elements") or 0))
    return dict(candidate_nonfinite=nonfinite, bad_elements=bad,
                max_abs_error=worst.get("max_abs_error"),
                compared_elements=worst.get("compared_elements"))


def next_action(receipt: dict, *, budget: Optional[dict] = None) -> dict:
    """输入一份 `operator-v09-framework-decision-v1` 回执（或它的一半），输出下一步。

    `budget` 是任务预算快照的**相关几格**（`expired` / `remaining_verifications`）；
    缺省表示调用方没给 —— 那就**不判**「预算耗尽」，而不是当成还有额度。
    """
    receipt = receipt or {}
    # 预算既可以直接传（调用方手里有账本），也可以随回执一起传（JSON 往返时它就落在
    # 回执里）。显式参数优先 —— 那一路的时效性更好。
    if budget is None:
        budget = receipt.get("budget")
    decision = receipt.get("decision") or {}
    verdict = decision.get("decision")
    candidate = receipt.get("candidate") or {}
    reference = receipt.get("reference") or {}
    trigger = {"decision": verdict, "reasons": list(decision.get("reasons") or [])}

    if verdict == "adopt_candidate":
        return dict(action=ACTION_DELIVER,
                    detail="框架验收成立且整层改善达到门槛，可以进入交付",
                    trigger=trigger, budget=_budget_facts(budget))

    if verdict == "keep_reference":
        reasons = trigger["reasons"]
        if "forward_regression" in reasons:
            # 候选把整层拖慢了：这不是「没找到收益」，是**这条改法本身有害**。
            # 动作仍是 optimize（源码是对的，只是慢），但话要说清楚。
            return dict(action=ACTION_OPTIMIZE,
                        detail=("候选让整层变慢；要么放弃这条改法，要么给出一个可证伪的"
                                "优化假设（先解释慢在哪里）"),
                        trigger=dict(trigger, **{
                            "forward_gain_pct": decision.get("forward_gain_pct"),
                            "candidate_kernel_p50_ms": decision.get("candidate_kernel_p50_ms"),
                            "reference_kernel_p50_ms": decision.get("reference_kernel_p50_ms"),
                            "candidate_forward_p50_ms": decision.get("candidate_forward_p50_ms"),
                            "reference_forward_p50_ms": decision.get("reference_forward_p50_ms"),
                        }),
                        requires_host_hypothesis=True,
                        budget=_budget_facts(budget))
        if "no_forward_gain" in reasons:
            # 候选能跑、质量过、整层没变 —— 这正是「kernel 更快不等于整层更快」那一格。
            return dict(action=ACTION_OPTIMIZE,
                        detail=("候选成立但整层没有可分辨改善；宿主需要给出一个可证伪的"
                                "优化假设（改的是整层里真正占时间的那一段）"),
                        trigger=dict(trigger, **{
                            "forward_gain_pct": decision.get("forward_gain_pct"),
                            "candidate_kernel_p50_ms": decision.get("candidate_kernel_p50_ms"),
                            "reference_kernel_p50_ms": decision.get("reference_kernel_p50_ms"),
                            "candidate_forward_p50_ms": decision.get("candidate_forward_p50_ms"),
                            "reference_forward_p50_ms": decision.get("reference_forward_p50_ms"),
                        }),
                        requires_host_hypothesis=True,
                        budget=_budget_facts(budget))
        # 质量/核质量/回退/上限：都是候选自身不成立 ⇒ 改源码。
        quality = _worst_quality(candidate)
        return dict(action=ACTION_FIX,
                    detail="候选在框架验收里不成立；按下面这条观测改源码，不要重跑碰运气",
                    trigger=dict(trigger, worst_quality=quality,
                                 kernel_quality=_kernel_quality_summary(candidate),
                                 limit_failures=list(candidate.get("limit_failures") or []),
                                 fallback=(candidate.get("fallback") or {}).get("passed")),
                    budget=_budget_facts(budget))

    if verdict == "insufficient_evidence":
        reasons = trigger["reasons"]
        exhausted = _exhausted(budget)
        if exhausted:
            return dict(action=ACTION_STOP,
                        detail="预算耗尽且结论未确立：保存现有证据并停止，不追加额度",
                        trigger=trigger, budget=_budget_facts(budget))
        if "candidate_not_reached" in reasons:
            # 适配器没把候选接进调用点 —— 这不是候选的错，改源码是白改。
            return dict(action=ACTION_FIX,
                        detail="候选没有在整层前向里被调用；先修适配器/调用点，不是改核",
                        trigger=dict(trigger, call_site=(candidate.get("call_site") or {})),
                        fix_target="adapter",
                        budget=_budget_facts(budget))
        return dict(action=ACTION_RETEST,
                    detail="读数不可用或证据不完整；先补齐/重测，别改源码",
                    trigger=trigger,
                    device_triggers_not_established=list(DEVICE_TRIGGERS),
                    budget=_budget_facts(budget))

    # 认不出的结论：不猜下一步。宁可停在这里，也不要按一个没见过的词去改代码。
    return dict(action=ACTION_STOP,
                detail=f"认不出的框架结论 {verdict!r}：不据此改源码，交回人看",
                trigger=trigger, budget=_budget_facts(budget))


def _kernel_quality_summary(candidate) -> Optional[dict]:
    rows = [row for row in (candidate or {}).get("kernel_quality") or [] if isinstance(row, dict)]
    if not rows:
        return None
    worst = max(rows, key=lambda row: (row.get("candidate_nonfinite") or 0,
                                       row.get("bad_elements") or 0))
    return dict(passed=all(row.get("passed") for row in rows),
                max_abs_error=worst.get("max_abs_error"),
                bad_elements=worst.get("bad_elements"))


def _exhausted(budget) -> Optional[bool]:
    """预算耗尽的判定。没有预算快照 ⇒ `None`（未确立），不是 `False`。"""
    if not isinstance(budget, dict):
        return None
    if budget.get("expired") is True:
        return True
    remaining = budget.get("remaining_verifications")
    if isinstance(remaining, int) and not isinstance(remaining, bool):
        return remaining <= 0
    return None


def _budget_facts(budget) -> dict:
    if not isinstance(budget, dict):
        return dict(reported=False, exhausted=None)
    return dict(reported=True, exhausted=_exhausted(budget),
                remaining_verifications=budget.get("remaining_verifications"),
                expired=budget.get("expired"))