"""旧内层循环退役后，真机驱动仍然存在的那个缺口 —— 以及为什么是显式报错。

2026-12-08：`Conductor.execute()` 随旧内层循环一起退役。十二个真机驱动原先靠它跑
「生成候选 → 多轮搜索/修复 → 三级验证 → 落产物」。那条能力**没有**替代实现：
host 路径（`operator_agent/app/host_workflow.py` + `hitl_tools.prepare/verify`）是
产品面的替代，但它不是这些驱动能直接复用的编排层 —— 驱动各有自己的冻结计划、
授权哈希、准备账与 claim 语义。

所以这里**不是**「静默换一条路」，而是显式停下。一个真机 harness 在无人察觉的
情况下换了实验对象，比当场停下更坏：读数还在，但它测的不再是原来那个东西。

驱动的前半段仍然活着、仍然有守卫：计划冻结、授权哈希、准备失败时的清理、
claim 的排他性、留痕与审计。执行段到这里为止。

缺口记在 `docs/architecture/legacy-loop-retirement-20261208.md`（「真机驱动缺口」）。
"""


class LegacyInnerLoopRetired(RuntimeError):
    """旧内层循环（Conductor 主循环）已退役，本驱动没有可执行的替代路径。"""

    def __init__(self, driver: str):
        super().__init__(
            f"{driver}: 旧内层循环（Conductor 主循环）已于 2026-12-08 退役，"
            "本驱动的执行段没有替代实现；产品面的替代是 host 路径"
            "（operator_agent/app/host_workflow.py + hitl_tools.prepare/verify）。"
            "计划的冻结、授权哈希、准备与清理这段仍然可用。")
        self.driver = driver
