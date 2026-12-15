"""§10.3 的候选选择：`score(c)` + ε-greedy + 分相预算（Stage 3 第三片）

设计 §10.3 逐字：

```
score(c) = P(beats_best | 观测) × 预期增益 / 预期 GPU 秒
选择: ε 概率 → 最不确定 / 未探索区域; 1-ε → 期望增益最高
```

三个"落不了地"的疑点各自在这一片被回答，并且都被用例钉住：

1. **ε-greedy 要不要随机源？** 不要。`bandit.py` 的模块注释早就写了「不用 ε-greedy，
   因为它需要随机源 ⇒ 可复算性没了」。那句**理由**仍然成立，但它不构成禁令：抽签值取
   `(seed, 轮次)` 的纯函数，分布上还是 ε，重跑逐位一致。
2. **分母（预期 GPU 秒）从哪来？** 控制端观测到的测量墙钟 —— 与 §10.2 的墙钟预算同一个
   货币。本臂没有成本证据 ⇒ 用全局均值兜底；全局也没有 ⇒ 分数**算不出来**（不是拿 1.0 编）。
3. **分相预算怎么"不是一句注释"？** 计划格子是**限制选择的输入**：探索那格用完就只许精修
   （`forced` 记下原因），两格都没了才停。计划被突破时账本里 `over_plan` 会涨。

运行: python3 -m unittest tests.test_selection -v
"""

import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from operator_agent.execute.budget import BudgetLedger, BudgetPlan
from operator_agent.core.kernel_db import KernelDatabase
from operator_agent.execute.mock_gpu import MockGPU
from tests.unit.test_template_queue import _TemplateBackend, _DesignerOnlyLLM
from operator_agent.core.candidates import ParamSpace








class TestThePhaseBudget(unittest.TestCase):

    def test_plan_caps_are_visible_as_room(self):
        led = BudgetLedger(BudgetPlan(oracle_total=100))
        self.assertEqual(55, led.phase_room("explore"), "总数 100 ⇒ 55% 那一格")
        self.assertEqual(30, led.phase_room("refine"), "30% 那一格")
        self.assertEqual(5, led.phase_room("calibration"))
        self.assertEqual(10, led.phase_room("confirm"), "预留那一格也有计划值")
        self.assertEqual(("explore", "refine"), led.phases_with_room(),
                         "计划格子只约束探索/精修那两个 (标定与预留不参与选择)")

    def test_without_a_plan_everything_has_room(self):
        led = BudgetLedger()
        self.assertIsNone(led.phase_room("explore"), "没有计划 ⇒ 没有上限可言 (不是 0)")
        self.assertEqual(("explore", "refine"), led.phases_with_room())

    def test_spending_beyond_the_plan_is_recorded_not_fatal(self):
        """计划是计划: 突破它要留痕 (over_plan), 但不把整个运行停掉"""
        led = BudgetLedger(BudgetPlan(oracle_total=10))     # 探索 5 次那一格
        for _ in range(7):
            led.oracle_spend("explore")
        self.assertEqual(2, led.over_plan.get("explore"), "第 6、7 次是超计划")
        self.assertEqual(-2, led.phase_room("explore"))
        self.assertEqual(("refine",), led.phases_with_room())
        self.assertEqual(2, led.as_dict()["over_plan"]["explore"])

    def test_the_confirm_reserve_is_still_untouchable(self):
        """分相不许把「最后 10% 不可挪用」拆掉"""
        led = BudgetLedger(BudgetPlan(oracle_total=10))
        for _ in range(9):
            led.oracle_spend("explore")
        self.assertFalse(led.oracle_may("explore", 1))
        self.assertTrue(led.oracle_may("confirm", 1))
        self.assertGreater(led.over_plan.get("explore", 0), 0,
                           "超计划记账与硬边界是两件事, 都要在")





if __name__ == "__main__":
    unittest.main(verbosity=2)
