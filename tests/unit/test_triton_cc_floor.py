# -*- coding: utf-8 -*-
"""CC 下限预检：一台编不出码的卡，不许变成一张候选能力表。

起因是三次选卡提问（TITAN X 5.2 / P4 6.1 / 市场 20 档）。判据本身在仓里：Triton 的
CUDA 后端有 CC 下限，而失败路由的 `_INFRA_MARKERS` 只认 oom 那一族 ⇒ 架构不支持产生的
编译失败会被记成**候选失败**（不算迭代、不学习、重试也不救），跑完一整轮交出的是
「这个 agent 写的核全错」，而真因是这台机器不能编译。见 docs/research/80 §2 判据 1。

两道保障分开钉：
  * 纯函数：判词与拒绝的边界（含「解析不出来 ≠ 低于下限」这条反向对照）。
  * 接线：**2026-12-08 随旧内层循环退役**。原先的第二半是「预检在 `Conductor.execute`
    里，而且在任何 LLM 调用之前」—— `Conductor` 没了，那条接线不存在，于是这一族用例
    连同 `_calls_to` / `_CONDUCTOR_SOURCE` / `_BoomLlm` / `_task` 四个夹具、以及
    `TestItIsActuallyWired` 整族一起删除。判据本身仍活着（上面那些用例守的就是它），
    现役接线在 `operator_agent/app/host_workflow.py`（host 路径的 L1 预检），由
    `tests/unit/test_host_workflow.py` 覆盖；覆盖缺口记在
    `docs/architecture/legacy-loop-retirement-20261208.md`。
"""
import unittest

from operator_agent.core.hardware_caps import (
    TRITON_MIN_CC_MAJOR, TritonUnsupported, require_triton_support, triton_cc_verdict)

P4 = {"name": "Tesla P4", "compute_capability": "6.1", "device": "cuda"}
BELOW = ("5.2", "6.0", "6.1", "3.7")
SUNSET = ("7.0", "7.2", "7.5")
OK = ("8.0", "8.6", "8.9", "9.0", "10.0", "12.0")
UNPARSEABLE = (None, "", "unknown", "gfx90a", "  ", "x.y")


class TestVerdict(unittest.TestCase):

    def test_below_the_floor_is_named_below(self):
        for cc in BELOW:
            self.assertEqual("below", triton_cc_verdict({"compute_capability": cc})[0], cc)

    def test_the_floor_itself_and_above_are_not_below(self):
        for cc in SUNSET:
            self.assertEqual("sunset", triton_cc_verdict({"compute_capability": cc})[0], cc)
            self.assertEqual(("sunset", cc), require_triton_support({"compute_capability": cc}),
                             "%s 只该被提示，不该被拦下" % cc)
        for cc in OK:
            self.assertEqual("ok", triton_cc_verdict({"compute_capability": cc})[0], cc)
            self.assertEqual(("ok", cc), require_triton_support({"compute_capability": cc}), cc)

    def test_unparseable_is_unknown_not_zero(self):
        """**这是本模块最重要的一条**：悄悄当 0 就把 CPU 回退和模拟器一起判死了。"""
        for cc in UNPARSEABLE:
            self.assertEqual("unknown", triton_cc_verdict({"compute_capability": cc})[0],
                             repr(cc))
            self.assertEqual("unknown", require_triton_support({"compute_capability": cc})[0],
                             repr(cc))

    def test_real_backends_without_cc_are_not_refused_here(self):
        """反向对照：MockGPU 与 LocalExecutor 的字典里没有 cc。

        拦它们不是这道门的活（`smem_budget()` 与采集器管「没探测到」）；混在一起会让
        无 GPU 的开发路径整条打回。
        """
        from operator_agent.execute.mock_gpu import MockGPU
        from operator_agent.execute.remote_executor import LocalExecutor
        for info in (MockGPU().get_hardware_info(), LocalExecutor().get_hardware_info()):
            self.assertEqual("unknown", require_triton_support(info)[0])


class TestRefusal(unittest.TestCase):

    def test_p4_is_refused_before_anything_else(self):
        with self.assertRaises(TritonUnsupported) as ctx:
            require_triton_support(P4)
        msg = str(ctx.exception)
        self.assertIn("6.1", msg, "要回显读到的 cc")
        self.assertIn("Tesla P4", msg, "要回显设备名")
        self.assertIn(str(TRITON_MIN_CC_MAJOR), msg, "要说清下限在哪")
        self.assertIn("候选失败", msg, "要说清**为什么**不许跑到编译期")
        self.assertIn("docs/research/80", msg, "要指到判据出处")

    def test_the_backend_label_is_carried_into_the_message(self):
        with self.assertRaises(TritonUnsupported) as ctx:
            require_triton_support(P4, context="ssh:gpu-3")
        self.assertIn("ssh:gpu-3", str(ctx.exception))

    def test_at_or_above_the_floor_returns_the_verdict(self):
        self.assertEqual(("ok", "8.6"), require_triton_support({"compute_capability": "8.6"}))
