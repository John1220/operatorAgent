"""HAP: 每个用例解析算出的**硬件锚定性能上限** —— 性能那一轴的第二个锚

借的是 CANN Bench 的那条口径（arXiv:2607.20518）：**性能这一轴同时对照两个锚** ——
开箱基线与每个用例解析算出的硬件锚定上限。本仓本来只有第一个锚，以及一个
**按精度**的标量下界（`reference_lower_bound_tflops`）。这个文件钉住 HAP 那一半:

1. **判据是纯函数**（`measurement.hap_ceiling_gflops` / `hap_attainment_pct` /
   `hap_anchor`）: 缺输入 ⇒ None（不是 0）；`bool` 不许当数字。
2. **发布在验证侧**（`verifier._roofline_analysis`）: 逐用例发布，且**算力那一侧
   必须是规格峰值** —— 拿实测参考下界当 HAP 的算力侧, HAP 就退化成那个按精度的
   标量, 「每用例解析」这半条白做（这是本片最容易写错的一处）。
3. **有读者**: 宿主上下文的投影、宿主上下文里的「两个锚」、优化诊断的 headroom、
   搜索目标的逐用例两锚。
4. **不开判停出口**: HAP 是**解析**上限, 只有实测的参考下界配开天花板出口。

运行: python3 -m pytest tests/unit/test_hap_anchor.py -q
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from backend_fakes import DeclaredFakeBackend
from operator_agent.core import hardware_caps as hc
from operator_agent.core.backend_caps import Cap
from operator_agent.core.schemas import (
    ConstraintSpec, Precision, SourceSpec, TargetSpec, TaskComplexity,
    TaskSchema, TaskType,
)
from operator_agent.decide.measurement import (
    HAP_KEY_ATT, HAP_KEY_GFLOPS, HAP_KEY_SOURCE, HAP_SOURCE,
    hap_anchor, hap_anchor_of_roofline, hap_attainment_pct, hap_ceiling_gflops,
    reference_ceiling_reached,
)
from operator_agent.decide.verifier import Verifier
from operator_agent.generate.host_context import _performance_projection
from operator_agent.generate.optimize_diagnoser import diagnose_optimization

H20_INFO = {"name": "NVIDIA H20", "device": "cuda", "compute_capability": "9.0"}
#: H20 的表值: tf32 74 TFLOPS / 显存带宽 4000 GB/s（`verifier._PEAK_BY_NAME`）。
H20_TF32_GFLOPS = 74000.0
H20_BANDWIDTH_GBS = 4000.0


def _task(shape=(64, 64, 64), min_speedup=5.0):
    return TaskSchema(
        task_type=TaskType.OPERATOR_GENERATION,
        source=SourceSpec(framework="pytorch", kernel_type="matmul", fused_ops=[],
                          complexity=TaskComplexity.MEDIUM),
        target=TargetSpec(hardware="mock_gpu", dsl="python", compute_units=78,
                          warp_size=32),
        constraints=ConstraintSpec(precision=Precision.FP32, min_speedup=min_speedup,
                                   max_error=1e-5, shapes=(shape,)),
    )


def _inputs(m=64, n=64, k=64):
    """形状对了就够 —— 算术强度只读形状与**声明精度**的字节数。

    用 `broadcast_to` 造视图: 4096³ 那组要的是 AI = 682.67, 不是那 200 MB 内存。
    """
    a = np.broadcast_to(np.zeros((1,), dtype=np.float32), (m, k))
    b = np.broadcast_to(np.zeros((1,), dtype=np.float32), (k, n))
    return {"A": a, "B": b}


class TestTheCriterionIsPure(unittest.TestCase):
    """判据本身: 一个纯函数, 没有真源、没有 I/O、没有猜测。"""

    def test_the_ceiling_is_the_tighter_of_the_two_roofline_lines(self):
        # memory-bound 侧 (AI × 带宽) 更紧 ⇒ 取它; compute-bound 侧 (峰值) 更紧 ⇒ 取它。
        self.assertAlmostEqual(4000.0 * 10.0, hap_ceiling_gflops(10.0, 74000.0, 4000.0))
        self.assertAlmostEqual(74000.0, hap_ceiling_gflops(682.0, 74000.0, 4000.0))

    def test_a_missing_side_is_none_not_zero(self):
        """缺证据不是「上限是零」—— 零会让达成率变成 0/0 或除零。"""
        for args in ((0.0, 74000.0, 4000.0), (10.0, 0.0, 4000.0), (10.0, 74000.0, 0.0),
                     (None, 74000.0, 4000.0), (10.0, None, 4000.0), (10.0, 74000.0, None)):
            self.assertIsNone(hap_ceiling_gflops(*args), args)

    def test_a_bool_is_not_a_number(self):
        """`isinstance(True, int)` 在 Python 里是真的 —— 不显式排除就会把 True 当 1。"""
        self.assertIsNone(hap_ceiling_gflops(True, 74000.0, 4000.0))
        self.assertIsNone(hap_attainment_pct(True, 100.0))
        self.assertIsNone(hap_attainment_pct(100.0, True))

    def test_attainment_is_against_the_ceiling_itself(self):
        self.assertAlmostEqual(50.0, hap_attainment_pct(5000.0, 10000.0))
        self.assertIsNone(hap_attainment_pct(0.0, 10000.0))
        self.assertIsNone(hap_attainment_pct(5000.0, None))

    def test_the_reader_returns_none_when_the_roofline_has_no_hap(self):
        self.assertIsNone(hap_anchor_of_roofline({}))
        self.assertIsNone(hap_anchor_of_roofline(None))
        self.assertIsNone(hap_anchor({}))
        self.assertIsNone(hap_anchor({"roofline_analysis": {"hap_gflops": 0.0}}))

    def test_the_reader_reads_both_shapes_of_the_same_key(self):
        roofline = {HAP_KEY_GFLOPS: 42666.7, HAP_KEY_ATT: 2.3, HAP_KEY_SOURCE: HAP_SOURCE}
        by_block = hap_anchor_of_roofline(roofline)
        by_metrics = hap_anchor({"roofline_analysis": roofline})
        self.assertEqual(by_block, by_metrics)
        self.assertAlmostEqual(42666.7, by_block["ceiling_gflops"])
        self.assertAlmostEqual(2.3, by_block["attainment_pct"])


class TestThePublisherInTheVerifier(unittest.TestCase):
    """发布面: 逐用例、算力侧用规格峰值、门槛与 `peak_trusted` 同一个位。"""

    def setUp(self):
        hc.forget_measured_peaks()
        self.addCleanup(hc.forget_measured_peaks)

    def _verifier(self, hw=None):
        fake = DeclaredFakeBackend(caps=(Cap.REAL_DEVICE,),
                                   get_hardware_info=lambda: dict(hw or H20_INFO))
        return Verifier(fake)

    def _roofline(self, verifier, task=None, inputs=None, gflops=1000.0, compute_path="tf32_tensor_core"):
        return verifier._roofline_analysis(
            task=task or _task(), bench_inputs=inputs or _inputs(),
            actual_gflops=gflops, actual_bandwidth_gbs=100.0, compute_path=compute_path)

    def test_the_ceiling_is_published_with_its_source(self):
        r = self._roofline(self._verifier())
        self.assertIn(HAP_KEY_GFLOPS, r)
        self.assertEqual(HAP_SOURCE, r[HAP_KEY_SOURCE])
        # 64³ 的 AI = 2·M·N·K / ((M·K+K·N+M·N)·4) = 10.6667 < 脊点 18.5
        # ⇒ memory-bound ⇒ 上限取带宽那条线: 10.6667 × 4000 = 42666.7 GFLOPS。
        ai = 2 * 64 * 64 * 64 / (3 * 64 * 64 * 4)
        self.assertAlmostEqual(round(ai * H20_BANDWIDTH_GBS, 1), r[HAP_KEY_GFLOPS], places=1)
        self.assertAlmostEqual(1000.0 / r[HAP_KEY_GFLOPS] * 100.0, r[HAP_KEY_ATT], places=1)

    def test_the_ceiling_is_per_case(self):
        """**同一个精度**下两个形状给出两个上限 —— 这正是「按用例解析」那半条。"""
        v = self._verifier()
        small = self._roofline(v, task=_task((64, 64, 64)), inputs=_inputs(64, 64, 64))
        large = self._roofline(v, task=_task((4096, 4096, 4096)),
                               inputs=_inputs(4096, 4096, 4096))
        self.assertNotAlmostEqual(small[HAP_KEY_GFLOPS], large[HAP_KEY_GFLOPS], places=1)
        # 大矩阵是 compute-bound ⇒ 上限就是算力峰值; 小矩阵够不到 ⇒ 取带宽那条线。
        self.assertAlmostEqual(H20_TF32_GFLOPS, large[HAP_KEY_GFLOPS], places=1)
        self.assertLess(small[HAP_KEY_GFLOPS], large[HAP_KEY_GFLOPS])

    def test_the_measured_lower_bound_never_becomes_the_ceiling(self):
        """**最容易写错的一处**: 实测参考下界是按精度的标量, 拿它当 HAP 的算力侧,
        HAP 就退化成那个标量 —— 「每用例解析」这半条白做。

        所以: 记一次实测下界 (60 TFLOPS < 表值 74 TFLOPS) 之后, `hw_peak_gflops`
        换成实测值, 而 HAP 的算力那一侧**必须仍然是表值**。
        """
        v = self._verifier()
        hc.remember_reference_lower_bound(hc.device_key_of(H20_INFO), "tf32", 60.0,
                                          "L3 基线臂", {"baseline_ms": 0.5})
        r = self._roofline(v, task=_task((4096, 4096, 4096)),
                           inputs=_inputs(4096, 4096, 4096))
        self.assertAlmostEqual(60000.0, r["hw_peak_gflops"], places=1,
                               msg="分母换成实测值")
        self.assertAlmostEqual(H20_TF32_GFLOPS, r[HAP_KEY_GFLOPS], places=1,
                               msg="HAP 的算力侧必须是规格峰值, 不能是实测下界")

    def test_an_unknown_compute_path_publishes_no_ceiling(self):
        """算力路径认不出来 ⇒ 那个上限的算力侧没有指称对象 ⇒ 不发布 (不是 0)。"""
        r = self._roofline(self._verifier(), compute_path=None)
        self.assertIsNone(r[HAP_KEY_GFLOPS])
        self.assertIsNone(r[HAP_KEY_ATT])
        self.assertFalse(r["peak_trusted"])

    def test_an_unaudited_peak_row_publishes_no_ceiling(self):
        """表行口径没核过 (设备不认识) ⇒ 那个峰值可能偏小两倍 ⇒ 不拿它算上限。"""
        r = self._roofline(self._verifier(hw={"name": "Unknown Card",
                                               "device": "cuda",
                                               "compute_capability": "9.9"}))
        self.assertFalse(r["peak_trusted"])
        self.assertIsNone(r[HAP_KEY_GFLOPS])

    def test_the_ceiling_does_not_open_the_stop_exit(self):
        """HAP 是**解析**上限: 它不配开判停出口（出口只认实测的参考下界）。"""
        r = self._roofline(self._verifier())
        self.assertIsNotNone(r[HAP_KEY_GFLOPS])
        metrics = {"measurement_can_gate": True, "roofline_analysis": r}
        self.assertFalse(reference_ceiling_reached(metrics))


class TestTheReaders(unittest.TestCase):
    """有读者: 三个生产读取面各拿一份, 且都不许把 HAP 当成判决。"""

    def _metrics(self, **roofline):
        base = {HAP_KEY_GFLOPS: 42666.7, HAP_KEY_ATT: 2.3, HAP_KEY_SOURCE: HAP_SOURCE}
        base.update(roofline)
        return {"roofline_analysis": base, "gflops_utilization_pct": 1.4,
                "bandwidth_utilization_pct": 2.3, "speedup_vs_baseline": 1.05}

    def test_the_host_projection_carries_the_ceiling(self):
        perf = _performance_projection("L3", self._metrics())
        self.assertAlmostEqual(42666.7, perf["roofline"][HAP_KEY_GFLOPS])
        self.assertEqual(HAP_SOURCE, perf["roofline"][HAP_KEY_SOURCE])

    def test_the_host_sees_both_anchors_together(self):
        """性能那一轴的两个锚摆在一起: 基线锚 (倍数) 与 HAP 锚 (百分比)。"""
        perf = _performance_projection("L3", self._metrics())
        anchors = perf["performance_anchors"]
        self.assertAlmostEqual(1.05, anchors["baseline_speedup"])
        self.assertAlmostEqual(2.3, anchors["hap_attainment_pct"])

    def test_a_missing_anchor_is_absent_not_zero(self):
        perf = _performance_projection("L3", {"roofline_analysis": {"bound_type": "compute"}})
        self.assertNotIn("performance_anchors", perf)

    def test_the_diagnosis_reports_the_per_case_remainder(self):
        feedback = {"levels": {"L2": True},
                    "performance": {"roofline": {"bound_type": "compute",
                                                 "compute_used": "fp16_tensor_core",
                                                 "peak_trusted": True,
                                                 HAP_KEY_GFLOPS: 42666.7,
                                                 HAP_KEY_ATT: 2.3,
                                                 HAP_KEY_SOURCE: HAP_SOURCE},
                                    "binding_attainment_pct": 1.4}}
        out = diagnose_optimization(feedback)
        per_case = out["headroom"]["per_case_hap"]
        self.assertAlmostEqual(2.3, per_case["attainment_pct"])
        self.assertAlmostEqual(97.7, per_case["remaining_pct"])

    def test_the_diagnosis_without_a_ceiling_has_no_per_case_grace(self):
        feedback = {"levels": {"L2": True},
                    "performance": {"roofline": {"bound_type": "compute",
                                                 "compute_used": "fp16_tensor_core",
                                                 "peak_trusted": True},
                                    "binding_attainment_pct": 1.4}}
        out = diagnose_optimization(feedback)
        self.assertNotIn("per_case_hap", out["headroom"])


if __name__ == "__main__":
    unittest.main()
