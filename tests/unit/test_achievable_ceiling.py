"""可达上界聚合器 (doc 51 §五 A 片) —— 分母只能从这台卡自己的读数里长出来

三条判据各自钉一条纪律, 每条都有绝对锚点 (只有差分/存在性断言时两侧可以一起漂):

1. 一个曲线点 = `gflops / arithmetic_intensity` (AI = FLOPs/Bytes ⇒ Byte/s)。锚点是
   手算得出来的 875 GFLOPS ÷ 0.875 = **1000.0 GB/s**, 不是从模块里读出来的。
2. **只有 `valid` 档能定义天花板** —— doc 50 §7.4 那批全是 `uninformative` (launch 地板
   占 70~72%), 拿它们当上限会把派发开销当成「这台卡的可达速率」。被排除的条数照样要报:
   「拒了 0 条」与「压根没被问」不许长得一样 (doc 48 的入库名单同源那条)。
3. **测不到 ≠ 0**。样本不够或格子为空时打印「测不到」, 不打印一个看着像数的 0.0。
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from operator_agent.core.achievable import (MIN_SAMPLES_FOR_PCT, Cell, Key, ai_band,
                                      attainment_in_band, band_cells, ceiling_in_band,
                                      collect, points_from_rounds, report)


def axes(**kw):
    base = {"arithmetic_intensity": 0.875, "compute_used": "fp32_cuda_core",
            "hw_compute_capability": "9.0", "peak_trusted": True}
    base.update(kw)
    return base


def rnd(gflops=875.0, validity="valid", roofline=None, kernel_type="layernorm"):
    r = {"round": 1, "gflops": gflops, "measurement_validity": validity,
         "kernel_type": kernel_type}
    if roofline is not None:
        r["roofline"] = roofline
    return r


def write_artifact(root: Path, rounds, task_kernel="layernorm"):
    d = root / task_kernel / "nvidia_gpu" / f"2026{name_suffix()}"
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps(
        {"task_id": "t", "task": {"source": {"kernel_type": task_kernel}},
         "iteration_history": list(rounds)}), encoding="utf-8")


_suffix = [0]


def name_suffix():
    _suffix[0] += 1
    return f"dir{_suffix[0]}"


class OnePointIsRateOverIntensity(unittest.TestCase):
    def test_known_answer_bandwidth_is_gflops_over_ai(self):
        pts = points_from_rounds([rnd(gflops=875.0, roofline=axes())])
        self.assertEqual(1, len(pts))
        key, bw, gf, validity = pts[0]
        self.assertAlmostEqual(1000.0, bw, places=6)   # 875 / 0.875, 手算
        self.assertEqual(875.0, gf)
        self.assertEqual("valid", validity)
        self.assertEqual(0.875, key.ai)
        self.assertEqual("cc:9.0", key.hardware,
                         "认不出型号时退回带前缀的架构号 (与型号格分开)")
        self.assertEqual("layernorm", key.kernel_type)

    def test_a_round_without_axes_is_not_a_zero_rate_point(self):
        """缺键 ≠ 零值: 没走到 L3 的轮不该产出一个速率为 0 的曲线点。"""
        self.assertEqual([], points_from_rounds([rnd(roofline=None)]))
        self.assertEqual([], points_from_rounds([rnd(roofline={})]))
        # AI 缺失/为 0 也不能产点 —— 除法分母为零时会造出一个 inf 或 0 的「上界」
        self.assertEqual([], points_from_rounds([rnd(roofline=axes(arithmetic_intensity=0))]))
        self.assertEqual([], points_from_rounds([rnd(gflops=None, roofline=axes())]))

    def test_parser_is_not_vacuous(self):
        """解析型代码要自证不空转: 一边是空, 一边必须真的认出了东西。"""
        self.assertEqual([], points_from_rounds([]))
        pts = points_from_rounds([rnd(roofline=axes()), rnd(gflops=1750.0, roofline=axes())])
        self.assertGreaterEqual(len(pts), 2)
        self.assertAlmostEqual(2000.0, pts[1][1], places=6)   # 1750 / 0.875


class ValidityGateIsNotSilent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        _suffix[0] = 0

    def test_uninformative_points_are_excluded_but_counted(self):
        write_artifact(self.root, [rnd(roofline=axes(), validity="uninformative"),
                                   rnd(roofline=axes(), validity="degraded"),
                                   rnd(roofline=axes(), validity="valid")])
        cells, stats = collect(self.root)
        cell = next(iter(cells.values()))
        self.assertEqual(1, cell.n, "只有 valid 那一条能进天花板")
        self.assertAlmostEqual(1000.0, cell.peak_bandwidth_gbs(), places=3)
        self.assertEqual({"uninformative": 1, "degraded": 1}, cell.excluded)
        self.assertEqual(2, stats["invalid_points"], "被排除的条数必须报出来")

    def test_no_trusted_sample_says_cannot_measure_not_zero(self):
        """这是这一片最重要的输出形态: doc 50 那种全 uninformative 的机时, 答案必须是「测不到」。"""
        write_artifact(self.root, [rnd(roofline=axes(), validity="uninformative")])
        cells, stats = collect(self.root)
        text = "\n".join(report(cells, stats))
        self.assertIn("测不到", text)
        self.assertNotIn("峰值有效带宽", text)
        self.assertNotIn("0.0 GB/s", text)

    def test_artifacts_without_axes_are_counted_as_missing_not_read_as_zero(self):
        write_artifact(self.root, [rnd(roofline=None), rnd(roofline=None)])
        cells, stats = collect(self.root)
        self.assertEqual(2, stats["no_axes"])
        self.assertEqual({}, cells)
        self.assertIn("一个格子都没有", "\n".join(report(cells, stats)))

    def test_small_sample_refuses_to_print_any_percentage(self):
        rounds = [rnd(gflops=875.0, roofline=axes()), rnd(gflops=900.0, roofline=axes()),
                  rnd(gflops=950.0, roofline=axes())]
        self.assertEqual(3, len(rounds))
        self.assertLess(len(rounds), MIN_SAMPLES_FOR_PCT)
        write_artifact(self.root, rounds)
        cells, stats = collect(self.root)
        text = "\n".join(report(cells, stats))
        self.assertIn(f"样本 3 < {MIN_SAMPLES_FOR_PCT}", text)
        self.assertNotIn("散布", text, "没到门槛就不许有百分数 —— 门槛本身要能被移动测出来")

    def test_report_line_carries_the_known_amplitude(self):
        """M7 第一次逃逸暴露的洞: 门槛之上的那条**数字本身**从没被断言过。

        变异「把打印的带宽写死成 0.0」在 14 条用例下全绿 —— 因为前面几条只断言了
        「散布出现/不出现」这种**形态**, 没断言**幅度**。这正 trap #1 的同族:
        量具能看见格子存在, 却看不见格子里的数是错的。
        """
        rounds = [rnd(gflops=g, roofline=axes()) for g in (875.0, 900.0, 950.0, 1000.0)]
        write_artifact(self.root, rounds)
        cells, stats = collect(self.root)
        text = "\n".join(report(cells, stats))
        # 1000 GFLOPS / 0.875 = 1142.857 GB/s —— 峰值取四条里最大的那条
        self.assertIn("1142.9 GB/s", text)
        self.assertIn("n=4", text)

    def test_crossing_the_threshold_unlocks_the_spread(self):
        """门槛的反向对照: 加一条样本, 百分数就该出现。少了这条, 门槛写死成 0 也没人会发现。"""
        rounds = [rnd(gflops=g, roofline=axes()) for g in (875.0, 900.0, 950.0, 1000.0)]
        write_artifact(self.root, rounds)
        cells, stats = collect(self.root)
        text = "\n".join(report(cells, stats))
        self.assertIn("散布", text)
        self.assertNotIn("拒绝打印", text)
        self.assertEqual(1, len(cells))


class TheL2BandIsHonestAboutWhatIsMissing(unittest.TestCase):
    def test_today_the_band_is_unknown_because_the_axes_lack_bytes(self):
        """如实标注: 现有 `roofline` 块里没有 `bytes_transferred` / `l2_cache_size_kb`。

        这条用例现在绿是**因为**它承认缺; 一旦 verifier 加上那两个键, 下一条用例会自动接管。
        """
        pts = points_from_rounds([rnd(roofline=axes())])
        self.assertEqual("unknown", pts[0][0].l2_band)

    def test_new_keys_flow_from_persistence_without_touching_the_aggregator(self):
        """不挑键那条决定的**回报** (doc 48 白名单的反面)。

        `_round_axes()` 整块复制 `roofline_analysis`, 所以提供方将来在同一个块里加
        `bytes_transferred` / `l2_cache_size_kb`, 这里就立刻能分档 —— 不需要再动落盘层。
        """
        fits = points_from_rounds([rnd(roofline=axes(bytes_transferred=1024,
                                                    l2_cache_size_kb=61440))])[0][0]
        exceeds = points_from_rounds([rnd(roofline=axes(bytes_transferred=61440 * 1024 * 3,
                                                        l2_cache_size_kb=61440))])[0][0]
        self.assertEqual("fits_l2", fits.l2_band)
        self.assertEqual("exceeds_l2", exceeds.l2_band)

    def test_missing_one_side_is_not_guessed_as_fits(self):
        from operator_agent.core.achievable import _l2_band
        self.assertEqual("unknown", _l2_band(None, 61440))
        self.assertEqual("unknown", _l2_band(1024, None))
        self.assertEqual("unknown", _l2_band(0, 0), "0 不是读数, 不许据此定档")


class TheCurveIsIndexedByCardModelAndL2Band(unittest.TestCase):
    """曲线的硬件键是**设备型号**, 上界按 **L2 档位**查 (评审 P2)。

    两处都是「合并了不该合并的东西」:

    * 硬件键取 compute capability ⇒ H20 与 H100 同为 9.0, 两张卡的读数落进同一个
      格子, 分母**串卡** —— 而失效方式是**静默**的: 报出来的仍是「一个上界」, 只是
      它不属于这台卡;
    * 上界把 `fits_l2` 与 `exceeds_l2` 合并 ⇒ 每档都不够样本、合并后却够 ——
      门槛被合并绕过, 而被合并出来的那个上界**两边都不代表**。
    """

    def test_two_cards_with_the_same_capability_are_two_cells(self):
        h20 = points_from_rounds([rnd(roofline=axes(hw_name="H20"))])[0][0]
        h100 = points_from_rounds([rnd(roofline=axes(hw_name="H100"))])[0][0]
        self.assertNotEqual(h20.hardware, h100.hardware,
                            "同为 9.0 的两张卡不许落进同一个格子")
        self.assertEqual("h20", h20.hardware)
        self.assertEqual("h100", h100.hardware)

    def test_a_record_without_a_model_keeps_its_own_cell(self):
        """认不出型号 (老记录只有架构号) ⇒ 单独成格, 不与任何型号混。"""
        old = points_from_rounds([rnd(roofline=axes())])[0][0]
        named = points_from_rounds([rnd(roofline=axes(hw_name="H20"))])[0][0]
        self.assertEqual("cc:9.0", old.hardware)
        self.assertNotEqual(old.hardware, named.hardware)

    def _banded(self, band):
        cells = {}
        for ai, gflops in ((0.5, 1000.0), (0.6, 1100.0)):
            key = Key("h20", "fp32", "layernorm", ai, band)
            cells[key] = Cell(key=key, bandwidth_gbs=[gflops])
        return cells

    def test_two_bands_do_not_pool_into_one_ceiling(self):
        """每档各两个点 ⇒ 每档都不够样本; 合并后够 —— 那正是被合并绕过的那道门。"""
        cells = {}
        cells.update(self._banded("fits_l2"))
        cells.update(self._banded("exceeds_l2"))
        for band in ("fits_l2", "exceeds_l2"):
            out = ceiling_in_band(cells, hardware="h20", precision="fp32",
                                  kernel_type="layernorm", ai=0.875, l2_band=band)
            self.assertEqual("insufficient", out["status"], band)
            self.assertIsNone(out["ceiling_gbs"], band)
            self.assertEqual(2, out["n"], band)

    def test_a_known_but_unlisted_card_keeps_its_own_cell(self):
        """有名字但卡表**不认**的型号 ⇒ 保留它自己的身份, 不塞进 `cc:` 桶。

        之前: H200 / GH200 / 空名三份回执都落进 `cc:9.0` —— 那是三个**不同**的设备,
        却被并成了一个实测上界 (评审 P3)。
        """
        from operator_agent.core.achievable import _model_of
        h200 = _model_of("NVIDIA H200", "9.0")
        gh200 = _model_of("NVIDIA GH200", "9.0")
        self.assertNotEqual(h200, gh200, "两个型号不许落进同一格")
        self.assertNotEqual(h200, "cc:9.0")
        self.assertNotEqual(gh200, "cc:9.0")
        self.assertEqual("cc:9.0", _model_of("", "9.0"),
                         "连名字都没有才退回架构号桶")

    def test_an_unlisted_name_never_borrows_another_device_s_cell(self):
        """第二档 (保留规范化名) 只许并**同一台卡**的两种写法, 不许并别的卡。

        为什么单列一条: 第二档的取值是「规范化后的名字」, 而卡表里的规范键也是
        一串小写字母数字 —— 两者撞上时, 撞的必须是**同一台卡** (例: "Ascend 910B"
        与 "Ascend910B" 是同一台), 这才是对的; 撞上**别的**卡才是错 (那就把两台
        设备并成了一个实测上界)。

        另外: 卡表**不认**的型号写成两种拼法 ("H200" / "NVIDIA H200") 时会落进
        **两格**。这是**保守**的方向 (分母变小 ⇒ 上界不会虚高), 不是并错;
        卡表里没有 H200 这一行, 就没有厂商信息可用来安全地合并 ⇒ 宁可分开。
        """
        from operator_agent.core.achievable import _model_of
        from operator_agent.core.hardware_caps import canonical_hardware_key
        # 同一台卡的两种写法 ⇒ 同一格 ("Ascend 910B" 卡表认不出, 但它规范化出来
        # 就是 ascend910b —— 那是**同一台卡**的规范键, 并进去是对的)
        self.assertEqual("ascend910b", _model_of("Ascend 910B", "9.0"))
        self.assertEqual(_model_of("Ascend910B", "9.0"),
                         _model_of("Ascend 910B", "9.0"),
                         "同一台卡的两种写法必须落进同一格")
        # 卡表**不认**的型号 ⇒ 自己一格, 且不许撞上**别的**卡的规范键
        listed = {canonical_hardware_key(name) for name in
                  ("NVIDIA H20", "NVIDIA A100", "Ascend910B",
                   "NVIDIA GeForce RTX 3080")}
        for name in ("H200", "NVIDIA H200", "GH200", "RTX 4090"):
            cell = _model_of(name, "9.0")
            self.assertNotIn(cell, listed,
                             "%s 不许落进别的卡的格 (%s)" % (name, cell))
            self.assertNotEqual("cc:9.0", cell, "%s 不许掉进架构号桶" % name)
        # 卡表不认的型号写成两种拼法 ⇒ 落进两格 (保守方向: 分母变小, 上界不虚高)
        self.assertNotEqual(_model_of("H200", "9.0"), _model_of("NVIDIA H200", "9.0"),
                            "卡表不认 ⇒ 两种拼法各留各的格 (保守方向)")

    def test_the_l2_band_is_a_required_argument(self):
        """必填: 忘了给档位就该**报错**, 而不是默默按「合并两档」算出一个上界。"""
        cells = dict(self._banded("fits_l2"))
        with self.assertRaises(TypeError):
            ceiling_in_band(cells, hardware="h20", precision="fp32",
                            kernel_type="layernorm", ai=0.875)
        with self.assertRaises(TypeError):
            attainment_in_band(cells, hardware="h20", precision="fp32",
                               kernel_type="layernorm", ai=0.875,
                               actual_bandwidth_gbs=900.0)


class CellArithmeticIsThreeValued(unittest.TestCase):
    def test_spread_is_none_not_zero_when_there_is_one_sample(self):
        c = Cell(key=Key("cc:9.0", "fp32", "layernorm", 0.875, "unknown"), bandwidth_gbs=[1000.0])
        self.assertIsNone(c.spread_pct())
        self.assertEqual(1000.0, c.peak_bandwidth_gbs())

    def test_spread_of_known_amplitude(self):
        c = Cell(key=Key("cc:9.0", "fp32", "layernorm", 0.875, "unknown"),
                 bandwidth_gbs=[1000.0, 1000.0, 1000.0, 1200.0])
        # 中位取排序后的中间位 (第 3 个) = 1000; (1200-1000)/1000 = 20%
        self.assertAlmostEqual(20.0, c.spread_pct(), places=6)

    def test_unreadable_result_json_is_counted_not_silently_skipped(self):
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        self.addCleanup(tmp.cleanup)
        d = root / "layernorm" / "nvidia_gpu" / "x"
        d.mkdir(parents=True)
        (d / "result.json").write_text("{这不是 JSON", encoding="utf-8")
        cells, stats = collect(root)
        self.assertEqual(1, stats["unreadable_files"])
        self.assertEqual(0, stats["result_files"])
        self.assertIn("读不动的文件 1", "\n".join(report(cells, stats)))


class TheBandReadIsHonestAboutSamples(unittest.TestCase):
    """按数量级读这台卡实测到的可达速率 —— 新形状也要有分母可问。

    逐位格子只对「逐位相同的形状」成立, 新形状的格子里永远是 n=0 —— 那正是
    「可达上界是按 shape 索引的曲线」这条曲线当年只能停在报告里的原因。幂次带把
    「一个形状一个格子」并成「一个数量级一个格子」, 于是样本能攒够, 门能开。
    """

    def _cell(self, ai, gflops, kernel_type="layernorm", hardware="cc:9.0",
              precision="fp32", l2_band="unknown"):
        key = Key(hardware, precision, kernel_type, ai, l2_band)
        return key, Cell(key=key, bandwidth_gbs=[gflops])

    def test_the_band_edge_is_a_power_of_two(self):
        self.assertEqual(8.0, ai_band(10.6667))
        self.assertEqual(0.5, ai_band(0.875))
        self.assertEqual(64.0, ai_band(64.0))

    def test_a_band_edge_needs_a_real_number(self):
        for bad in (0, -1, None, True, "8"):
            self.assertIsNone(ai_band(bad), bad)

    def test_a_band_with_too_few_samples_refuses_to_give_a_ceiling(self):
        cells = dict([self._cell(0.875, 1000.0)])
        out = ceiling_in_band(cells, hardware="cc:9.0", precision="fp32", l2_band="unknown",
                              kernel_type="layernorm", ai=0.875)
        self.assertEqual("insufficient", out["status"])
        self.assertIsNone(out["ceiling_gbs"], "样本不够就不给上限 (doc 48)")
        self.assertEqual(1, out["n"])

    def test_four_samples_in_the_band_give_a_ceiling(self):
        # 四个 AI 落在**同一个幂次带** (0.5~1.0) 里 —— 跨带的点不进同一个格子。
        cells = dict([self._cell(0.5, 1000.0), self._cell(0.6, 1100.0),
                      self._cell(0.7, 900.0), self._cell(0.8, 1200.0)])
        out = ceiling_in_band(cells, hardware="cc:9.0", precision="fp32", l2_band="unknown",
                              kernel_type="layernorm", ai=0.875)
        self.assertEqual("measured", out["status"])
        self.assertAlmostEqual(1200.0, out["ceiling_gbs"])
        self.assertEqual(4, out["n"])

    def test_a_band_with_no_points_is_unmeasured_not_zero(self):
        cells = dict([self._cell(0.875, 1000.0)])
        out = ceiling_in_band(cells, hardware="cc:9.0", precision="fp32", l2_band="unknown",
                              kernel_type="matmul", ai=0.875)
        self.assertEqual("unmeasured", out["status"])
        self.assertIsNone(out["ceiling_gbs"])

    def test_the_band_merges_shapes_but_keeps_the_other_dimensions(self):
        """合带只换 ai 那一维: 硬件 / 精度 / 算子 / L2 档都还在原处。"""
        cells = dict([self._cell(0.875, 1000.0), self._cell(0.9, 1100.0)])
        merged = band_cells(cells)
        self.assertEqual(1, len(merged))
        key = next(iter(merged))
        self.assertEqual(0.5, key.ai)
        self.assertEqual("cc:9.0", key.hardware,
                         "认不出型号时退回带前缀的架构号 (与型号格分开)")
        self.assertEqual("fp32", key.precision)
        self.assertEqual(2, merged[key].n)

    def test_attainment_is_none_without_a_measured_ceiling(self):
        cells = dict([self._cell(0.875, 1000.0)])
        self.assertIsNone(attainment_in_band(cells, hardware="cc:9.0", precision="fp32", l2_band="unknown",
                                             kernel_type="layernorm", ai=0.875,
                                             actual_bandwidth_gbs=900.0))
        many = dict([self._cell(0.5, 1000.0), self._cell(0.6, 1100.0),
                     self._cell(0.7, 900.0), self._cell(0.8, 1200.0)])
        self.assertAlmostEqual(75.0, attainment_in_band(
            many, hardware="cc:9.0", precision="fp32", kernel_type="layernorm",
            l2_band="unknown",
            ai=0.875, actual_bandwidth_gbs=900.0))


class TheCurveHasALiveSource(unittest.TestCase):
    """曲线要有新数据, 落盘侧就得把轴带出来 —— 否则它只服务历史那批产物。"""

    def test_a_verified_round_puts_the_axes_into_the_result_file(self):
        import shutil
        import tempfile
        from operator_agent.app import hitl_tools as ht
        tmp = Path(tempfile.mkdtemp(prefix="achievable-source-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        run = tmp / "run"
        ht.prepare({"operator": "matmul", "precision": "fp32",
                    "request": "把 64x64x64 的 fp32 矩阵乘法写成算子",
                    "shapes": [[64, 64, 64]], "min_speedup": 0.1},
                   run, host_budget=dict(max_verifications=60, wall_clock_s=60))
        ht.verify(run, "def kernel(A, B):\n    return A @ B\n")
        cells, stats = collect(run)
        self.assertGreater(stats["rounds"], 0, "结果文件里得有轮次")
        self.assertEqual({"valid": 1}, stats["by_validity"],
                         "valid 档的读数要进曲线的点 (被档位门挡掉的另算)")
        self.assertEqual(1, sum(c.n for c in cells.values()),
                         "新写者喂出来的读数要真的成为曲线上的一个点")
        # 轴与档位必须随轮次落盘: 没有它们, 聚合器读到的只是「一个没有轴的轮次」。
        rounds = []
        for path in sorted(run.glob("verify-*/result.json")):
            rounds.extend(json.loads(path.read_text(encoding="utf-8"))
                          .get("iteration_history") or [])
        self.assertTrue(rounds, "结果文件里必须有 iteration_history")
        axes = [r.get("roofline") for r in rounds if r.get("roofline")]
        self.assertTrue(axes, "轮次必须带着 roofline 轴 (整块)")
        self.assertIn("arithmetic_intensity", axes[0])
        self.assertIn("bytes_transferred", axes[0])
        self.assertIn("l2_cache_size_kb", axes[0])
        self.assertTrue(any(r.get("measurement_validity") for r in rounds),
                        "轮次必须带着读数档位 (只有 valid 档有资格定义天花板)")
        self.assertTrue(any(r.get("input_shapes") for r in rounds),
                        "轮次必须带着输入形状身份")

    def test_every_shape_gets_its_own_point_on_the_curve(self):
        """「可达上界按形状索引」这条曲线, 每个形状都要有**自己的**那一个点。

        只收主 case 的话, 曲线只长一个形状 —— 那正是 doc 42 说它「按 shape 索引」
        却长不出来的原因。逐 case 的账本里本来就有每个形状各自的读数, 落盘侧要把它
        带出来。
        """
        import shutil
        import tempfile
        from operator_agent.app import hitl_tools as ht
        tmp = Path(tempfile.mkdtemp(prefix="achievable-shapes-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        run = tmp / "run"
        ht.prepare({"operator": "matmul", "precision": "fp32",
                    "request": "把两个形状的 fp32 矩阵乘法写成算子",
                    "shapes": [[64, 64, 64], [32, 32, 32]], "min_speedup": 0.1},
                   run, host_budget=dict(max_verifications=60, wall_clock_s=60))
        ht.verify(run, "def kernel(A, B):\n    return A @ B\n")
        cells, stats = collect(run)
        # 两个形状 ⇒ 两个格子 (算术强度按形状不同), 每个格子各一个点。
        self.assertEqual(2, len(cells), "每个形状各一个格子")
        self.assertTrue(all(c.n == 1 for c in cells.values()),
                        "每个格子各一个点: 重复计数会把「样本够不够」那道门提前打开")
        self.assertEqual(2, sum(c.n for c in cells.values()))
        self.assertEqual({"valid": 2}, stats["by_validity"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
