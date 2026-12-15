"""目标硬件的**结构约束**要看得见 (生成侧), 而且生成侧与检查侧用**同一个数**。

起因 (不是假想): `prompts/designer_sketch.md` 一直在问「每 SM 的共享内存多少」「每 SM
最大线程数」「最大 blocks per SM」, 而**上下文里从来没有这些数** —— 生成侧只知道目标卡
的**名字**。检查侧 (`decide/resource_check`) 却拿同一个 smem 上界去拒一个放不下的核:
于是「生成侧看不见、检查侧看得见」, 失败发生在**最贵**的地方 (一次真机编译)。

本文件钉四件事:

1. 清单里**有**模板要的那些数 (键名与占位符同名 —— 两份词表就是各说各话的开始);
2. smem 上界与检查侧**逐字同一个数** (`decide.resource_check.smem_limit_bytes`),
   不是第二份实现;
3. 认不出的键**缺席** (缺证据 ≠ 0: 0 会被读成「一点都放不下」);
4. 清单落进**上下文**与**回执** —— 前者让宿主填得出来, 后者让事后的人说得出
   「这个核当时是在什么约束下写的」。

运行: python3 -m pytest tests/unit/test_structural_constraints.py -q
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from operator_agent.app import hitl_tools as ht
from operator_agent.core.hardware_caps import get_caps_for_target, row_source
from operator_agent.core.schemas import TargetSpec
from operator_agent.decide.resource_check import smem_limit_bytes
from operator_agent.generate.host_context import build_host_context
from operator_agent.generate.structural_constraints import (CONSTRAINT_KEYS,
                                                            structural_constraints)
from operator_agent.core.contract import freeze_from_task

REPO = Path(__file__).resolve().parents[2]
DESIGNER_TEMPLATE = REPO / "operator_agent" / "prompts" / "designer_sketch.md"

#: 模板向**硬件事实**要的那些占位符 (其余的与硬件无关: 复杂度 / rag 上下文 / 技能)。
HARDWARE_PLACEHOLDERS = ("shared_mem_kb", "max_threads_per_sm", "max_blocks_per_sm",
                          "warp_size")

CODE = "def kernel(A, B):\n    return A @ B\n"


def _target(hardware="h20", dsl="triton", **kw):
    # `vector_width` 的单位是**位** (128 位 = 16 字节 = float4), 与卡表的
    # `vector_width_bytes` 不同 —— 换算在生产侧做, 这里照声明的写法给。
    return TargetSpec(hardware=hardware, dsl=dsl, compute_units=78, warp_size=32,
                       vector_width=128, **kw)


def _provenance_problems(source: str, card: str, provenance: str) -> list:
    """清单的出处标注与「这一层是不是核实过的卡表行」不一致的那些问题。

    判据单独拎出来: 反向标定要拿**扰动过的副本**喂它。
    """
    out = []
    if source == "declared_profile":
        # 卡表里没有这张卡 ⇒ 那两个数没有任何硬件出处 ⇒ 必须标成未核。
        if not provenance.startswith("⚠"):
            out.append("声明档没有标成未核 ⇒ 它会被当成核实过的卡")
    else:
        # 卡表行: 出处**逐字**就是那一行的出处 (标记由它决定, 不另算)。
        if provenance != row_source(card):
            out.append("卡表行的出处不是命中的那一行的出处")
    return out


class TestTheManifestCarriesWhatTheTemplateAsksFor(unittest.TestCase):
    """清单里的键名与模板占位符同名 —— 否则宿主填不上。"""

    def test_every_hardware_placeholder_the_template_asks_for_is_in_the_manifest(self):
        template = DESIGNER_TEMPLATE.read_text(encoding="utf-8")
        for name in HARDWARE_PLACEHOLDERS:
            self.assertIn("{{%s}}" % name, template,
                          "模板不再要这个数了 ⇒ 守卫要跟着更新")
            manifest = structural_constraints(_target())
            self.assertIn(name, manifest["values"], name)

    def test_the_manifest_does_not_invent_the_reserved_shared_memory(self):
        """`{{usable_shared_mem_kb}}` (扣除系统预留) **没有**仓库口径 ⇒ 不编。

        编一个预留数会让宿主拿它算 tile, 而那个数与检查侧无关 ⇒ 又是一份会漂的副本。
        清单给的是**上界** (检查侧同一个), 预留归宿主自己决定。"""
        template = DESIGNER_TEMPLATE.read_text(encoding="utf-8")
        self.assertIn("{{usable_shared_mem_kb}}", template,
                      "模板还在要它 ⇒ 说明这个缺口仍然存在")
        manifest = structural_constraints(_target())
        self.assertNotIn("usable_shared_mem_kb", manifest["values"])
        self.assertNotIn("usable_shared_mem_kb", CONSTRAINT_KEYS)


class TestTheTwoSidesUseOneNumber(unittest.TestCase):
    """生成侧与检查侧对 smem 上界必须**逐字同一个数**。"""

    def test_the_budget_is_the_number_the_checker_applies(self):
        caps = get_caps_for_target("h20")
        manifest = structural_constraints(_target())
        self.assertEqual(smem_limit_bytes(caps),
                         manifest["values"]["smem_budget_bytes"],
                         "生成侧与检查侧各算一遍 ⇒ 两边迟早不一样")

    def test_the_kilobyte_form_is_the_same_fact(self):
        caps = get_caps_for_target("h20")
        manifest = structural_constraints(_target())
        self.assertEqual(caps.shared_mem_per_sm_kb,
                         manifest["values"]["shared_mem_kb"])


class TestUnknownIsAbsentNotZero(unittest.TestCase):
    """缺证据 ≠ 0: 0 会被读成「一点都放不下」。"""

    def test_a_card_the_table_does_not_know_has_no_smem_budget(self):
        manifest = structural_constraints(_target(hardware="nvidia_gpu"))
        self.assertNotIn("smem_budget_bytes", manifest["values"])
        self.assertNotIn("shared_mem_kb", manifest["values"])
        self.assertIn("smem_budget_bytes", manifest["unknown"])

    def test_an_unknown_card_falls_back_to_the_declared_profile_and_says_so(self):
        """卡表里没有 ⇒ 用任务声明的档, 并**说清**那是声明档不是核实过的卡。"""
        manifest = structural_constraints(_target(hardware="nvidia_gpu"))
        self.assertEqual("declared_profile", manifest["source"])
        self.assertEqual(32, manifest["values"]["warp_size"])
        self.assertIn("smem_budget_bytes", manifest["unknown"])

    def test_the_declared_vector_width_is_converted_from_bits_to_bytes(self):
        """声明里的 `vector_width` 是**位**, 卡表里是**字节**: 直接抄会宽 8 倍。"""
        manifest = structural_constraints(_target(hardware="nvidia_gpu"))
        self.assertEqual(16, manifest["values"]["vector_width_bytes"])

    def test_a_known_card_says_where_the_numbers_came_from(self):
        manifest = structural_constraints(_target())
        self.assertEqual("caps_table", manifest["source"])
        self.assertEqual("h20", manifest["card"])

    def test_the_measured_floor_is_absent_when_it_was_never_measured(self):
        """launch 地板是**实测**的: 没实测过 ⇒ 缺席, 不补一个默认值。"""
        manifest = structural_constraints(_target(hardware="mock_gpu"))
        self.assertNotIn("launch_floor_us", manifest["values"])
        self.assertIn("launch_floor_us", manifest["unknown"])


class TestTheManifestCarriesTheProvenance(unittest.TestCase):
    """清单里的数**凭什么** —— 「出处就是可信度」这条纪律要跟着值走。

    第三片把卡表事实投影成生成侧约束之后, 缺口暴露出来: 「示例配置」那一行
    (ascend910b) 会被当成**这张卡的事实**发布出去 —— 除非出处跟着走。
    卡表的逐行出处 (第四片) 就是为此补上的登记。
    """

    def test_a_caps_row_carries_its_own_source(self):
        manifest = structural_constraints(_target())
        self.assertEqual(row_source("h20"), manifest["provenance"])
        self.assertFalse(manifest["provenance"].startswith("⚠️"))

    def test_the_placeholder_row_is_labelled_as_such(self):
        """昇腾那一行是**示例配置**: 清单必须把它标出来, 而不是当规格发布。

        这正是本片的起因: 没有出处登记时, 这一行的几何与峰值会原样出现在生成侧
        上下文里, 读的人无从知道它不是实测出来的。
        """
        manifest = structural_constraints(_target(hardware="ascend910b"))
        self.assertEqual("caps_table", manifest["source"])
        self.assertTrue(manifest["provenance"].startswith("⚠️"),
                        "示例配置那一行没有标出来 ⇒ 它会被当成这张卡的事实")
        self.assertIn("示例", manifest["provenance"])

    def test_the_declared_profile_says_it_is_not_a_verified_card(self):
        """卡表里没有 ⇒ 声明档: 出处写「声明」, 并**标成未核**。

        不标的后果很具体: 家族名 "ascend" 的声明档说 warp=16, 而卡表里
        "ascend910b" 那行说 32 —— 两张表互相矛盾; 不标就分不清哪个是核实过的,
        而「按 ⚠️ 过滤可信度」的读法会把声明档排在示例配置那一行**之上**。
        """
        manifest = structural_constraints(_target(hardware="nvidia_gpu"))
        self.assertTrue(manifest["provenance"].startswith("⚠"),
                        "声明档没有标成未核 ⇒ 它会被当成核实过的卡")
        self.assertIn("声明", manifest["provenance"])
        self.assertNotIn("caps_table", manifest["provenance"])

    def test_the_marker_matches_whether_the_numbers_are_verified(self):
        """⚠️ 标记 = 「这个数没有可核的硬件出处」, 两档都要守住。

        卡表行: 出处**逐字**等于那一行的出处 (标记由它决定, 不另算)。
        声明档: 卡表里没有这张卡 ⇒ 那两个数当然没有硬件出处 ⇒ 必须标出来。
        """
        for hardware in ("h20", "ascend910b", "mock_gpu", "nvidia_gpu"):
            manifest = structural_constraints(_target(hardware=hardware))
            self.assertEqual([], _provenance_problems(manifest["source"],
                                                       manifest["card"],
                                                       manifest["provenance"]),
                             hardware)

    def test_the_provenance_names_the_row_that_was_matched(self):
        """出处必须跟着**命中的那一行**走 (别名也要命中同一行)。

        行键与出处键同源 (`canonical_hardware_key` 与 `get_caps_for_target` 共用
        `_match_known_key`) ⇒ 这里逐字断言, 一旦哪边各算一次就会红。
        """
        for hardware, card in (("h20", "h20"), ("nvidia h20", "h20"),
                               ("NVIDIA H20", "h20"), ("ascend910b", "ascend910b")):
            manifest = structural_constraints(_target(hardware=hardware))
            self.assertEqual(card, manifest["card"], hardware)
            self.assertEqual(row_source(card), manifest["provenance"], hardware)


class TestTheConstraintsReachTheHostAndTheReceipt(unittest.TestCase):
    """看得见 = 两处: 生成侧读得到 (上下文), 事后说得清 (回执)。"""

    def test_the_context_carries_the_target_constraints(self):
        task = ht.build_task(dict(operator="matmul", request="matmul fp32",
                                  shapes=[[64, 64, 64]], precision="fp32",
                                  dsl="triton", hardware="h20"))
        context = build_host_context(task, freeze_from_task(task))
        constraints = context["authoritative"]["hardware_constraints"]
        self.assertEqual("caps_table", constraints["source"])
        self.assertEqual(228, constraints["values"]["shared_mem_kb"])

    def test_the_receipt_records_the_constraints_in_force(self):
        """约束落在**产物** (result.json) 里, 不在工具回包里。

        回包是外层模型直接读的 (钉着 < 12 KB), 而清单是给**事后**看产物的人用的 ——
        产物里若只有源码与判决, 说不清「这个核当时是在什么约束下写的」。
        """
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(dict(operator="matmul", precision="fp32",
                        request="把 64x64x64 的 fp32 矩阵乘法写成算子",
                        shapes=[[64, 64, 64]], min_speedup=0.5),
                   run, host_budget=dict(max_verifications=60, wall_clock_s=60))
        out = ht.verify(run, CODE, stop_after="L1")
        evidence = json.loads(Path(out["evidence"]).read_text(encoding="utf-8"))
        constraints = evidence["hardware_constraints"]
        self.assertEqual("caps_table", constraints["source"])
        self.assertIn("smem_budget_bytes", constraints["values"])
        # 出处也在产物里: 事后的人要能说清「这个数当时凭什么」。
        self.assertEqual(row_source(constraints["card"]), constraints["provenance"])
        # 工具回包里**没有**它: 回包要留给模型直接读。
        self.assertNotIn("hardware_constraints", out)


class TestTheProvenanceGuardIsNotANoOp(unittest.TestCase):
    """反向标定: 这条守卫要能变红, 否则它是永真的。"""

    def test_the_declared_path_without_the_marker_is_caught(self):
        """有人把声明档的 ⚠️ 标记去掉 ⇒ 必须被抓。"""
        self.assertEqual(["声明档没有标成未核 ⇒ 它会被当成核实过的卡"],
                         _provenance_problems("declared_profile", "nvidia_gpu",
                                              "任务声明的家族档 (卡表里没有这张卡)"))

    def test_a_caps_row_carrying_another_rows_source_is_caught(self):
        """卡表行报别行的出处 ⇒ 必须被抓 (行键与出处键同源那条断言)。"""
        self.assertEqual(["卡表行的出处不是命中的那一行的出处"],
                         _provenance_problems("caps_table", "h20", row_source("a100")))


class TestTheFloorCarriesItsMeasurementBasis(unittest.TestCase):
    """launch 地板的**口径**跟着值走, 没核过的值标成**提示** (评审 P3)。

    起因是两条数放在一起比: H20 那一行发布的是 20.24 µs (**空闲 GPU / event 窗口
    口径**), 而它的逐行出处写的是 4.64 µs (**L2 冲刷口径**) —— 同一个空核, 两种
    口径差 4 倍。字段只有一个 ⇒ 读的人无从判断手上那个数是哪种。

    另一条是**继承来的默认值**: 表里没写的字段沿用 `HardwareCaps` 的保守默认值 ——
    那是本仓在认不出时采取的值, **不是**这张卡的实测。宿主拿它当硬约束就会按一个
    默认值排 tile。
    """

    def test_the_floor_says_which_measurement_it_came_from(self):
        from operator_agent.core.hardware_caps import LAUNCH_FLOOR_FLUSH, LAUNCH_FLOOR_IDLE
        h20 = structural_constraints(_target())
        self.assertEqual(LAUNCH_FLOOR_IDLE, h20["values"]["launch_floor_basis"])
        self.assertEqual(20.24, h20["values"]["launch_floor_us"])
        card3080 = structural_constraints(_target(hardware="3080"))
        self.assertEqual(LAUNCH_FLOOR_FLUSH, card3080["values"]["launch_floor_basis"])
        self.assertEqual(3.07, card3080["values"]["launch_floor_us"])

    def test_a_card_without_a_measured_floor_has_no_basis(self):
        """没实测过地板 ⇒ 口径也**缺席** (缺证据 ≠ 0: 空串会被读成「口径不明但有值」)。"""
        manifest = structural_constraints(_target(hardware="mock_gpu"))
        self.assertNotIn("launch_floor_us", manifest["values"])
        self.assertNotIn("launch_floor_basis", manifest["values"])
        self.assertIn("launch_floor_basis", manifest["unknown"])

    def test_an_inherited_default_is_marked_as_a_hint(self):
        """h20 那一行**没写** `max_blocks_per_sm` ⇒ 清单里那个数是继承来的默认值 ⇒ 提示。"""
        manifest = structural_constraints(_target())
        self.assertIn("max_blocks_per_sm", manifest["hints"])
        # 这一行**实测过**的几项不许被降级成提示
        for key in ("shared_mem_kb", "max_threads_per_sm", "warp_size",
                    "vector_width_bytes", "registers_per_thread", "l2_cache_kb"):
            self.assertNotIn(key, manifest["hints"], key)

    def test_an_unverified_row_marks_every_value_as_a_hint(self):
        """昇腾那一行是**示例配置**: 它的每个数都只是提示, 宿主可以参考, 不能当硬约束。"""
        manifest = structural_constraints(_target(hardware="ascend910b"))
        self.assertTrue(manifest["provenance"].startswith("⚠"))
        self.assertEqual(set(manifest["values"]), set(manifest["hints"]),
                         "整行未核 ⇒ 每个值都只是提示")


class TestOneCardOneSetOfNumbers(unittest.TestCase):
    """**一张物理卡不许两套数** —— 族名与型号行必须一致。

    起因: 家族档说 ascend 的 warp=16, 卡表里 ascend910b 那行说 32, 向量宽一个说
    16 字节一个说 32 字节。于是声明写 "ascend" 和写 "ascend910b" 得到**互斥**的
    约束, 而两个数**都未核** —— 宿主按哪个排 tile 都是猜, 只是猜得不一样。
    """

    def test_the_family_profile_and_the_model_row_agree(self):
        from operator_agent.core.task_declaration import hardware_profile
        family = structural_constraints(_target(hardware="ascend"))
        model = structural_constraints(_target(hardware="ascend910b"))
        self.assertEqual(family["values"]["warp_size"], model["values"]["warp_size"],
                         "同一个物理卡不许两套 warp")
        self.assertEqual(family["values"]["vector_width_bytes"],
                         model["values"]["vector_width_bytes"],
                         "同一个物理卡不许两套向量宽")
        self.assertEqual(32, hardware_profile("ascend")[1])

    def test_the_ascend_row_is_still_marked_as_unverified(self):
        """对齐**不是**核实: 那一行仍然是示例配置 ⇒ 每个值都只是提示。"""
        model = structural_constraints(_target(hardware="ascend910b"))
        self.assertTrue(model["provenance"].startswith("⚠"))
        self.assertEqual(set(model["values"]), set(model["hints"]))


class TestTheObservedModelFillsInAFamilyDeclaration(unittest.TestCase):
    """声明给**族名**时, 机器上**探测到**的型号认出该用卡表里哪一行。

    为什么: 卡表按具体型号分行 ⇒ 族名 ("nvidia_gpu") 没有对应行, 生成侧只拿到声明里
    有的那两样, smem 上界**缺席** —— 第三片 (约束前移) 的缺口在族名声明下原样还在。
    """

    def test_a_family_declaration_borrows_the_observed_row(self):
        manifest = structural_constraints(_target(hardware="nvidia_gpu"),
                                          observed_hardware="NVIDIA H20")
        self.assertEqual("caps_table", manifest["source"])
        self.assertEqual("h20", manifest["card"])
        self.assertEqual(228, manifest["values"]["shared_mem_kb"],
                         "族名声明也该看得见这台卡的 smem 上界")
        self.assertEqual("NVIDIA H20", manifest["observed_hardware"])

    def test_the_borrowed_row_carries_its_own_provenance(self):
        manifest = structural_constraints(_target(hardware="nvidia_gpu"),
                                          observed_hardware="NVIDIA H20")
        self.assertEqual(row_source("h20"), manifest["provenance"])
        self.assertIn("族名", manifest["note"])

    def test_another_vendor_is_never_borrowed(self):
        """声明 "ascend" 而机器是 H20 (拿 H20 当开发台) ⇒ H20 的数**不许**顶替昇腾。

        核是要往昇腾上跑的 —— 把开发台的约束发出去, 生成出来的核按 H20 排 tile。
        """
        manifest = structural_constraints(_target(hardware="ascend"),
                                          observed_hardware="NVIDIA H20")
        self.assertEqual("declared_profile", manifest["source"])
        self.assertNotIn("shared_mem_kb", manifest["values"])
        self.assertEqual(set(manifest["values"]), set(manifest["hints"]),
                         "声明档那一路的每个值都只是提示 (不是核实过的卡)")

    def test_a_concrete_declaration_wins_over_the_observed_machine(self):
        """观测到的那台机器可能是**开发台**, 不是目标 ⇒ 声明的具体型号优先。"""
        manifest = structural_constraints(_target(hardware="ascend910b"),
                                          observed_hardware="NVIDIA H20")
        self.assertEqual("ascend910b", manifest["card"])

    def test_without_an_observation_the_key_is_absent(self):
        """缺证据 ≠ 0: 没有观测 ⇒ `observed_hardware` **缺席**, 不是空串。"""
        manifest = structural_constraints(_target(hardware="nvidia_gpu"))
        self.assertNotIn("observed_hardware", manifest)
        self.assertEqual("declared_profile", manifest["source"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
