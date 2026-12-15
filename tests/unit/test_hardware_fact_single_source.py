"""硬件事实的单一真源与对照守卫。

起因（两个真实形态，不是假想）：

1) **一份数字抄在两处，靠手抄维持一致**。同一张卡的 (FP32/TF32/FP16/BF16, 带宽) 曾同时
   写在 hardware_caps._KNOWN_HARDWARE 与 verifier._PEAK_BY_NAME 里，5 张卡 × 5 个数
   逐位相同 —— 而 hardware_caps 自己的注释写着「与 verifier._PEAK_BY_NAME["h20"] 同一口径」，
   一句**没有守卫的口头约定**。只改一处，同一台机器的 roofline 分母与 caps 带宽就悄悄
   不同源，而没有任何东西会红。现在共有的行由 hardware_caps.spec_row() 派生。
   ⚠️ 注意：这不是「合并两张表」。它们的**成员**刻意不同（见下面两组集合），因为补一条
   hardware_caps 条目要连 launch 地板 / smem / 能力位一起补齐，那是实测活，不臆造。

2) **「出处就是可信度」这套机制此前没有完备性守卫**。verifier 用 _PEAK_SOURCE 的字符串
   自己承担每行可信度（以 ⚠️ 开头 ⇒ 口径未核 ⇒ 不许拿它的达成率判停），可是「某一行
   没写出处」这件事没人管 —— 新加一行忘了写，它就会静默拿到 _PEAK_SOURCE_DEFAULT 而不
   判停，或者被当成可信行。本文件把「每行都得出处」变成机械断言。

运行: python -m pytest tests/unit/test_hardware_fact_single_source.py -q
"""
import ast
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from operator_agent.core import hardware_caps as hc
from operator_agent.decide import verifier as v
from operator_agent.core.hardware_caps import _KNOWN_HARDWARE, HardwareCaps

VERIFIER_SRC = REPO / "operator_agent" / "decide" / "verifier.py"

#: name 行里必须由 spec_row 派生的型号（两张表都有的卡）
NAME_DERIVED = ("a100", "h100", "h20", "v100", "3090")
#: cc 行里能 1:1 映射到某个型号的（cc 键 -> 型号）
CC_DERIVED = {"8.0": "a100", "9.0": "h100", "7.5": "3090", "7.0": "v100"}
#: cc 行里**没有**对应型号、只能留在 verifier 本地的（8.6 = A100 40GB/A40, 8.9 = Ada/L40S）
CC_LOCAL = {"8.6", "8.9"}
#: 只有 hardware_caps 知道的型号：都不是 NVIDIA 卡（或本就是假件），roofline 表按规格页
#: 组织，本来就不收录。加卡时这里必须一起动 —— 逼一次有意的决定。
#: 2026-11-01 加 "3080"：本仓第一条**只补了实测几何、刻意不补峰值行**的 NVIDIA 条目。
#: 理由记在 `hardware_caps` 那条注释里 —— 它的四个 fp*_tflops 与带宽留 0.0（未知），
#: 因为规格页口径的 cc 8.6 兜底行对本卡偏大 2.2–9.4 倍，实测分母走 `peak_probe`。
CAPS_ONLY = {"3080", "ascend910b", "mi250", "mock"}
#: 只有 verifier 知道的型号：hardware_caps 里没有条目。补上它们要连 launch_floor_us /
#: shared_mem_per_sm_kb / 能力位一起补齐，缺实测就是臆造（docs/research/49 §八 第 5 条）。
PEAK_ONLY = {"4090", "a5000", "a6000", "h200", "t4"}


def _spec_of(caps: HardwareCaps):
    """hardware_caps 条目 -> verifier 的 roofline 分母形状"""
    return (caps.fp32_tflops, caps.tf32_tflops, caps.fp16_tflops,
            caps.bf16_tflops, caps.global_mem_bandwidth_gbs)


def _divergences(peak, caps) -> list:
    """两张表共有的卡里，五元组不相等的那些（返回可读描述）。允许传入替身以便反向标定。"""
    out = []
    for model in sorted(set(peak) & set(caps)):
        spec = caps[model] if isinstance(caps[model], tuple) else _spec_of(caps[model])
        if peak[model] != spec:
            out.append("%s: peak=%s caps=%s" % (model, peak[model], spec))
    return out


def _table_rows(source: str, table: str) -> dict:
    """从源码里取出 table 参数指定的那个 dict 字面量的 {键: 值节点}（取不到返回 {}）"""
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, value = node.target.id, node.value
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name)):
            target, value = node.targets[0].id, node.value
        else:
            continue
        if target == table and isinstance(value, ast.Dict):
            return {k.value: val for k, val in zip(value.keys, value.values)
                    if isinstance(k, ast.Constant)}
    return {}


def _derivation_errors(source: str) -> list:
    """返回「本该派生却写了字面量」的行描述。

    判据是 **AST 形状**而不是数值相等：一字不差地抄回来也会被这里抓住 —— 数值相等
    恰恰是最难分辨的那种漂移（改一处之前，两份就是相等的）。
    """
    bad = []
    for table, expected in (("_PEAK_BY_NAME",
                             {m: m for m in NAME_DERIVED}),
                            ("_PEAK_BY_CC", dict(CC_DERIVED))):
        rows = _table_rows(source, table)
        for key, model in expected.items():
            node = rows.get(key)
            if node is None:
                bad.append("%s[%r] 不存在了（守卫要跟着更新）" % (table, key))
                continue
            is_call = (isinstance(node, ast.Call)
                       and isinstance(node.func, ast.Name)
                       and node.func.id == "spec_row"
                       and len(node.args) == 1
                       and isinstance(node.args[0], ast.Constant)
                       and node.args[0].value == model)
            if not is_call:
                bad.append("%s[%r] 没有走 spec_row(%r) —— 又抄了一份字面量"
                           % (table, key, model))
    return bad


def _missing_row_sources(caps_keys, source_keys) -> list:
    """卡表里**没写出处**的那几行 (空 = 每行都写了)。

    判据单独拎出来: 反向标定要拿**扰动过的副本**喂它, 而不能只对真表断言一遍 ——
    那样这条守卫就是永真的 (它永远绿, 因为表永远是对的)。
    """
    return sorted(set(caps_keys) - set(source_keys))


def _leftover_row_sources(caps_keys, source_keys) -> list:
    """出处表里**多出来**的行 (删了卡却忘了删出处)。"""
    return sorted(set(source_keys) - set(caps_keys))


def _unverified_disagreements(caps_source, peak_source, shared) -> list:
    """两张表对同一张卡的「未核」判断不一致的那些卡 (空 = 一致)。

    ⚠️ **缺失不等于已核**: 出处表里没有这张卡时, `.get(card, "")` 读出来是空串,
    空串不是 ⚠️ ⇒ 会被当成「核实过」。所以调用方必须先把「这张卡在两张表里都写了
    出处」钉住 (见 `test_the_two_tables_agree_on_the_shared_cards`), 这条只比判断。
    """
    out = []
    for card in sorted(shared):
        caps_unverified = caps_source.get(card, "").startswith("⚠️")
        peak_unverified = peak_source.get(card, "").startswith("⚠️")
        if caps_unverified != peak_unverified:
            out.append(card)
    return out


class TestTheNumbersHaveOneSource(unittest.TestCase):

    def test_shared_cards_agree_with_the_caps_table(self):
        self.assertEqual([], _divergences(v._PEAK_BY_NAME, _KNOWN_HARDWARE))
        self.assertEqual([], _divergences(v._PEAK_BY_CC,
                                          {k: _spec_of(_KNOWN_HARDWARE[m])
                                           for k, m in CC_DERIVED.items()}))

    def test_shared_rows_are_derived_not_copied(self):
        """数值相等不算数：必须是 spec_row 调用，抄回来同样红"""
        self.assertEqual([], _derivation_errors(VERIFIER_SRC.read_text(encoding="utf-8")))

    def test_spec_row_refuses_a_model_the_table_does_not_know(self):
        """「不知道」不许折成一个能当分母的数"""
        with self.assertRaises(KeyError):
            hc.spec_row("h200")
        with self.assertRaises(KeyError):
            hc.spec_row("no_such_card")


class TestTheCoverageAsymmetryIsPinned(unittest.TestCase):
    """成员不对称是**刻意的**；谁来加卡，就必须来这里改一行"""

    def test_caps_only_and_peak_only_sets_are_unchanged(self):
        caps_keys, peak_keys = set(_KNOWN_HARDWARE), set(v._PEAK_BY_NAME)
        self.assertEqual(CAPS_ONLY, caps_keys - peak_keys,
                         "hardware_caps 多认/少认了卡 —— 请连同本文件的清单一起改")
        self.assertEqual(PEAK_ONLY, peak_keys - caps_keys,
                         "verifier 多认/少认了卡 —— 补一条 caps 条目要实测, 别顺手编数")

    def test_local_cc_rows_are_only_the_ones_without_a_model(self):
        self.assertEqual(CC_LOCAL, set(v._PEAK_BY_CC) - set(CC_DERIVED),
                         "cc 表多出/少了没有对应型号的行 —— 守卫要跟着更新")


class TestEveryRowDeclaresItsSource(unittest.TestCase):
    """_PEAK_SOURCE 的字符串自己承担可信度（⚠️ 开头 ⇒ 口径未核 ⇒ 不许判停）,
    所以「某行没写出处」必须是机械可见的，而不是等人去发现。"""

    def test_no_peak_row_is_missing_a_source(self):
        self.assertEqual([], sorted(set(v._PEAK_BY_NAME) - set(v._PEAK_SOURCE)))
        self.assertEqual([], sorted(set(v._PEAK_BY_CC) - set(v._PEAK_CC_SOURCE)))

    def test_no_source_is_left_over_from_a_deleted_row(self):
        self.assertEqual([], sorted(set(v._PEAK_SOURCE) - set(v._PEAK_BY_NAME)))
        self.assertEqual([], sorted(set(v._PEAK_CC_SOURCE) - set(v._PEAK_BY_CC)))

    def test_the_unverified_marker_is_where_we_say_it_is(self):
        """以 ⚠️ 开头的行 = 口径未核。这份名单是「别拿它判停」的机械载体。"""
        unverified = {k for k, s in v._PEAK_SOURCE.items() if s.startswith("⚠️")}
        self.assertEqual({"3090", "4090", "a6000", "a5000", "t4"}, unverified)


class TestEveryCapsRowDeclaresItsSource(unittest.TestCase):
    """**卡表**的逐行出处 (2026-12-11 起)。

    峰值表一直有 `_PEAK_SOURCE`（每一行都要写明凭什么，不写 = 不配拿来判停），而卡表
    没有 —— 于是「这一行是规格」与「这一行是占位」的区别只活在源码注释里，机器读不到。
    上一片把卡表事实投影成生成侧的结构约束之后，这条缺口直接变成「示例配置」那一行
    会被当成**这张卡的事实**发布出去（昇腾那条路正是它）。

    这组守卫钉四件事：每一行都写了出处；没有多出来的出处；**共享卡的两张表对
    「未核」的判断一致** —— 两张表对同一张卡一个说「规格」一个说「未核」，那才是真正
    的漂移（而它们各自的数字其实同源, 由 `spec_row` 派生）；认不出的型号 ⇒ 出处未记录。
    """

    def test_no_caps_row_is_missing_a_source(self):
        self.assertEqual([], _missing_row_sources(hc._KNOWN_HARDWARE, hc._ROW_SOURCE),
                         "卡表里有行没写出处 ⇒ 它按「出处未记录」处理, 但那是默认值, 不是选择")

    def test_no_source_is_left_over_from_a_deleted_row(self):
        self.assertEqual([], _leftover_row_sources(hc._KNOWN_HARDWARE, hc._ROW_SOURCE))

    def test_the_unverified_marker_is_where_we_say_it_is(self):
        """以 ⚠️ 开头 = 这一行没有可核的出处 (未核 / 示例 / 未记录)。"""
        unverified = {k for k, s in hc._ROW_SOURCE.items() if s.startswith("⚠️")}
        self.assertEqual({"3090", "mi250", "ascend910b"}, unverified)

    def test_the_two_tables_agree_on_the_shared_cards(self):
        """共享卡: 卡表与峰值表对「未核」的判断必须一致。

        它们的**数字**同源 (峰值表由 `spec_row` 派生), 所以可信度也该同源 ——
        一个说「规格」一个说「未核」时, 至少有一处已经过期了。

        ⚠️ 共享卡名单**钉成** `NAME_DERIVED` (不是现算交集): 现算会把「有人给两张表
        加了卡却没更新这里」变成**静默**的 —— 交集照样有值, 断言照样绿。
        「这张卡在峰值表里根本没写出处」也必须红: 空串不是 ⚠️, 会被当成「已核」。
        """
        shared = list(NAME_DERIVED)
        self.assertEqual(sorted(set(hc._KNOWN_HARDWARE) & set(v._PEAK_BY_NAME)),
                         sorted(shared),
                         "两张表的共享卡变了 ⇒ 守卫要跟着更新")
        for card in shared:
            self.assertIn(card, v._PEAK_SOURCE,
                          "峰值表里没有 %r 的出处 ⇒ 「未核」判断无从谈起" % card)
            self.assertIn(card, hc._ROW_SOURCE)
        self.assertEqual([], _unverified_disagreements(hc._ROW_SOURCE, v._PEAK_SOURCE, shared))

    def test_an_unknown_card_has_no_source(self):
        """认不出的型号 ⇒ 出处**未记录** (不是「可信」, 也不是「错」)。"""
        self.assertEqual(hc._ROW_SOURCE_DEFAULT, hc.row_source("no_such_card"))
        self.assertTrue(hc.row_source("no_such_card").startswith("⚠️"))

    def test_a_row_without_a_source_falls_back_to_the_default(self):
        """新加一行忘了写出处 ⇒ 它拿到「出处未记录」, 而不是「可信」。

        这正是 `_ROW_SOURCE_DEFAULT` 存在的意义: 逼着写 —— 不写就等于承认「不知道
        凭什么」, 而默认值**说得出**这件事 (静默当成可信才是事故)。
        """
        with patch.dict(hc._ROW_SOURCE, {}, clear=True):
            self.assertEqual(hc._ROW_SOURCE_DEFAULT, hc.row_source("a100"))
            self.assertEqual(hc._ROW_SOURCE_DEFAULT, hc.row_source("ascend910b"))


class TestTheThreadBoundIsPublishedFromTheCapsTable(unittest.TestCase):
    """每 SM 的线程上界（`max_threads_per_sm`）也走**单一真源**。

    2026-12-09：这条事实原先钉在 `tests/unit/test_occupancy_instrument.py` 里 ——
    那个文件守的是**占用率量具本体**（`escalation.occupancy_bound_evidence`），随旧内层
    循环退役一并删掉了。但「这个键由 `HardwareCaps` 发布、且与 caps 表里的是同一个数」
    是**一条活事实**：它跟峰值表一样，是「不许在这里另抄一个数字」那条纪律的一部分。
    量具没了，纪律还在 —— 所以把这条单独搬到这里，而不是跟着量具一起消失。
    """

    def test_the_verifier_publishes_the_thread_bound(self):
        from operator_agent import MockGPU
        from operator_agent.decide.verifier import Verifier

        metrics = Verifier(MockGPU())._detect_theoretical_peak()
        self.assertIn("max_threads_per_sm", metrics,
                      "没有发布者 ⇒ 这个硬件事实永远拿不到")
        value = metrics["max_threads_per_sm"]
        self.assertIsInstance(value, int)
        self.assertFalse(isinstance(value, bool))
        self.assertGreaterEqual(value, 0, "0 = 不知道 (三态), 不是编造的默认值")

    def test_it_is_the_same_number_as_the_caps_field(self):
        """与 `shared_mem_per_sm_kb` 同一条真源纪律: 不许在这里另抄一个数字"""
        from operator_agent import MockGPU
        from operator_agent.core.hardware_caps import detect_hardware_caps
        from operator_agent.decide.verifier import Verifier

        v = Verifier(MockGPU())
        metrics = v._detect_theoretical_peak()
        caps = detect_hardware_caps(v.backend.get_hardware_info())
        self.assertEqual(int(caps.max_threads_per_sm or 0),
                         metrics["max_threads_per_sm"])


class TestTheGuardIsNotANoOp(unittest.TestCase):
    """反向标定：每条守卫都要能变红"""

    def test_divergence_check_catches_a_drifted_card(self):
        """改动一处而不改另一处 —— 这正是守卫要抓的形态。

        ⚠️ 这里**不许写死具体的带宽数字**。第一版写死了 4000/4100, 于是标定
        「把 caps 的 h20 带宽改成 4100」时这条反向标定**自己先红了** —— 反向标定依赖
        它本要去扰动的那份数据, 就等于没有标定。2026-10-07 由变异标定抓到并改掉。
        """
        original = _spec_of(_KNOWN_HARDWARE["h20"])
        caps = dict(_KNOWN_HARDWARE)
        caps["h20"] = original[:4] + (original[4] + 100.0,)
        divs = _divergences(v._PEAK_BY_NAME, caps)
        self.assertEqual(1, len(divs), "共有的卡里应当正好有 1 处不一致: %s" % divs)
        self.assertTrue(divs[0].startswith("h20:"), divs[0])
        self.assertIn(str(original[4] + 100.0), divs[0])

    def test_derivation_check_rejects_a_retyped_literal(self):
        """把派生改回字面量（数值一模一样）也必须红 —— 逐位相等躲得过数值比较"""
        good = VERIFIER_SRC.read_text(encoding="utf-8")
        self.assertEqual([], _derivation_errors(good))
        bad = good.replace('"h20":  spec_row("h20")',
                           '"h20":  (39.5,  74.0,  148.0, 148.0, 4000.0)')
        self.assertNotEqual(good, bad, "替换没生效 —— 反向标定要跟着更新")
        errors = _derivation_errors(bad)
        self.assertTrue(any("h20" in e and "spec_row" in e for e in errors),
                        "抄回字面量没被抓到 ⇒ 这条守卫是永真的: %s" % errors)

    def test_source_completeness_check_catches_a_missing_row_source(self):
        """模拟「新加一行忘了写出处」"""
        peak = dict(v._PEAK_BY_NAME)
        peak["brand_new_card"] = (1.0, 1.0, 1.0, 1.0, 1.0)
        self.assertEqual(["brand_new_card"],
                         sorted(set(peak) - set(v._PEAK_SOURCE)))

    def test_caps_row_source_check_catches_a_missing_source(self):
        """卡表侧的同一个形态: 新加一行忘了写出处 ⇒ 完备性检查必须抓到。"""
        caps = dict(hc._KNOWN_HARDWARE)
        caps["brand_new_card"] = HardwareCaps()
        self.assertEqual(["brand_new_card"],
                         _missing_row_sources(caps, hc._ROW_SOURCE))

    def test_caps_row_source_check_catches_a_leftover_source(self):
        """删了卡却忘了删出处 ⇒ 多出来的那行必须被抓。"""
        source = dict(hc._ROW_SOURCE)
        source["brand_new_card"] = "某处抄来的出处"
        self.assertEqual(["brand_new_card"],
                         _leftover_row_sources(hc._KNOWN_HARDWARE, source))

    def test_the_cross_table_check_catches_a_disagreement(self):
        """两张表对同一张卡的「未核」判断不一致 ⇒ 漂移, 必须红。

        真实形态: 有人给卡表那一行补了出处 (或删了), 忘了同步峰值表 —— 数字同源,
        可信度不同源, 于是「这一行能不能拿来判停」在两张表里给出相反的答案。
        """
        caps_source = dict(hc._ROW_SOURCE)
        caps_source["h20"] = "⚠️口径未核"
        self.assertEqual(["h20"],
                         _unverified_disagreements(caps_source, v._PEAK_SOURCE, NAME_DERIVED))


if __name__ == "__main__":
    unittest.main(verbosity=2)
