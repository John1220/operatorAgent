"""§17.1 实现裁决 (ImplementationDecision) —— 离线标定

设计原文（§17.1 末段）:

    'USE_CUSTOM' 要求 'ClaimLevel ≥ VALIDATED' 且所有 'required_cases' 正确;
    'USE_LIBRARY' 至少要求 'can_report'; 其余一律 'INCONCLUSIVE'。

这一格为什么要有自己的守卫: 它与「入库」是同一族的**永久后果** —— 设计把失效模式写在同一段
里（「因为一次噪声读数就建议你别上自定义核」与「因为一次噪声读数就永久拉黑一个配方」是同一
失效模式的两个方向）。所以本文件钉的不是措辞, 而是五件事:

1. **阶梯是闭的**: 旁举 4x7x3x3 组证据, 断言 'use_library' 当且仅当（'can_report' 且**确立**
   了回退越限）、'use_custom' 当且仅当三条证据全中 —— 没有第四条出路。
2. **三态不补齐**: 'required_cases_ok' / 'regression_over_limit' 的 'None'（未确立）挡住
   'use_custom', 但**不**变成 'use_library' 的依据。「没量过」不是「不好」。
3. **fail-closed**: 掩码不齐 / 等级形状读不懂 ⇒ 一档都够不上, 而且理由里说出来。
4. **有人读**: 裁决进 best-known-good（交付物第 1 件）; 缺键**不印**。
5. **推导只有一处**: 生产路径一处写入（Conductor._save_to_db）, 报告只读不算。

纯本地: 不 import measurement / 不需要 GPU / LLM。
"""

import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from operator_agent.decide.eligibility import (  # noqa: E402
    ALL_FALSE, ALL_TRUE, CLAIM_LEVELS, CLAIM_OBSERVED, CLAIM_PERSISTED,
    CLAIM_PROMOTABLE, CLAIM_PROVISIONAL, CLAIM_UNOBSERVED, CLAIM_VALIDATED,
    DEGRADED, DECISION_INCONCLUSIVE, DECISION_USE_CUSTOM, DECISION_USE_LIBRARY,
    IMPLEMENTATION_DECISIONS, DecisionRecord, at_least, implementation_decision,
    regression_over_limit, required_cases_ok,
)

_VALIDATED = object()


def _claim(level=CLAIM_VALIDATED):
    """裁决的输入是**已经算好**的那一格（阶梯本身由 tests/unit/test_claim_level.py 钉住）"""
    return {"level": level, "ceiling": CLAIM_PERSISTED, "coverage_mode": "ast",
            "reasons": []}


def _decide(eligibility=ALL_TRUE, claim=_VALIDATED, **evidence):
    return implementation_decision(
        eligibility=eligibility,
        claim_record=_claim() if claim is _VALIDATED else claim,
        **{"required_cases_ok": None, "regression_over_limit": None, **evidence})


class TestTheVocabularyIsTheDesignsThree(unittest.TestCase):

    def test_the_three_are_the_designs_three_and_in_order(self):
        self.assertEqual(["use_custom", "use_library", "inconclusive"],
                         list(IMPLEMENTATION_DECISIONS))

    def test_an_out_of_vocabulary_decision_refuses(self):
        """词表外的裁决不许被造出来（读不懂的结论既不是敢用也不是判不了）"""
        with self.assertRaises(ValueError):
            DecisionRecord(decision="maybe", claim_level="validated",
                           claim_ceiling="persisted", can_report=True,
                           required_cases_ok=True, regression_over_limit=False)


class TestTheLadderIsClosed(unittest.TestCase):
    """旁举全部组合: 只有两条路能走到 use_custom / use_library, 其余一律 inconclusive"""

    def test_the_decision_is_a_function_of_the_three_evidence(self):
        checked = {DECISION_USE_CUSTOM: 0, DECISION_USE_LIBRARY: 0,
                   DECISION_INCONCLUSIVE: 0}
        for elig, level, rco, rol in itertools.product(
                (None, ALL_FALSE, DEGRADED, ALL_TRUE), (None,) + CLAIM_LEVELS,
                (None, True, False), (None, True, False)):
            with self.subTest(elig=elig, level=level, rco=rco, rol=rol):
                d = _decide(eligibility=elig,
                            claim=None if level is None else _claim(level),
                            required_cases_ok=rco, regression_over_limit=rol)
                can_report = elig is not None and elig.can_report
                if not can_report:
                    expect = DECISION_INCONCLUSIVE
                elif rol is True:
                    expect = DECISION_USE_LIBRARY
                elif at_least(level, CLAIM_VALIDATED) and rco is True and rol is False:
                    expect = DECISION_USE_CUSTOM
                else:
                    expect = DECISION_INCONCLUSIVE
                self.assertEqual(expect, d.decision, d.reasons)
                checked[d.decision] += 1
        for decision, n in checked.items():
            self.assertGreater(n, 0, f"{decision} 在全部证据组合里一次都没被走到")


class TestGateZeroNeedsCanReport(unittest.TestCase):
    """门 0: 连「这个读数能对外报」都没确立 ⇒ 没有可裁决的对象"""

    def test_no_eligibility_is_inconclusive(self):
        d = _decide(eligibility=None, required_cases_ok=True,
                    regression_over_limit=False)
        self.assertEqual(DECISION_INCONCLUSIVE, d.decision)
        self.assertIn("没有资格位", " ".join(d.reasons))

    def test_a_closed_can_report_is_inconclusive(self):
        d = _decide(eligibility=ALL_FALSE)
        self.assertEqual(DECISION_INCONCLUSIVE, d.decision)
        self.assertIn("can_report=False", " ".join(d.reasons))

    def test_a_short_mask_is_not_filled_with_defaults(self):
        """掩码缺一位 ⇒ 按「没有资格位」处理, 不许补齐（三态纪律）"""
        d = _decide(eligibility={"can_verdict": True, "can_tune": True,
                                 "can_persist": True, "can_count_progress": True})
        self.assertEqual(DECISION_INCONCLUSIVE, d.decision)
        self.assertIn("没有资格位", " ".join(d.reasons))

    def test_a_degraded_mask_can_still_report(self):
        """DEGRADED 的 can_report 仍为 True ⇒ 门 0 放行（低资格不是这条的理由）"""
        d = _decide(eligibility=DEGRADED, required_cases_ok=True,
                    regression_over_limit=False)
        self.assertNotIn("门 0", " ".join(d.reasons))


class TestUseCustomNeedsAllThree(unittest.TestCase):
    """门 1: 声明等级 >= validated 且 required_cases 全对 且 没有回退越限"""

    def test_the_happy_path(self):
        d = _decide(required_cases_ok=True, regression_over_limit=False)
        self.assertEqual(DECISION_USE_CUSTOM, d.decision)
        self.assertIn("三条证据全中", " ".join(d.reasons))
        self.assertEqual(
            {"decision": "use_custom", "claim_level": "validated",
             "claim_ceiling": "persisted", "can_report": True,
             "required_cases_ok": True, "regression_over_limit": False},
            {k: v for k, v in d.as_dict().items() if k != "reasons"})

    def test_promotable_and_persisted_are_also_enough(self):
        for level in (CLAIM_PROMOTABLE, CLAIM_PERSISTED):
            d = _decide(claim=_claim(level), required_cases_ok=True,
                        regression_over_limit=False)
            self.assertEqual(DECISION_USE_CUSTOM, d.decision, level)

    def test_a_lower_level_blocks_it(self):
        for level in (CLAIM_UNOBSERVED, CLAIM_OBSERVED, CLAIM_PROVISIONAL):
            d = _decide(claim=_claim(level), required_cases_ok=True,
                        regression_over_limit=False)
            self.assertNotEqual(DECISION_USE_CUSTOM, d.decision, level)
            self.assertIn("声明等级", " ".join(d.reasons), level)

    def test_an_unestablished_required_cases_blocks_it(self):
        d = _decide(required_cases_ok=None, regression_over_limit=False)
        self.assertNotEqual(DECISION_USE_CUSTOM, d.decision)
        self.assertIn("未确立", " ".join(d.reasons))

    def test_a_wrong_required_case_blocks_it(self):
        d = _decide(required_cases_ok=False, regression_over_limit=False)
        self.assertNotEqual(DECISION_USE_CUSTOM, d.decision)
        self.assertIn("有必判 case 不正确", " ".join(d.reasons))

    def test_an_unestablished_regression_blocks_it(self):
        d = _decide(required_cases_ok=True, regression_over_limit=None)
        self.assertNotEqual(DECISION_USE_CUSTOM, d.decision)
        self.assertIn("回退越限不是「没有」", " ".join(d.reasons))
        # 「缺的是哪一件证据、为什么缺」由**逐 run 的证据说明**说（生产路径传的就是它）
        # —— 裁决本身只说「未确立」, 来源只有一个地方讲（单一真源, 见 I92）。
        _v, why = regression_over_limit((), {})
        d2 = _decide(required_cases_ok=True, regression_over_limit=None,
                     evidence_notes=why)
        self.assertIn("max_regression", " ".join(d2.reasons))
        self.assertLess(" ".join(d2.reasons).index("max_regression"),
                        " ".join(d2.reasons).index("门 3"),
                        "证据说明排在理由最前面")
    def test_a_measured_regression_recommends_the_library(self):
        """门 2: §6.2 条款 3「回退越限 ⇒ 候选不得晋级」—— 设计点名的那条用库理由"""
        d = _decide(required_cases_ok=True, regression_over_limit=True)
        self.assertEqual(DECISION_USE_LIBRARY, d.decision)
        self.assertIn("不得晋级", " ".join(d.reasons))

    def test_a_regression_recommends_the_library_even_with_a_low_level(self):
        d = _decide(claim=_claim(CLAIM_PROVISIONAL), regression_over_limit=True)
        self.assertEqual(DECISION_USE_LIBRARY, d.decision)


class TestTheFallbackIsNotASilentLibraryRecommendation(unittest.TestCase):
    """门 3: 没有一条证据被确立 ⇒ inconclusive（**不**是「建议用库」）"""

    def test_missing_evidence_is_not_a_library_recommendation(self):
        d = _decide()
        self.assertEqual(DECISION_INCONCLUSIVE, d.decision)
        reasons = " ".join(d.reasons)
        self.assertIn("required_cases", reasons)
        self.assertIn("回退越限", reasons)
        self.assertIn("没有「建议用库」的依据", reasons)

    def test_every_blocker_gets_its_own_reason(self):
        d = _decide(claim=_claim(CLAIM_OBSERVED), required_cases_ok=False,
                    regression_over_limit=None)
        reasons = " ".join(d.reasons)
        for piece in ("声明等级 observed < validated", "有必判 case 不正确",
                      "未确立（逐 run 的原因见「证据说明」）"):
            self.assertIn(piece, reasons, piece)

    def test_a_wrong_required_case_is_not_a_library_recommendation(self):
        """读法登记（CHECKLOG I91）: 设计给 USE_LIBRARY 的三条理由都预设自定义实现正确"""
        d = _decide(required_cases_ok=False, regression_over_limit=False)
        self.assertEqual(DECISION_INCONCLUSIVE, d.decision)


class TestTheShapesThatCannotBeReadAreFailClosed(unittest.TestCase):

    def test_a_missing_or_unreadable_record_is_not_custom(self):
        for bad in (None, {}, "validated", 3, []):
            d = _decide(claim=bad, required_cases_ok=True,
                        regression_over_limit=False)
            self.assertNotEqual(DECISION_USE_CUSTOM, d.decision, bad)
            self.assertIn("缺失", " ".join(d.reasons), bad)

    def test_a_missing_record_is_different_from_a_low_level(self):
        """「没有 §4.4 的记录」与「等级很低」都要落 inconclusive, 但理由必须分得开"""
        missing = " ".join(_decide(claim=None, required_cases_ok=True,
                                   regression_over_limit=False).reasons)
        low = " ".join(_decide(claim=_claim(CLAIM_OBSERVED),
                               required_cases_ok=True,
                               regression_over_limit=False).reasons)
        self.assertIn("缺失", missing)
        self.assertNotIn("缺失", low)
        self.assertIn("observed < validated", low)

    def test_the_record_carries_the_evidence_shape(self):
        """产物里三态原样记（None 不许被写成 False —— 那会让「没量过」读成「量过、没有」）"""
        d = _decide().as_dict()
        self.assertIsNone(d["required_cases_ok"])
        self.assertIsNone(d["regression_over_limit"])
        self.assertIs(d["can_report"], True)
        self.assertIsInstance(d["reasons"], list)


class TestTheReportPrintsIt(unittest.TestCase):
    """裁决必须有人读: 进 best-known-good（交付物第 1 件）"""

    def _artifact(self, **metrics):
        from operator_agent.core.schemas import KernelArtifact
        m = {"measurement_validity": "valid", "gflops": 1.0}
        m.update(metrics)
        return KernelArtifact(kernel_id="kw", task_id="t", code="# x",
                              language="triton", benchmark_data=m)

    def test_the_decision_and_its_reasons_are_printed(self):
        from operator_agent.core.report import build_report
        text = build_report(artifact=self._artifact(
            implementation_decision=_decide().as_dict()))
        self.assertIn("实现裁决 (§17.1)", text)
        self.assertIn("inconclusive", text)
        self.assertIn("门 3", text)
        self.assertLess(text.index("## 1. best-known-good"), text.index("实现裁决"))
        self.assertLess(text.index("实现裁决"), text.index("## 2."))

    def test_a_use_custom_decision_is_printed_too(self):
        from operator_agent.core.report import build_report
        text = build_report(artifact=self._artifact(
            implementation_decision=_decide(required_cases_ok=True,
                                            regression_over_limit=False).as_dict()))
        self.assertIn("use_custom", text)
        self.assertIn("三条证据全中", text)

    def test_a_missing_key_means_no_line(self):
        """缺键不许印一个默认裁决（那会让「没算」读成「算出来是它」）"""
        from operator_agent.core.report import build_report
        self.assertNotIn("实现裁决", build_report(artifact=self._artifact()))

    def test_a_malformed_record_prints_nothing(self):
        from operator_agent.core.report import build_report
        text = build_report(artifact=self._artifact(
            implementation_decision={"reasons": ["x"]}))
        self.assertNotIn("实现裁决", text)


class TestTheOnlyProducer(unittest.TestCase):
    """结构: 推导一处、写入一处、报告只读; 且生产路径不许替两条证据编默认值

    2026-12-08：旧内层循环退役 —— **生产写入点没了**。原来这一族钉的是
    「`app/conductor.py` 是唯一的写入点，且它写的是入库之后的终态等级」。那个写入点
    随旧内层循环一起没了，于是：

      · `decide/eligibility.py` 里的推导函数**还在**（它是判据层的东西）；
      · `core/corpus_admission.py` 里那个登记键**还在**（它按名发布 evaluator 派生字段）；
      · 但**没有人再写这一格** ⇒ 报告读到缺键 ⇒ 按「缺键 ⇒ 不印」处理
        （`core/report.py` 的 `_implementation_decision_lines`）。

    这不是「守卫变绿」，是**这一格在生产里不再被填**。覆盖缺口记在
    `docs/architecture/legacy-loop-retirement-20261208.md`（「覆盖缺口」一节）。
    本族改成钉住现状：推导只有一处、报告只读、**生产里没有写入点**。
    """

    def _src(self, name):
        return (Path(__file__).resolve().parents[2] / "operator_agent"
                / name).read_text(encoding="utf-8")

    def test_the_derivation_lives_in_exactly_one_module(self):
        self.assertEqual(1, self._src("decide/eligibility.py").count(
            "def implementation_decision("))
        self.assertEqual(0, self._src("core/report.py").count(
            "implementation_decision("), "报告只许读, 不许自己再判一次")

    def test_no_production_path_writes_the_decision_anymore(self):
        """旧内层循环退役后没有写入点 —— 若这里又出现了一个，请把本条改成守那个新落点"""
        writers = []
        for path in sorted((Path(__file__).resolve().parents[2] / "operator_agent").rglob("*.py")):
            src = path.read_text(encoding="utf-8")
            # 「写入」= 有人**调用**那个推导函数（`core/corpus_admission.py` 里那一处是
            # 把 metrics 里已有的那一格**重新发布**一遍，不是推导）。
            if "implementation_decision(" in src.replace("def implementation_decision(", ""):
                writers.append(path.relative_to(Path(__file__).resolve().parents[2]).as_posix())
        self.assertEqual([], writers,
                         f"实现裁决又有了生产写入点: {writers} —— 请把本条守卫改成守那个新落点")

    def test_the_report_does_not_invent_the_two_evidence(self):
        """调用点不许**自己写**证据值, 必须由两个纯函数推导（fail-open 的老入口）

        本片之前这两条证据恒 `None`（契约里没有那两个字段、也没有「本次评了哪条 case」的
        账），所以当时的守卫是「不许出现这两个键」。I92 起生产者是
        `eligibility.required_cases_ok` / `regression_over_limit` —— 守卫的形态跟着变成
        「不许出现**字面量**、且必须调用那两个推导」：一个 `required_cases_ok=True` 会让
        没有量具的字段自己长出结论来（正是这一片要防的那件事）。
        """
        for rel in ("decide/eligibility.py", "core/corpus_admission.py",
                    "core/report.py", "app/hitl_tools.py"):
            src = self._src(rel)
            for literal in ("required_cases_ok=True", "required_cases_ok=False",
                            "regression_over_limit=True", "regression_over_limit=False"):
                self.assertNotIn(literal, src, literal)

    def test_the_two_derivations_are_defined_once(self):
        el = self._src("decide/eligibility.py")
        self.assertEqual(1, el.count("def required_cases_ok("))
        self.assertEqual(1, el.count("def regression_over_limit("))



if __name__ == "__main__":
    unittest.main(verbosity=2)
