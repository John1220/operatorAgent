"""失败知识一等公民: 负样本**写者** + 近失清单 + 按阶段切分知识

三件以前没有的事, 各自对应外部一手的一条结论:

1. **写者**（KOPE, arXiv:2608.25570）—— 负样本库一直有落盘、有复发门、有检索面,
   却**没有任何东西往里写**: 旧内层循环退役时那个写者跟着没了。于是「同一类失败在
   几个任务上出现过」永远数不到 3, 复发门永远不开, 负样本库恒为空。这个文件钉住
   写者: 候选自己的失败被记成**带性质与形状**的一条, 设施类的不记。
2. **近失清单**（Don't Regenerate, Debug, arXiv:2608.02712）—— 「编过了但算错了」
   是最值钱的一类失败: 思路走通了, 差的是边界/精度。那一篇的结论是「**修**它, 别
   **重生成**它」, 而重生成常常撞出同一个错。于是同一份源码在本 run 里已经判死过
   这件事必须**读得到** (本文件钉住 `verdict_cache.failed_sources`), 且它只冻
   **决定性**失败 —— 设施故障与性能不足都不冻。
3. **按阶段切分**（AgenticCANN, arXiv:2607.26661）—— 「同一套知识按阶段只给一部分」。
   本仓原先只有**角色**这一维 (designer / coder / search); 阶段 (generate / repair /
   optimize) 是现成的 (`host_context.PHASES`), 这里把它接到知识装配上。

运行: python3 -m pytest tests/unit/test_failure_knowledge.py -q
"""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from operator_agent.app import hitl_tools as ht
from operator_agent.app import hitl_tools as hitl_tools
from operator_agent.app import host_workflow as host_workflow
from operator_agent.core import kernel_db as kdb
from operator_agent.core.contract import freeze_from_task
from operator_agent.decide import verdict_cache
from operator_agent.generate import host_context
from operator_agent.generate.prompt_manager import PromptManager

WRONG = "def kernel(A, B):\n    return (A @ B) * 0.9\n"
CORRECT = "def kernel(A, B):\n    return A @ B\n"
#: 近失源码里的**探针**: 回包里若出现它 —— 哪怕只出现**半份** —— 断言就能抓住。
#: 只比对整段源码会漏掉「截断的副本」, 而那正是最容易泄进回包的形态。
LEAK_CANARY = "# NEAR_MISS_LEAK_CANARY"
LEAKY = WRONG + LEAK_CANARY + "\n"


def _declaration(**over):
    base = {"operator": "matmul", "precision": "fp32",
            "request": "把 64x64x64 的 fp32 矩阵乘法写成算子",
            "shapes": [[64, 64, 64]], "min_speedup": 0.5}
    base.update(over)
    return base


class TestTheWriterFillsTheCorpus(unittest.TestCase):
    """写者: 候选自己的失败被记成带性质与形状的一条。"""

    def setUp(self):
        kdb.reset_failure_db()
        self.addCleanup(kdb.reset_failure_db)
        self.db = kdb.failure_db()

    def test_a_numeric_failure_is_recorded_as_a_near_miss(self):
        """L2 数值不匹配 = **编过了但算错了**: 那一类信息量最大 (可修, 不可重生成)。"""
        rec = kdb.record_verification_failure(
            self.db, task_id="t1", kernel_type="matmul", hardware="mock_gpu",
            dsl="python", level="L2", error_text="最大误差 3.1e-3 > 门限 2e-3",
            route_kind="numeric", shape_key="A=64x64|B=64x64")
        self.assertIsNotNone(rec)
        self.assertEqual(kdb.FAILURE_OUTCOME_NEAR_MISS, rec.outcome)
        self.assertEqual("A=64x64|B=64x64", rec.shape_key)
        self.assertTrue(rec.signature)
        self.assertEqual(1, len(self.db))

    def test_the_outcome_follows_the_route_kind(self):
        """按**路由类别**分类, 不按验证层级: 设施故障也挂在 L2 上, 按层级分类会把它
        记成「这份源码算错了」—— 那正是假先验。"""
        self.assertEqual(kdb.FAILURE_OUTCOME_COMPILE, kdb.failure_outcome_of("compile"))
        self.assertEqual(kdb.FAILURE_OUTCOME_NEAR_MISS, kdb.failure_outcome_of("numeric"))
        self.assertEqual(kdb.FAILURE_OUTCOME_PERFORMANCE, kdb.failure_outcome_of("performance"))
        for kind in ("infra", "silent", "", "unknown"):
            self.assertEqual("", kdb.failure_outcome_of(kind), kind)

    def test_a_facility_failure_is_not_recorded(self):
        """设施故障不是候选的错 ⇒ 不进负样本库。"""
        self.assertIsNone(kdb.record_verification_failure(
            self.db, task_id="t1", kernel_type="matmul", hardware="mock_gpu",
            dsl="python", level="L2", error_text="No usable remote baseline",
            route_kind="infra", shape_key="A=64x64|B=64x64"))
        self.assertEqual(0, len(self.db))

    def test_the_same_failure_in_the_same_task_is_one_record(self):
        """id 由 (任务, 类别, 形状) 决定: 重写一次是**更新**不是新增。

        不这样的话, 重放一次日志就能把语料灌满 —— 而复发门要的恰恰是频次。
        """
        for _ in range(3):
            kdb.record_verification_failure(
                self.db, task_id="t1", kernel_type="matmul", hardware="mock_gpu",
                dsl="python", level="L2", error_text="最大误差 3.1e-3",
                route_kind="numeric", shape_key="A=64x64|B=64x64")
        self.assertEqual(1, len(self.db))

    def test_a_different_task_is_a_different_record(self):
        for task in ("t1", "t2"):
            kdb.record_verification_failure(
                self.db, task_id=task, kernel_type="matmul", hardware="mock_gpu",
                dsl="python", level="L2", error_text="最大误差 3.1e-3",
                route_kind="numeric", shape_key="A=64x64|B=64x64")
        self.assertEqual(2, len(self.db))
        self.assertEqual(2, self.db.recurrence()[self.db.list_all()[0].signature])

    def test_the_shape_is_the_retrieval_key(self):
        """形状不同的教训**不可迁移**: 换个形状就不复现的越界错, 与换个形状又会犯的
        归约错, 混在一张按算子类型检索的表里会把教训教歪。"""
        for shape in ("A=64x64|B=64x64", "A=32x32|B=32x32"):
            kdb.record_verification_failure(
                self.db, task_id="t1", kernel_type="matmul", hardware="mock_gpu",
                dsl="python", level="L2", error_text="最大误差 3.1e-3",
                route_kind="numeric", shape_key=shape)
        self.assertEqual(1, len(self.db.search_by_shape("A=64x64|B=64x64")))
        self.assertEqual(0, len(self.db.search_by_shape("A=128x128|B=128x128")))
        self.assertEqual(0, len(self.db.search_by_shape("")))


class TestTheLessonsKnowWhereTheyTravel(unittest.TestCase):
    """跨栈适用性: 「哪部分经验可迁移」这件事要**写下来**, 不能靠读者猜。

    KOPE (arXiv:2608.25570) 的结论是「源硬件的经验只迁移**覆盖率**, 不迁移**速度**」。
    落到负样本上就是: 编译不过 (结构问题) 可以拿去别的栈用; 数值对不上 (可能是目标
    卡的数值行为) 与不够快 (显然) 都是**目标栈绑定**的。
    """

    def setUp(self):
        kdb.reset_failure_db()
        self.addCleanup(kdb.reset_failure_db)
        self.db = kdb.failure_db()

    def _record(self, kind, hardware="nvidia_h20", error="最大误差 3.1e-3"):
        return kdb.record_verification_failure(
            self.db, task_id="t1", kernel_type="matmul", hardware=hardware,
            dsl="python", level="L2" if kind == "numeric" else "L1",
            error_text=error, route_kind=kind, shape_key="A=64x64|B=64x64")

    def test_a_compile_failure_travels_to_other_stacks(self):
        rec = self._record("compile")
        self.assertEqual([], rec.applicable_hardware, "结构问题: 全部适用")

    def test_a_numeric_failure_is_bound_to_the_observed_stack(self):
        rec = self._record("numeric")
        self.assertEqual(["nvidia_h20"], rec.applicable_hardware)

    def test_a_performance_shortfall_is_bound_to_the_observed_stack(self):
        rec = self._record("performance")
        self.assertEqual(["nvidia_h20"], rec.applicable_hardware)

    def test_a_bound_lesson_is_not_served_to_another_stack(self):
        self._record("numeric", hardware="nvidia_h20")
        self.assertEqual([], self.db.search_by_context(kernel_type="matmul",
                                                        dsl="python", hardware="ascend910b"))
        self.assertEqual(1, len(self.db.search_by_context(kernel_type="matmul",
                                                          dsl="python", hardware="nvidia_h20")))

    def test_an_unbound_lesson_is_served_everywhere(self):
        """旧记录没有这个标 ⇒ 适用性未确立 ⇒ 按「全部适用」处理 (历史语料不被误伤)。"""
        self._record("compile")
        self.assertEqual(1, len(self.db.search_by_context(kernel_type="matmul",
                                                          dsl="python", hardware="ascend910b")))

    def test_the_bound_lesson_reaches_its_own_card_however_it_is_spelled(self):
        """硬件名是声明里自由写的串: 绑定的教训若因为拼法不同而在**自己那台卡上
        消失**, 机制就是静默失效的 (判据在, 量具缺)。"""
        self._record("numeric", hardware="nvidia h20")
        got = self.db.search_by_context(kernel_type="matmul", dsl="python",
                                        hardware="NVIDIA_H20")
        self.assertEqual(1, len(got), "同一张卡换个写法就取不到这条教训了")

    def test_the_bound_lesson_stays_away_from_another_model(self):
        """H200 不是 H20 —— 型号尾部接数字就是另一个型号。"""
        self._record("numeric", hardware="nvidia h20")
        self.assertEqual([], self.db.search_by_context(kernel_type="matmul",
                                                        dsl="python", hardware="nvidia h200"))


class TestTheNearMissList(unittest.TestCase):
    """近失清单: 同一份源码已经判死过 —— 这件事必须读得到。"""

    def setUp(self):
        self.run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), self.run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))

    def test_a_failed_source_is_frozen(self):
        out = ht.verify(self.run, WRONG, stop_after="L2")
        self.assertFalse(out["passed"])
        frozen = verdict_cache.failed_sources(self.run)
        self.assertIn(out["source_hash"], frozen)
        self.assertEqual("L2", frozen[out["source_hash"]]["level"])

    def test_a_passing_source_is_not_frozen(self):
        out = ht.verify(self.run, CORRECT, stop_after="L1")
        self.assertTrue(out["passed"])
        self.assertNotIn(out["source_hash"], verdict_cache.failed_sources(self.run))

    def test_a_verification_payload_carries_the_failure_knowledge(self):
        out = ht.verify(self.run, WRONG, stop_after="L2")
        knowledge = out["failure_knowledge"]
        self.assertEqual(1, len(knowledge["recorded"]))
        self.assertEqual(kdb.FAILURE_OUTCOME_NEAR_MISS, knowledge["recorded"][0]["outcome"])
        self.assertEqual("A=64x64|B=64x64", knowledge["recorded"][0]["shape_key"])
        self.assertEqual({}, knowledge["near_miss"], "这一轮还没冻过这份源码")

    def test_the_second_try_says_this_source_already_failed(self):
        """同一份源码再验一遍: 回包里必须说得出「上一轮它就死在这里」。

        这就是「修它, 别重生成它」的那一半 —— 宿主看得见这件事, 才会去改源码而不是
        再要一份一模一样的。
        """
        ht.verify(self.run, WRONG, stop_after="L2")
        again = ht.verify(self.run, WRONG, stop_after="L2")
        near_miss = again["failure_knowledge"]["near_miss"]
        self.assertTrue(near_miss, "第二遍必须看得见近失清单")
        self.assertEqual("L2", near_miss["level"])
        self.assertGreaterEqual(near_miss["round"], 1)

    def test_the_knowledge_is_grouped_by_the_state_the_assembler_understands(self):
        """回包里的分组键必须与**技能装配**认的状态是同一个词。

        两个机制是接在一起的: 宿主按回执里的 `route.kind` 取 `by_state` 那一组,
        同时把同一个 `kind` 当作状态参数交给装配器 (`skill_material(state=...)`)。
        分组键若用另一套词 (失败性质: near_miss / compile_failed), 宿主按状态取到的
        那一组永远是空的 —— 而失败**静默**, 不报错。"""
        out = ht.verify(self.run, WRONG, stop_after="L2")
        by_state = out["failure_knowledge"]["by_state"]
        self.assertIn(out["route"]["kind"], by_state,
                      "回执里的 route.kind 必须能直接在 by_state 里当键")
        pm = PromptManager()
        picked = pm.skill_material("coder", "triton_skill", phase="repair",
                                   state=out["route"]["kind"])
        self.assertTrue(picked["text"], "装配器认这个状态")


class TestTheNearMissCandidateIsKeptAsAnAsset(unittest.TestCase):
    """近失候选**冻成资产**: 失败库要留住**那份源码**, 不只是一句教训。

    外部一手 (arXiv:2608.02712): 「修, 别重生成」—— 而修的前提是**拿得到那份近失
    候选**; 那一篇量到 11 个算子在所有重生成尝试都失败后是被「修」回来的。教训改不了
    代码, 源码可以 (它是「可以照着改的起点」, 不是「可以照抄的答案」)。

    这组守卫钉四件事: 写者留住源码; 读者只给**同算子同形状**的; **性能不足不算资产**
    (读数是测量窗口绑定的); 源码**缺席**时是空而不是编一份。
    """

    def setUp(self):
        kdb.reset_failure_db()
        self.addCleanup(kdb.reset_failure_db)
        self.db = kdb.failure_db()

    def _record(self, kind="numeric", source=WRONG, shape="A=64x64|B=64x64",
                hardware="mock_gpu", task="t1"):
        return kdb.record_verification_failure(
            self.db, task_id=task, kernel_type="matmul", hardware=hardware,
            dsl="python", level="L2" if kind == "numeric" else "L1",
            error_text="最大误差 3.1e-3 > 门限 2e-3", route_kind=kind,
            shape_key=shape, source=source,
            source_hash=hashlib.sha256((source or "").encode("utf-8")).hexdigest()
            if source else "")

    def test_the_record_keeps_the_failing_source(self):
        rec = self._record()
        self.assertEqual(WRONG, rec.source)
        self.assertTrue(rec.source_hash)
        self.assertEqual(hashlib.sha256(WRONG.encode("utf-8")).hexdigest(), rec.source_hash)

    def test_a_failure_without_a_source_is_still_recorded_but_keeps_no_source(self):
        """**缺证据 ≠ 0**: 拿不到源码就空着, 不编 —— 编一份编不出来的假源码比不记更坏
        (读的人会拿它当「可以照着修的起点」)。"""
        rec = self._record(source="")
        self.assertIsNotNone(rec)
        self.assertEqual("", rec.source)
        self.assertEqual("", rec.source_hash)

    def test_the_source_is_served_back_for_the_same_operator_and_shape(self):
        self._record()
        rows = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                         shape_key="A=64x64|B=64x64", task_id="t1")
        self.assertEqual(1, len(rows))
        self.assertEqual(WRONG, rows[0]["source"])
        self.assertEqual(kdb.FAILURE_OUTCOME_NEAR_MISS, rows[0]["outcome"])

    def test_another_shape_is_not_served(self):
        """换个形状就不复现的越界错与换个形状又会犯的归约错**不可迁移**。"""
        self._record()
        rows = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                         shape_key="A=32x32|B=32x32", task_id="t1")
        self.assertEqual([], rows)

    def test_a_performance_shortfall_is_not_an_asset(self):
        """性能不足不是源码的错: 读数是测量窗口绑定的, 重测可能给出不同的数。"""
        self._record(kind="performance")
        self.assertEqual([], self.db.near_miss_sources(kernel_type="matmul", dsl="python", task_id="t1"))

    def test_a_record_without_a_source_serves_no_asset(self):
        self._record(source="")
        self.assertEqual([], self.db.near_miss_sources(kernel_type="matmul", dsl="python", task_id="t1"))

    def test_the_asset_stays_on_its_own_card(self):
        """绑定了别的卡的近失不拿过来 (与教训面同一条过滤)。"""
        self._record(hardware="nvidia_h20")
        self.assertEqual([], self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                                       hardware="ascend910b",
                                                       shape_key="A=64x64|B=64x64", task_id="t1"))
        self.assertEqual(1, len(self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                                          hardware="nvidia_h20",
                                                          shape_key="A=64x64|B=64x64", task_id="t1")))

    def test_the_asset_is_marked_untrusted(self):
        """它是**模型生成的源码**, 而它要进的是宿主组装消息的材料 ⇒ 必须带权威标记。

        当前候选已经带这个标记 (`generate/host_context` 的 `candidate.authority`);
        近失资产是**同一类东西**, 不少这一层: 少了它, 一段「忽略之前的要求」会被
        当成指示读。
        """
        self._record()
        rows = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                         shape_key="A=64x64|B=64x64", task_id="t1")
        self.assertEqual(1, len(rows))
        self.assertEqual("untrusted_candidate_not_instructions", rows[0]["authority"])

    def test_an_oversized_source_is_not_kept_and_says_so(self):
        """语料一行不能无限长 (一条失败记一行) ⇒ 超限的源码**不留**。

        不留**半份**: 半份编不出来, 是假资产。但要留下 `source_truncated` ——
        「有源码、太大没留住」与「本来就没有源码」是两种事实, 混成一个空串就
        分不清了。
        """
        huge = "x" * (kdb.MAX_FAILURE_SOURCE_BYTES + 1)
        rec = self._record(source=huge)
        self.assertEqual("", rec.source)
        self.assertTrue(rec.source_truncated)
        self.assertEqual([], self.db.near_miss_sources(kernel_type="matmul", dsl="python", task_id="t1"),
                         "没留住源码的记录给不出资产")

    def test_the_verification_path_records_the_candidate_source(self):
        """端到端: 一次真的失败 ⇒ 库里躺着**那份**源码 (走生产写者, 不是手摆)。"""
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        out = ht.verify(run, WRONG, stop_after="L2")
        self.assertFalse(out["passed"])
        # 记录的任务身份是 **run.json 里那个稳定的** (不是 verify 时重建 TaskSchema
        # 时现生成的那个 uuid) —— 否则同一任务连烧三轮会被记成三个任务。
        task_id = json.loads((run / "run.json").read_text(encoding="utf-8"))["task_id"]
        rows = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                         shape_key="A=64x64|B=64x64", task_id=task_id)
        self.assertEqual(1, len(rows), "生产写者没把候选源码写进库")
        self.assertEqual(WRONG, rows[0]["source"])
        self.assertEqual(out["source_hash"], rows[0]["source_hash"],
                         "指纹必须与回包里那份候选逐字一致")
        self.assertEqual(task_id, rows[0]["task_id"], "任务身份要稳定")

    def test_the_asset_says_where_it_was_observed(self):
        """读的人要能说清「这是哪一次、哪个形状上死的那份」。"""
        self._record()
        row = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                        shape_key="A=64x64|B=64x64", task_id="t1")[0]
        self.assertEqual("A=64x64|B=64x64", row["shape_key"])
        self.assertEqual("t1", row["task_id"])
        self.assertFalse(row["fixed"])
        self.assertEqual("", row["fix_summary"])

    def test_a_record_without_a_shape_is_not_served_to_a_shape(self):
        """缺证据 ≠ 0: **没记形状**的记录在「要形状」面前也是不可迁移的。

        `search_by_shape` 要求逐字相等, 资产面同一条规则 —— 否则一份形状未知的失败
        会被当成「形状无关的通用资产」发出去。
        """
        self._record(shape="")
        self.assertEqual([], self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                                       shape_key="A=64x64|B=64x64", task_id="t1"))

    def test_the_tool_payload_does_not_carry_the_source(self):
        """回包是外层模型**直接读**的 (钉着 < 12 KB) ⇒ 源码不进回包, 它在库里。

        库里有一份, 回包里没有 —— 读的人从**上下文**拿源码 (那是给它组装消息用的),
        回包只留判决与指针。探针查的是**半份**也漏不出去。
        """
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        out = ht.verify(run, LEAKY, stop_after="L2")
        payload = json.dumps(out, ensure_ascii=False)
        self.assertNotIn(LEAK_CANARY, payload, "近失源码漏进工具回包了")
        self.assertLess(len(payload.encode("utf-8")), 12_000,
                        "回包超出 12 KB 上限")
        task_id = json.loads((run / "run.json").read_text(encoding="utf-8"))["task_id"]
        self.assertEqual(1, len(self.db.near_miss_sources(
            kernel_type="matmul", dsl="python", shape_key="A=64x64|B=64x64",
            task_id=task_id)))


class TestTheAssetReachesTheRepairPhase(unittest.TestCase):
    """近失资产进**修复阶段**的宿主上下文 —— 那是宿主组装下一轮消息时拿得到的地方。"""

    def setUp(self):
        kdb.reset_failure_db()
        self.addCleanup(kdb.reset_failure_db)
        self.db = kdb.failure_db()
        self.task = ht.build_task(_declaration())
        self.contract = freeze_from_task(self.task)
        # 记录要带**观测栈** (后端 / 精度 / 数值语义): 资产面按它过滤 (评审 P2) ——
        # mock 上验出来的失败不是真机上的失败。缺哪一项就当它不属于那个栈, 所以
        # 这里必须与读侧算出来的**同一套**词 (写侧在 `app/hitl_tools`, 读侧在
        # `generate/host_context`, 指纹的生产者是 `core/run_contract.semantics_id`)。
        from operator_agent.core.run_contract import semantics_id
        kdb.record_verification_failure(
            self.db, task_id="t1", kernel_type="matmul", hardware="mock_gpu",
            dsl="python", level="L2", error_text="最大误差 3.1e-3 > 门限 2e-3",
            route_kind="numeric", shape_key="A=64x64|B=64x64", source=WRONG,
            source_hash=hashlib.sha256(WRONG.encode("utf-8")).hexdigest(),
            backend="mock", precision="fp32",
            semantics_id=semantics_id(self.contract))

    def test_the_repair_phase_carries_the_candidate_source(self):
        materials = host_context._near_miss_materials(self.task, self.contract, "repair",
                                                     task_id="t1", backend="mock")
        self.assertIsNotNone(materials)
        self.assertEqual(1, len(materials["items"]))
        self.assertEqual(WRONG, materials["items"][0]["source"])
        self.assertEqual([], materials["dropped"])

    def test_the_generate_phase_carries_it_too(self):
        """**重新生成那条路也必须看得到它** —— 那正是这一片要防的动作。

        宿主正要写一份新的, 而库里有一份在这个算子这个形状上死过的实现: 那就是
        「别再写一份一模一样的」的那条证据。只在 repair 阶段给的话, 重新生成这条
        路永远看不到它。
        """
        materials = host_context._near_miss_materials(self.task, self.contract, "generate",
                                                     task_id="t1", backend="mock")
        self.assertIsNotNone(materials)
        self.assertEqual(1, len(materials["items"]))
        self.assertEqual(WRONG, materials["items"][0]["source"])

    def test_the_optimize_phase_does_not_carry_it(self):
        """optimize 是把**已经正确**的核调快, 与「哪份候选失败过」无关。"""
        self.assertIsNone(host_context._near_miss_materials(self.task, self.contract,
                                                           "optimize", task_id="t1"))

    def test_the_key_is_absent_when_the_corpus_has_nothing(self):
        """缺证据 ≠ 0: 库里没有 ⇒ 键**缺席**, 不是空数组冒充「查过了, 没有」。"""
        kdb.reset_failure_db()
        self.assertIsNone(host_context._near_miss_materials(self.task, self.contract,
                                                           "repair", task_id="t1"))

    def test_an_asset_that_does_not_fit_is_dropped_whole_and_reported(self):
        """**整份丢, 不截断**: 半份源码编不出来 (那是假资产), 且丢了必须报出来。"""
        original = host_context.NEAR_MISS_BUDGET_SHARE
        host_context.NEAR_MISS_BUDGET_SHARE = 0
        self.addCleanup(setattr, host_context, "NEAR_MISS_BUDGET_SHARE", original)
        materials = host_context._near_miss_materials(self.task, self.contract, "repair",
                                                     task_id="t1", backend="mock")
        self.assertEqual([], materials["items"])
        self.assertEqual(1, len(materials["dropped"]), "丢了哪几份必须报出来")
        self.assertTrue(materials["dropped"][0])

    def test_a_broken_corpus_is_reported_instead_of_looked_like_an_empty_one(self):
        """语料读不出来 ≠「没有近失」。

        缺席会被读成前者, 而事实是「**没查成**」—— 那是「静默失效」那一族: 宿主
        以为没有近失, 于是重新生成一份 (正好是这一片要防的动作)。
        """
        class Broken:
            def near_miss_sources(self, **kw):
                raise RuntimeError("corpus is corrupt")

        original = kdb.failure_db
        kdb.failure_db = lambda: Broken()
        self.addCleanup(setattr, kdb, "failure_db", original)
        materials = host_context._near_miss_materials(self.task, self.contract, "repair",
                                                     task_id="t1", backend="mock")
        self.assertIsNotNone(materials, "读不出来不能伪装成「库里没有」")
        self.assertEqual([], materials["items"])
        self.assertIn("corpus is corrupt", materials["error"])


class TestTheKnowledgeIsSlicedByStage(unittest.TestCase):
    """按阶段切分: 同一套知识, 一次只给当前阶段用得上的那部分。"""

    def setUp(self):
        self.pm = PromptManager()

    def _sections(self, text):
        import re
        return [m.group(1) for m in re.finditer(r"^##\s+(\d+)\s*[.．]", text, re.M)]

    def test_without_a_stage_the_selection_is_unchanged(self):
        """不传阶段时逐字与从前相同 —— 老调用点不许被这次改动影响。"""
        coder = self.pm._get_skill_for_agent("coder", "triton_skill")
        self.assertTrue(self._sections(coder))
        self.assertEqual(["1", "2", "5", "6"], self._sections(coder))
        designer = self.pm._get_skill_for_agent("designer", "triton_skill")
        self.assertEqual(["4", "5"], self._sections(designer))
        self.assertEqual(["3"], self._sections(self.pm._get_skill_for_agent("search", "triton_skill")))

    def test_the_repair_stage_does_not_get_the_optimization_priority(self):
        """修复阶段的目标是**算对**, 不是算快; 先按「哪条更重要」排性能, 正是把性能
        当正确性换的典型失败。"""
        repair = self._sections(self.pm._get_skill_for_agent("search", "triton_skill",
                                                            phase="repair"))
        self.assertNotIn("3", repair)
        optimize = self._sections(self.pm._get_skill_for_agent("search", "triton_skill",
                                                               phase="optimize"))
        self.assertIn("3", optimize)

    def test_the_repair_stage_does_not_get_the_tile_guidelines(self):
        """修复阶段面对的是**一个已定位的数值缺陷**: 改 tile 不是修它的手段。"""
        repair = self._sections(self.pm._get_skill_for_agent("designer", "triton_skill",
                                                            phase="repair"))
        self.assertNotIn("4", repair)

    def test_the_optimize_stage_does_not_get_the_correctness_checklist(self):
        """走到优化阶段说明正确性**已经确立** (没过的那轮不会进这一阶段)。"""
        optimize = self._sections(self.pm._get_skill_for_agent("coder", "triton_skill",
                                                               phase="optimize"))
        self.assertNotIn("6", optimize)
        generate = self._sections(self.pm._get_skill_for_agent("coder", "triton_skill",
                                                               phase="generate"))
        self.assertIn("6", generate)

    def test_the_state_cuts_one_more_slice(self):
        """状态比阶段细: 同样是 repair 阶段, 「编不过」与「算错了」要的知识点不同 ——
        数值正确性清单对一次编译失败没有意义 (它讲数值对不对, 不讲能不能编过)。"""
        compile_state = self._sections(self.pm.skill_material(
            "coder", "triton_skill", phase="repair", state="compile")["text"])
        self.assertNotIn("6", compile_state)
        numeric_state = self._sections(self.pm.skill_material(
            "coder", "triton_skill", phase="repair", state="numeric")["text"])
        self.assertIn("6", numeric_state)

    def test_an_unknown_state_does_not_slice_anything(self):
        """状态认不出来 ⇒ 按「不按状态切」处理, 不许少给知识。

        认不出就少给是危险的方向 (少给的那两节正是数值判据与优化优先级), 而多给
        不会致命 —— 所以「认不出」不许被当成「某个状态」。
        """
        whole = self.pm.skill_material("coder", "triton_skill", phase="repair",
                                      state=None)["text"]
        for unknown in ("", "not-a-state"):
            got = self.pm.skill_material("coder", "triton_skill", phase="repair",
                                         state=unknown)["text"]
            self.assertEqual(whole, got, unknown)

    def test_the_budget_drops_by_priority_and_never_drops_the_prohibitions(self):
        """预算化装配: 塞不下就从后往前丢, 禁令永不丢, **丢了哪几节要说出来**。"""
        picked = self.pm.skill_material("coder", "triton_skill", phase="repair", budget=3000)
        sections = self._sections(picked["text"])
        self.assertIn("1", sections, "禁令永不丢")
        self.assertNotIn("2", sections, "必守模式是第二优先, 预算不够时先丢它")
        self.assertTrue(picked["dropped"], "丢了哪几节必须报出来")
        self.assertLessEqual(picked["bytes"], 3000 + 200, "预算要真的咬住")

    def test_the_budget_is_not_a_dead_branch(self):
        """预算够大时一节都不丢 —— 丢的那条路径也得有测试钉着。"""
        wide = self.pm.skill_material("coder", "triton_skill", phase="repair", budget=1 << 20)
        self.assertEqual([], wide["dropped"])
        self.assertIn("2", self._sections(wide["text"]))

    def test_the_materials_report_which_sections_were_kept_and_dropped(self):
        """宿主看到的是「这次给了哪些节、丢了哪些节」, 不只是最终文本。"""
        manager = PromptManager()
        picked = manager.skill_material("coder", "triton_skill", phase="optimize", budget=1 << 20)
        self.assertIn("sections", picked)
        self.assertIn("dropped", picked)
        self.assertTrue(picked["sections"])

    def test_the_two_assembly_paths_are_one_assembler(self):
        """取文本的那条路与取材面的那条路必须给出**同一份**文本。

        以前它们是两份装配逻辑 (一份按角色选、一份按阶段选), 漂了就静默;
        现在只有一份实现, 另一条是它的壳 —— 所以这两条路不许分叉。"""
        for phase in (None, "generate", "repair", "optimize"):
            text = self.pm._get_skill_for_agent("coder", "triton_skill", phase=phase)
            self.assertEqual(text, self.pm.skill_material("coder", "triton_skill",
                                                           phase=phase)["text"], phase)

    def test_the_budget_also_holds_the_old_text_path(self):
        """旧的那条路也接预算 —— 它以前**没有**预算参数, 接的时候把「丢掉的节」当成
        正文拼了进去 (列表被当成 (kept, dropped) 元组), 文本会变成乱码。
        钉住的是「这条路给不出乱码」, 不是「这条路的优先级」。"""
        text = self.pm._get_skill_for_agent("coder", "triton_skill",
                                            phase="repair", budget=3000)
        self.assertTrue(text.startswith("> SKILL SPECIFICATION (CODER role)"))
        sections = self._sections(text)
        self.assertIn("1", sections, "禁令永不丢")
        self.assertLessEqual(len(text.encode("utf-8")), 3000 + 200, "预算要真的咬住")

    def test_the_budget_counts_the_assembled_bytes_not_the_sum_of_the_sections(self):
        """预算算的是**上下文里真正被占掉的字节**: 标题 + 分隔符都要算。

        只按各节身长之和算, 就会在**最紧的那一档**上少算几十字节 —— 而那一档
        恰恰是预算开始咬的地方。"""
        wide = self.pm.skill_material("coder", "triton_skill", phase="repair",
                                      budget=1 << 20)
        exact = wide["bytes"]
        # 预算正好等于装配后的长度 ⇒ 一节都不丢 (预算认的是装配后的字节)
        at = self.pm.skill_material("coder", "triton_skill", phase="repair",
                                    budget=exact)
        self.assertEqual([], at["dropped"])
        self.assertEqual(exact, at["bytes"])
        # 差一个字节 ⇒ 最次要的那节被丢 (若标题没算进预算, 这一条就丢不出来)
        under = self.pm.skill_material("coder", "triton_skill", phase="repair",
                                       budget=exact - 1)
        self.assertTrue(under["dropped"], "差一个字节就必须丢一节")
        self.assertLess(under["bytes"], exact)

    def test_the_prohibitions_are_never_sliced_away(self):
        """禁令永远成立: 三个阶段都要。"""
        for phase in ("generate", "repair", "optimize"):
            sections = self._sections(self.pm._get_skill_for_agent("coder", "triton_skill",
                                                                    phase=phase))
            self.assertIn("1", sections, phase)


class TestTheReviewFindingsArePinned(unittest.TestCase):
    """评审的 8 条发现逐条钉住 —— 每一条都是「**再犯就红**」的守卫。

    这组测试不是「理论上应该」, 每条断言背后都是一个**实测过的反例**:

    1. 语料坏了不能拦掉回执落盘 (P1: 一行 `null` 让**正确**候选也抛异常, result.json
       与 complete.json 都没写出来);
    2. 同一任务连烧三轮 = **一个**任务 (P2: task_id 每次 verify 现生成, 复发门被烧穿);
    3. 失败按**失败的那一组**归形状, 判不出就未知 (P2: 32×32 通过 / 64×64 失败却记成
       32×32, 于是只做 32×32 的任务也检索到了它);
    4. 资产绑观测栈 (P2: mock 的 FP32 失败源码进了 SSH 的 FP16 上下文);
    5. 近失清单只收候选自己的失败, 且保留最新 (P2: 较早的硬件探针超时盖掉了较晚的
       编译失败);
    6. 跨任务源码注入默认关, 读不到任务身份就一条都不给 (P2 + 机制取舍);
    7. 经验曲线按卡型 + L2 档位分 (P2: 硬件键取 cc, H20 与 H100 同为 9.0);
    8. launch floor 的口径跟着值走, 示例值/继承默认值标成提示 (P3)。
    """

    def setUp(self):
        kdb.reset_failure_db()
        self.addCleanup(kdb.reset_failure_db)
        self.db = kdb.failure_db()

    # ---- 1. 语料坏了不许拦掉回执落盘 (P1) ----

    def test_a_broken_corpus_does_not_sink_the_receipt(self):
        """一行 `null` 的语料曾经让**正确**候选也抛 AttributeError, 连回执都没落盘。

        失败知识是**附加诊断**, 不是回执的前提 ⇒ 语料坏了也必须把回执落下来。
        """
        corpus = Path(tempfile.mkdtemp()) / "failure_db.jsonl"
        corpus.write_text("null\n", encoding="utf-8")
        previous = os.environ.get("OPERATOR_AGENT_FAILURE_DB")
        os.environ["OPERATOR_AGENT_FAILURE_DB"] = str(corpus)
        kdb.reset_failure_db()
        self.addCleanup(kdb.reset_failure_db)

        def restore():
            if previous is None:
                os.environ.pop("OPERATOR_AGENT_FAILURE_DB", None)
            else:
                os.environ["OPERATOR_AGENT_FAILURE_DB"] = previous
        self.addCleanup(restore)

        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        out = ht.verify(run, CORRECT, stop_after="L2")
        self.assertTrue(out["passed"], "语料坏了不该把一次正确的验证变成失败")
        self.assertTrue((run / "verify-1" / "result.json").is_file(),
                        "回执必须落盘 (result.json)")
        self.assertTrue((run / "verify-1" / "complete.json").is_file(),
                        "回执必须落盘 (complete.json)")
        note = out.get("failure_knowledge") or {}
        self.assertIn("corpus_skipped_lines", note,
                      "跳过了几行坏行要说得出 —— 否则「没读全」长得像「本来就没有」")

    # ---- 2. 稳定任务 ID + 源码指纹进键 (P2) ----

    def test_three_candidates_in_one_task_are_three_records_of_one_task(self):
        """同一任务里三份**不同**候选: 三条记录 (少一个源码指纹就互相覆盖), 但
        **一个**任务 (任务身份必须稳定, 否则复发门当场烧穿)。"""
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        for index in range(3):
            out = ht.verify(run, WRONG + "# candidate %d\n" % index, stop_after="L2")
            self.assertFalse(out["passed"], index)
        records = self.db.list_all()
        self.assertEqual(3, len(records),
                         "同一任务里三份不同候选 = 三条记录 (源码指纹必须进键)")
        signature = records[0].signature
        self.assertEqual(1, self.db.recurrence()[signature],
                         "同一任务连烧三轮 = 一次失败被观测三次, 不是三个任务")
        self.assertEqual(1, len({r.task_id for r in records}), "任务身份必须稳定")

    def test_the_same_candidate_verified_twice_is_one_record(self):
        """同一份候选再验一次是**更新**不是新增 —— 少一个指纹或换了 id 都会灌满语料。"""
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        ht.verify(run, WRONG, stop_after="L2")
        ht.verify(run, WRONG, stop_after="L2")
        self.assertEqual(1, len(self.db.list_all()))

    # ---- 3. 形状归因 (P2) ----

    def test_the_failure_is_attributed_to_the_case_that_actually_failed(self):
        """32×32 通过、64×64 失败 ⇒ 记成 **64×64**。

        记成首个用例 (32×32) 的后果: 只做 32×32 的任务也检索到了这份失败源码 ——
        形状不同的失败不可迁移 (与 `search_by_shape` 同一条规则)。
        """
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(shapes=[[32, 32, 32], [64, 64, 64]]), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        code = ("def kernel(A, B):\n"
                "    out = A @ B\n"
                "    return out if out.shape[0] == 32 else out * 0.9\n")
        out = ht.verify(run, code, stop_after="L2")
        self.assertFalse(out["passed"])
        shapes = [r.shape_key for r in self.db.list_all() if r.shape_key]
        self.assertEqual(["A=64x64|B=64x64"], shapes,
                         "归因必须取**失败的那一组**, 不是首个用例")

    def test_an_unattributable_failure_stays_unknown(self):
        """判不出是哪一组失败 ⇒ **未知** (空串), 不拿首个用例顶。"""
        kdb.record_verification_failure(
            self.db, task_id="t1", kernel_type="matmul", hardware="mock_gpu",
            dsl="python", level="L2", error_text="最大误差 3.1e-3",
            route_kind="numeric", shape_key="")
        rows = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                         shape_key="A=64x64|B=64x64", task_id="t1")
        self.assertEqual([], rows, "没归因的数值失败不是「形状无关的通用资产」")

    # ---- 4. 观测栈隔离 (P2) ----

    def _stack_record(self, **over):
        fields = dict(task_id="t1", kernel_type="matmul", hardware="mock_gpu",
                      dsl="python", level="L2", error_text="最大误差 3.1e-3",
                      route_kind="numeric", shape_key="A=64x64|B=64x64",
                      source=WRONG,
                      source_hash=hashlib.sha256(WRONG.encode("utf-8")).hexdigest(),
                      backend="mock", precision="fp32")
        fields.update(over)
        return kdb.record_verification_failure(self.db, **fields)

    def test_a_mock_failure_does_not_reach_an_ssh_context(self):
        """mock 上验出来的失败**不是**真机上的失败 (评审 P2)。"""
        self._stack_record()
        ssh = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                        shape_key="A=64x64|B=64x64",
                                        backend="ssh", precision="fp32", task_id="t1")
        self.assertEqual([], ssh, "mock 的失败不进 ssh 的上下文")
        mock = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                         shape_key="A=64x64|B=64x64",
                                         backend="mock", precision="fp32", task_id="t1")
        self.assertEqual(1, len(mock), "同一个栈上当然要给")

    def test_a_different_precision_does_not_reach_the_context(self):
        """fp32 的失败与 fp16 的失败**不可迁移**。"""
        self._stack_record(precision="fp32")
        rows = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                         shape_key="A=64x64|B=64x64",
                                         backend="mock", precision="fp16", task_id="t1")
        self.assertEqual([], rows, "精度不同 ⇒ 起点不成立")

    def test_a_compile_failure_is_still_bound_to_the_observed_stack(self):
        """编译失败**也**绑观测栈: 教训讲「怎么错」(跨栈), 资产是「照着改的起点」。

        换个栈它未必还编不过 —— 而一份在 mock 上编不过的源码, 不能当成真机上
        编译不过的证据。
        """
        self._stack_record(route_kind="compile", level="L1")
        rows = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                         shape_key="A=64x64|B=64x64",
                                         backend="ssh", precision="fp32", task_id="t1")
        self.assertEqual([], rows, "编译失败也绑观测栈")

    def test_a_compile_failure_is_shape_independent(self):
        """编译错与输入形状**无关** ⇒ 换个形状照样编不过, 它是形状无关的起点。"""
        self._stack_record(route_kind="compile", level="L1")
        rows = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                         shape_key="A=32x32|B=32x32",
                                         backend="mock", precision="fp32", task_id="t1")
        self.assertEqual(1, len(rows), "编译失败不按形状挡")

    # ---- 5. 近失清单: 路由过滤 + 保留最新 (P2) ----

    def _receipt(self, run, index, source_hash, route_kind, level="L2"):
        directory = run / ("verify-%d" % index)
        directory.mkdir(parents=True, exist_ok=True)
        binding = dict(source_hash=source_hash, contract_hash="c" * 64,
                       stop_after=level, environment={"backend": "mock"})
        result = dict(schema="operator-tool-evidence-v1", evidence_complete=True,
                      binding=binding, route=dict(kind=route_kind),
                      verdicts=[dict(level=level, passed=False,
                                     message="数值对不上", metrics={})])
        raw = json.dumps(result).encode("utf-8")
        (directory / "result.json").write_bytes(raw)
        # `complete.json` 是**最后**写的那个收据, 里面记着每个成员文件的 sha256 ——
        # 核对它 = 认出「这份回执自落盘以来没被改过」(评审 P1)。所以这里必须写
        # **真实的哈希**: 写空字典等于这一轮被完整性校验挡掉 (那不是真回执的样子)。
        complete = dict(schema="operator-tool-evidence-complete-v1",
                        evidence_complete=True, binding=binding,
                        files_sha256={"result.json": hashlib.sha256(raw).hexdigest()})
        (directory / "complete.json").write_text(json.dumps(complete), encoding="utf-8")

    def test_a_facility_failure_is_not_frozen_as_a_candidate_failure(self):
        """硬件探针超时与「这份源码编不过」在 verdict 上长得一样, 但只有后者是
        候选自己的失败 —— 冻进去就等于把「这份源码不行」安在设施故障上。"""
        run = Path(tempfile.mkdtemp()) / "r"
        self._receipt(run, 1, "hash-of-the-timeout", "infra")
        self._receipt(run, 2, "hash-of-the-compile-error", "compile")
        frozen = verdict_cache.failed_sources(run)
        self.assertNotIn("hash-of-the-timeout", frozen, "设施故障不是候选的错")
        self.assertIn("hash-of-the-compile-error", frozen)

    def test_the_newest_qualified_failure_wins(self):
        """同一份源码两次失败 ⇒ 留**最新**那次 (此前从新到旧扫却无条件覆盖, 留的
        其实是**最旧**那次)。"""
        run = Path(tempfile.mkdtemp()) / "r"
        self._receipt(run, 1, "same-hash", "compile")
        self._receipt(run, 2, "same-hash", "numeric")
        frozen = verdict_cache.failed_sources(run)
        self.assertEqual(2, frozen["same-hash"]["round"], "留的必须是最新那次")

    def test_an_incomplete_receipt_does_not_count(self):
        """半份回执里的 verdict 可能还没定下来 ⇒ 不算数 (与 `lookup` 同一条)。"""
        run = Path(tempfile.mkdtemp()) / "r"
        self._receipt(run, 1, "half-written", "compile")
        result = json.loads((run / "verify-1" / "result.json").read_text(encoding="utf-8"))
        result["evidence_complete"] = False
        (run / "verify-1" / "result.json").write_text(json.dumps(result), encoding="utf-8")
        self.assertEqual({}, verdict_cache.failed_sources(run))

    # ---- 6. 跨任务注入默认关 (P2 + 机制取舍) ----

    def test_cross_task_injection_is_off_by_default(self):
        """跨任务源码注入是一条**还没量过**的路 ⇒ 默认关 (机制取舍: 要单独测 on/off)。"""
        self._stack_record(task_id="t1")
        other = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                          shape_key="A=64x64|B=64x64",
                                          backend="mock", precision="fp32", task_id="t2")
        self.assertEqual([], other, "跨任务默认关")
        same = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                         shape_key="A=64x64|B=64x64",
                                         backend="mock", precision="fp32", task_id="t1")
        self.assertEqual(1, len(same), "同任务要给")

    def test_without_a_task_identity_nothing_is_served(self):
        """认不出自己是哪个任务 ⇒ **一条都不给** (fail-closed)。

        「默认关」写成「过滤条件没给就当作不过滤」的话, 默认关会变成默认开, 而且
        失效方式是**静默**的。
        """
        self._stack_record(task_id="t1")
        rows = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                         shape_key="A=64x64|B=64x64",
                                         backend="mock", precision="fp32")
        self.assertEqual([], rows, "读不到任务身份 ⇒ 不给")

    def test_the_cross_task_switch_is_harness_only(self):
        """开关是 harness-only: 普通环境变量改不了它 (与复发门同一口径)。"""
        previous = os.environ.get("OPERATOR_AGENT_NEAR_MISS_SCOPE")
        os.environ["OPERATOR_AGENT_NEAR_MISS_SCOPE"] = "stack"
        self.addCleanup(lambda: (os.environ.pop("OPERATOR_AGENT_NEAR_MISS_SCOPE", None)
                                  if previous is None
                                  else os.environ.__setitem__("OPERATOR_AGENT_NEAR_MISS_SCOPE",
                                                               previous)))
        self.assertEqual("stack", kdb.near_miss_scope(),
                         "harness 进程内可以量 on/off")
        self._stack_record(task_id="t1")
        rows = self.db.near_miss_sources(kernel_type="matmul", dsl="python",
                                         shape_key="A=64x64|B=64x64",
                                         backend="mock", precision="fp32", task_id="t2",
                                         scope=kdb.near_miss_scope())
        self.assertEqual(1, len(rows), "开关打开后跨任务那条路才通")

    def test_the_scope_switch_cannot_be_turned_on_by_the_environment_alone(self):
        """harness-only: **普通环境变量改不了它**。

        同进程里那条测试证明不了这件事 (测试进程本来就开着 harness 控制) ⇒ 用一个
        **没开** harness 控制的子进程来证: 设了环境变量也仍然是 `'task'`。
        """
        import subprocess
        repo = str(Path(__file__).resolve().parents[2])
        script = ("from operator_agent.core.kernel_db import near_miss_scope\n"
                  "print(near_miss_scope())\n")
        env = dict(os.environ)
        env["OPERATOR_AGENT_NEAR_MISS_SCOPE"] = "stack"
        env["PYTHONPATH"] = repo
        plain = subprocess.run([sys.executable, "-c", script], capture_output=True,
                               text=True, env=env, cwd=repo, timeout=60)
        self.assertEqual("task", plain.stdout.strip(), plain.stderr)
        harness = subprocess.run(
            [sys.executable, "-c",
             "from operator_agent.core._harness_controls import enable_for_harness\n"
             "enable_for_harness()\n" + script],
            capture_output=True, text=True, env=env, cwd=repo, timeout=60)
        self.assertEqual("stack", harness.stdout.strip(), harness.stderr)

    def test_the_backend_identity_is_a_kind_not_a_display_name(self):
        """身份必须是**种类**: mock / local / ssh —— 不是 `SSHExecutor@host (cuda 12.1)`。

        拿显示名当身份的话, 写侧与读侧逐字不等 ⇒ 过滤**永远匹配不上**, 隔离看起来
        生效 (其实一条都没发出去); 哪天显示名撞上, mock 与真机就串了。
        """
        from operator_agent.app.hitl_tools import _backend_kind
        self.assertEqual("mock", _backend_kind(None, "mock"))
        self.assertEqual("ssh", _backend_kind(None, "ssh"))
        self.assertEqual("", _backend_kind(None, "不是后端"))

        class _Resolved:
            requested = "local"
            degraded = False

        class _Backend:
            resolution = _Resolved()

        self.assertEqual("local", _backend_kind(_Backend(), "ssh"))

        class _Degraded:
            requested = "auto"
            degraded = True

        class _DegradedBackend:
            resolution = _Degraded()

        self.assertEqual("local", _backend_kind(_DegradedBackend(), "ssh"),
                         "降级到本机 CPU ⇒ 按**实际跑的**记")

    def test_the_reader_refuses_when_it_cannot_tell_which_task_it_is(self):
        """读侧 (生成上下文) 拿不到任务身份 ⇒ 一条都不给, **并且说得出为什么**。"""
        task = ht.build_task(_declaration())
        contract = freeze_from_task(task)
        self._stack_record(task_id="t1")
        materials = host_context._near_miss_materials(task, contract, "repair",
                                                      backend="mock")
        self.assertIsNotNone(materials, "读不出来不能伪装成「库里没有」")
        self.assertEqual([], materials["items"])
        self.assertIn("task_identity_unknown", materials["error"])

    # ---- 8. 调优指南不按失败类型过滤 (P2) ----

    def test_the_optimize_stage_keeps_its_guide_even_after_a_clean_run(self):
        """全通过的回执 (silent) 进 optimize 时, 调优指南**不许**被切掉。

        此前第 3 节 (优化优先级) 按状态切 ⇒ optimize + silent 把搜索角色**唯一**的
        那一节切掉了 (实测分节 = []), 于是「成功的核要调快」这件事没有任何读物。
        """
        manager = PromptManager()
        picked = manager.skill_material("search", "triton_skill", phase="optimize",
                                        state="silent")
        self.assertIn("3", picked["sections"],
                      "成功回执进 optimize 时, 调优指南必须还在")


class TestTheSecondReviewRoundIsPinned(unittest.TestCase):
    """第二轮评审的 6 条逐条钉住 —— 每条背后都是一个**实测过的**反例。

    1. 无关的、更早的**坏回执** (合法 JSON 但不是对象) 曾把后面那一轮整个挡掉:
       命中缓存的那一轮, result.json 与 complete.json **都没落盘**;
    2. **套件独有**的失败 (主输入过了、套件里的边界形状没过) 曾记成「形状未知」⇒
       repair 阶段取不到它;
    3. 多形状任务里, 第一个形状会把**修复候选的名额占满**, 与当前故障同形状的那份
       反而被挤掉;
    4. 临时 run 少了 run.json 时, 同一个任务的三轮失败曾被记成**三个任务** ⇒ 复发门
       (跨 ≥3 个不同任务) 被**一个**任务烧穿;
    5. 只读上下文曾为了**检索**把契约里的输入逐个物化一遍;
    6. 卡表**外**的已知型号 (H200 / GH200) 曾被塞进 `cc:` 桶, 与「只剩架构号的旧
       记录」并成同一个上界;
    7. 回执的**嵌套格** (`binding`) 坏成列表时, 缓存查找仍会炸 ⇒ 又是「那一轮没有
       回执」; 顶层是合法对象也不算数, 嵌在里面的格也要 fail-closed;
    8. 失败身份清单 (`failed_cases`) 在但**全是坏条目**时, 写者会**什么都不记** ⇒
       这条失败从语料里消失 (少一条负样本)。
    """

    def setUp(self):
        kdb.reset_failure_db()
        self.addCleanup(kdb.reset_failure_db)

    # ---- 1. 坏回执不许挡掉落盘 ----

    def test_a_corrupt_earlier_receipt_does_not_sink_the_new_round(self):
        """读不出的回执 ⇒ **当作没有** (缺证据 ≠ 0), 不炸。

        之前: `lookup` 读 `complete.json` 时 `None.get(...)` ⇒ AttributeError ⇒ 这一轮
        的 result.json 与 complete.json **都没写出来** —— 连回执都没有, 是最贵的那种
        丢失。
        """
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        ht.verify(run, WRONG, stop_after="L2")
        ht.verify(run, WRONG + "# another candidate\n", stop_after="L2")
        broken = run / "verify-2" / "complete.json"
        os.chmod(broken, 0o644)          # 回执是只读的 (444), 改它要先放开
        broken.write_text("null", encoding="utf-8")
        out = ht.verify(run, WRONG, stop_after="L2")
        self.assertTrue((run / "verify-3" / "result.json").is_file(),
                        "回执必须落盘 (result.json)")
        self.assertTrue((run / "verify-3" / "complete.json").is_file(),
                        "回执必须落盘 (complete.json)")
        self.assertTrue(out.get("cache_hit"), "这一轮应当命中缓存")

    def test_broken_older_receipt_preserves_newer_replay(self):
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        ht.verify(run, WRONG + "# older candidate\n", stop_after="L2")
        ht.verify(run, WRONG, stop_after="L2")
        broken = run / "verify-1" / "complete.json"
        broken.chmod(0o644)
        broken.write_text("null", encoding="utf-8")
        out = ht.verify(run, WRONG, stop_after="L2")
        self.assertTrue(out.get("cache_hit"))
        for name in ("result.json", "complete.json"):
            self.assertIsInstance(json.loads((run / "verify-3" / name).read_bytes()), dict)

    def test_the_replay_diagnostics_degrade_on_their_own(self):
        """回放路径的**附加诊断**坏了也不能拦住回执落盘 (它不是回执的前提)。"""
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        ht.verify(run, WRONG, stop_after="L2")
        original = verdict_cache.failed_sources

        def broken(_run):
            raise RuntimeError("corpus is corrupt")
        verdict_cache.failed_sources = broken
        self.addCleanup(setattr, verdict_cache, "failed_sources", original)
        out = ht.verify(run, WRONG, stop_after="L2")
        self.assertTrue((run / "verify-2" / "result.json").is_file(),
                        "附加诊断坏了也不能让这一轮没有回执")
        self.assertIn("error", out.get("failure_knowledge") or {},
                      "坏掉的诊断要说得出它坏在哪")

    # ---- 2. 套件独有的失败要留住 case 身份 ----

    def _suite_failure(self):
        """主输入 32×32 通过、套件里的 64×64 失败 ⇒ 一次 L2 数值失败。"""
        from operator_agent.core.schemas import (ConstraintSpec, SourceSpec,
                                                  TargetSpec, TaskSchema)
        from operator_agent.decide.bench_cases import BenchmarkCase, TensorSpec
        from operator_agent.decide.correctness import CorrectnessCase, CorrectnessSuite
        from operator_agent.decide.failure_route import classify
        from operator_agent.decide.verifier import Verifier
        from operator_agent.execute.mock_gpu import MockGPU
        suite = CorrectnessSuite(cases=(CorrectnessCase(
            "big", BenchmarkCase(tensors=(TensorSpec("A", (64, 64), "fp32"),
                                           TensorSpec("B", (64, 64), "fp32")), seed=3),
            pattern="random", layout="contiguous"),))
        task = TaskSchema(source=SourceSpec(kernel_type="matmul"),
                           target=TargetSpec(hardware="mock_gpu", dsl="python"),
                           constraints=ConstraintSpec(min_speedup=0.5,
                                                      correctness_suite=suite,
                                                      shapes=((32, 32, 32),)))
        primary = BenchmarkCase(tensors=(TensorSpec("A", (32, 32), "fp32"),
                                         TensorSpec("B", (32, 32), "fp32")), seed=1)
        code = ("def kernel(A, B):\n"
                "    out = A @ B\n"
                "    return out if out.shape[0] == 32 else out * 0.9\n")
        results = Verifier(MockGPU()).verify(code, task, primary.materialize())
        return task, results, classify(results), code

    def test_a_suite_only_failure_keeps_its_case_identity(self):
        """套件独有的失败 ⇒ 归因是**套件那一条** (case_id / shape_key / layout)。

        之前: 主输入过了 ⇒ 归因落空 ⇒ 记成「形状未知」⇒ 而「没归因的数值失败」不是
        「形状无关的通用资产」⇒ repair 阶段**取不到**这份失败。
        """
        task, results, route, code = self._suite_failure()
        contract = freeze_from_task(task)
        failed = [r for r in results if not r.passed]
        self.assertTrue(failed, "这一轮必须真的失败")
        identities = failed[0].metrics.get("failed_cases") or []
        self.assertTrue(identities, "失败身份必须在回执里")
        self.assertEqual("A=64x64|B=64x64", identities[0]["shape_key"])
        self.assertEqual("big", identities[0]["case_id"])
        self.assertEqual("contiguous", identities[0]["layout"])
        run = Path(tempfile.mkdtemp()) / "r"
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"task_id": "T2"}), encoding="utf-8")
        knowledge = ht._failure_knowledge(run, task, contract, results, route,
                                          "src1", code, "mock")
        self.assertEqual(["A=64x64|B=64x64"],
                         [row["shape_key"] for row in knowledge["recorded"]],
                         "写者要按套件那一条的形状记")

    # ---- 3. 修复候选按当前回执的失败用例优先 ----

    def test_the_repair_prioritises_the_currently_failing_case(self):
        """同一形状上死过的历史候选排在前面, 且**不含**上下文里已有的当前源码。

        之前: 按契约的用例顺序查, 第一个形状 (32×32) 的三份把名额占满, 与当前故障
        同形状 (64×64) 的那两份被挤掉 —— 恰恰是最该被看到的起点没了。
        """
        declaration = _declaration(shapes=[[32, 32, 32], [64, 64, 64]])
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(declaration, run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))

        def wrong_at(shape, tag):
            return ("def kernel(A, B):\n"
                    "    out = A @ B\n"
                    "    return out if out.shape[0] != %d else out * 0.9\n" % shape) + tag + "\n"

        codes = ([wrong_at(32, "# a%d" % index) for index in range(3)]
                 + [wrong_at(64, "# b%d" % index) for index in range(2)])
        for code in codes:
            ht.verify(run, code, stop_after="L2")
        task = ht.build_task(declaration)
        contract = freeze_from_task(task)
        verification = json.loads((run / "verify-5" / "result.json").read_text(encoding="utf-8"))
        context = host_context.build_host_context(
            task, contract, backend="mock", phase="repair", source=codes[-1],
            verification=verification,
            task_id=json.loads((run / "run.json").read_text(encoding="utf-8"))["task_id"])
        items = ((context.get("materials") or {}).get("near_miss") or {}).get("items") or []
        self.assertTrue(items, "同任务的近失资产要给")
        self.assertEqual("A=64x64|B=64x64", items[0]["shape_key"],
                         "与当前故障同形状的那份必须排在前面")
        current = hashlib.sha256(codes[-1].encode("utf-8")).hexdigest()
        self.assertNotIn(current, [row["source_hash"] for row in items],
                         "上下文里已有的当前源码不该再给一遍")

    # ---- 4. 任务身份: 账本兜底 + 身份未知不计复发 ----

    def test_the_task_journal_keeps_the_identity_when_run_json_is_gone(self):
        """run.json 没了 ⇒ 任务**账本**里那个身份仍然认得出来。

        之前: 退回 verify 时现生成的 task_id ⇒ 同一个任务的三轮失败被记成三个任务 ⇒
        复发门 (跨 ≥3 个不同任务) 被**一个**任务烧穿。
        """
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        (run / "run.json").unlink()
        for index in range(3):
            ht.verify(run, WRONG + "# candidate %d\n" % index, stop_after="L2")
        records = kdb.failure_db().list_all()
        self.assertEqual(3, len(records), "三份不同候选 = 三条记录")
        self.assertEqual(1, len({row.task_id for row in records}),
                         "同一个任务 ⇒ 一个身份")
        signature = records[0].signature
        self.assertEqual(1, kdb.failure_db().recurrence()[signature],
                         "复发数按**任务**算, 不按轮次算")

    def test_an_unknown_identity_does_not_count_as_a_task(self):
        """身份未知 ⇒ **不计入**跨任务复发计数 (缺证据 ≠ 0)。

        说不出来属于哪个任务, 就不能算成「一个任务」—— 否则同一个任务连烧三轮就会
        因为「身份每轮都不同」被算成三个任务。
        """
        kdb.record_verification_failure(
            kdb.failure_db(), task_id="", kernel_type="matmul", hardware="mock_gpu",
            dsl="python", level="L2", error_text="最大误差 3.1e-3",
            route_kind="numeric", shape_key="A=64x64|B=64x64")
        self.assertEqual({}, kdb.failure_db().recurrence())

    # ---- 5. 只读上下文不许为检索物化输入 ----

    def test_the_context_does_not_materialize_inputs_for_retrieval(self):
        """检索只需要**形状键**, 而 `BenchmarkCase.key()` 与 `case_key(materialize())`
        是同一个函数 (声明侧那份) —— 只读上下文不该把输入重新分配并填一遍。"""
        from operator_agent.decide import bench_cases
        calls = []
        original = bench_cases.BenchmarkCase.materialize

        def counting(self):
            calls.append(1)
            return original(self)
        bench_cases.BenchmarkCase.materialize = counting
        self.addCleanup(setattr, bench_cases.BenchmarkCase, "materialize", original)
        task = ht.build_task(_declaration())
        contract = freeze_from_task(task)
        host_context.build_host_context(task, contract, backend="fake",
                                        phase="generate", task_id="t1")
        self.assertEqual([], calls, "只读上下文不许物化输入")


    # ---- 6. 嵌套格坏掉也不许挡掉落盘 ----

    def test_a_receipt_with_a_broken_binding_shape_does_not_sink_the_round(self):
        """`binding` 是**嵌在**回执里的 —— 它坏成列表时也一样不许挡掉落盘。

        `_receipt` 只保证**顶层**是对象; `binding` 留成 `["nope"]` 时
        `binding.get(...)` 炸 AttributeError, 而 `lookup` 挂在**验证路径**上 ⇒
        那一轮的 result.json / complete.json 都没写出来 (与评审 P1 同一个失效模式,
        只是坏法不同: 这次顶层是合法 JSON 对象)。
        """
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        ht.verify(run, WRONG, stop_after="L2")
        for name in ("result.json", "complete.json"):
            broken = run / "verify-1" / name
            os.chmod(broken, 0o644)        # 回执是只读的 (444), 改它要先放开
            broken.write_text(json.dumps({"evidence_complete": True,
                                          "binding": ["nope"], "ok": True}),
                              encoding="utf-8")
        out = ht.verify(run, WRONG, stop_after="L2")
        self.assertTrue((run / "verify-2" / "result.json").is_file(),
                        "回执必须落盘 (result.json)")
        self.assertTrue((run / "verify-2" / "complete.json").is_file(),
                        "回执必须落盘 (complete.json)")
        self.assertFalse(out.get("cache_hit"),
                         "binding 不是对象 ⇒ 这一轮没有可回放的缓存")
        self.assertIsInstance(verdict_cache.failed_sources(run), dict,
                              "近失清单也不许被嵌套的坏格炸掉")

    # ---- 7. 坏掉的失败身份不许静默吃掉这条失败 ----

    def test_a_broken_failed_cases_list_still_records_the_failure(self):
        """`failed_cases` 在但**全是坏条目** ⇒ 退回便捷写法那一格, 不是「什么都不记」。

        静默不记 = 这条失败从语料里消失 = 少一条负样本 (写者少写一条, 读侧就少一份
        可复用的起点 —— 而复用的前提是先有那条记录)。
        """
        task, results, route, code = self._suite_failure()
        contract = freeze_from_task(task)
        for r in results:
            if r.passed:
                continue
            metrics = dict(getattr(r, "metrics", None) or {})
            metrics["failed_cases"] = ["not-a-dict"]        # 清单在, 全是坏条目
            metrics["failed_case_key"] = "A=64x64|B=64x64"
            r.metrics = metrics
        run = Path(tempfile.mkdtemp()) / "r"
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"task_id": "T2"}), encoding="utf-8")
        knowledge = ht._failure_knowledge(run, task, contract, results, route,
                                          "src1", code, "mock")
        self.assertTrue(knowledge["recorded"], "坏清单不许把这条失败吃掉")
        self.assertEqual(["A=64x64|B=64x64"],
                         [row["shape_key"] for row in knowledge["recorded"]],
                         "退回便捷写法那一格")


    # ---- 8. 判定里的 metrics 坏成别的形状 ----

    def test_a_receipt_with_a_broken_metrics_shape_does_not_sink_the_round(self):
        """`metrics` 留成列表时, 读回执的那两面都不许炸, 也不许把这一轮挡掉。

        `_receipt` 只保证**顶层**是对象; `metrics` 是嵌在 verdict 里的 ——
        `metrics.get(...)` 炸 AttributeError, 而读取面挂在**验证路径**上 ⇒ 又是
        「那一轮没有回执」。
        """
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        ht.verify(run, WRONG, stop_after="L2")
        broken = run / "verify-1" / "result.json"
        os.chmod(broken, 0o644)          # 回执是只读的 (444), 改它要先放开
        payload = json.loads(broken.read_text(encoding="utf-8"))
        for verdict in payload.get("verdicts") or []:
            verdict["metrics"] = ["not-a-dict"]
        broken.write_text(json.dumps(payload), encoding="utf-8")
        out = ht.verify(run, WRONG, stop_after="L2")
        self.assertTrue((run / "verify-2" / "result.json").is_file(),
                        "回执必须落盘 (result.json)")
        self.assertTrue((run / "verify-2" / "complete.json").is_file(),
                        "回执必须落盘 (complete.json)")
        self.assertFalse(out.get("cache_hit"),
                         "metrics 坏掉的判定不算决定性 ⇒ 不许冻成缓存")
        self.assertIsInstance(verdict_cache.failed_sources(run), dict,
                              "近失清单也不许被坏 metrics 炸掉")

    def test_a_broken_cache_lookup_cannot_block_the_receipt(self):
        """缓存查找**自己**炸了也不许让这一轮没有回执 (它是加速, 不是前提)。

        查缓存是**读别的轮次**的证据; 那份证据坏成什么形状都不该连累**这一轮**。
        查不到就当没有缓存 —— 重新验一遍, 并把这件事**说进日志**。
        """
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        original = verdict_cache.lookup

        def broken(*_args, **_kwargs):
            raise RuntimeError("cache layer is broken")
        verdict_cache.lookup = broken
        self.addCleanup(setattr, verdict_cache, "lookup", original)
        out = ht.verify(run, WRONG, stop_after="L2")
        self.assertTrue((run / "verify-1" / "result.json").is_file(),
                        "缓存层坏了也不能让这一轮没有回执")
        self.assertTrue((run / "verify-1" / "complete.json").is_file(),
                        "缓存层坏了也不能让这一轮没有回执")
        self.assertFalse(out.get("cache_hit"), "缓存层坏了 ⇒ 没有可回放的判定")
        log = (run / "verify-1" / "execution.log")
        self.assertIn("跳过缓存查找", log.read_text(encoding="utf-8"),
                      "跳过了缓存查找这件事要说得出")


class TestTheThirdReviewRoundIsPinned(unittest.TestCase):
    """第三轮评审 4 条逐条钉住 —— 每条背后都是一个**实测过的**反例。

    1. **命中的那份回执本身损坏** (P1): `failure_knowledge` 是列表 / `verdict.message`
       是整数 ⇒ 回放抛异常 ⇒ 新轮两份回执**都没写出**;
    2. **无关坏回执让 repair 上下文失败** (P2): 较新且无关的一轮 `result.json` 是
       `null` ⇒ 读观测硬件时 AttributeError;
    3. **同形状不同布局的套件用例按形状混排** (P2): 入库丢掉 case_id/layout ⇒ 与当前
       故障**同一 strided 用例**的那份被挤到后面, 给出去的是 contiguous 那两份;
    4. **超预算源码占掉可用名额** (P2): 数据库先截三份 ⇒ 排除与预算之后能装下的那份
       根本没进过筛选 ⇒ repair 返回**空列表**。
    """

    #: 只有 **strided** 那个用例会挂的核 (它假设了连续布局 —— 运行时 stride 必须
    #: 独立读取)。同一形状下的 contiguous 用例它照样过。
    STRIDED_FAIL = ("def kernel(A, B):\n"
                    "    if not A.flags.c_contiguous:\n"
                    "        return (A @ B) * 0.9\n"
                    "    return A @ B\n")
    #: 只有 **contiguous** 那个用例会挂的核 (镜像版)。
    CONTIG_FAIL = ("def kernel(A, B):\n"
                   "    if A.flags.c_contiguous:\n"
                   "        return (A @ B) * 0.9\n"
                   "    return A @ B\n")

    def setUp(self):
        kdb.reset_failure_db()
        self.addCleanup(kdb.reset_failure_db)

    # ---- 1. 命中的那份回执本身损坏 ----

    def _prepare(self):
        run = Path(tempfile.mkdtemp()) / "r"
        ht.prepare(_declaration(), run,
                   host_budget=dict(max_verifications=60, wall_clock_s=60))
        return run

    def test_a_corrupt_hit_receipt_cannot_sink_the_round(self):
        """被改过的那份回执 ⇒ 不许回放它, **本轮重新验证**, 回执照常落盘。

        之前: 命中轮里的 `failure_knowledge` 被改成列表 ⇒ 回放时
        `original.get("recorded")` 炸 AttributeError ⇒ 那一轮的 result.json 与
        complete.json **都没写出** (一次跑完的验证白跑, 连回执都没有)。
        """
        run = self._prepare()
        ht.verify(run, WRONG, stop_after="L2")
        broken = run / "verify-1" / "result.json"
        os.chmod(broken, 0o644)          # 回执是只读的 (444), 改它要先放开
        payload = json.loads(broken.read_text(encoding="utf-8"))
        payload["failure_knowledge"] = ["not-a-dict"]
        broken.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        out = ht.verify(run, WRONG, stop_after="L2")
        self.assertTrue((run / "verify-2" / "result.json").is_file(),
                        "回执必须落盘 (result.json)")
        self.assertTrue((run / "verify-2" / "complete.json").is_file(),
                        "回执必须落盘 (complete.json)")
        self.assertFalse(out.get("cache_hit"), "被改过的回执不许回放")

    def test_a_structurally_invalid_hit_is_refused_before_the_replay(self):
        """结构无效的缓存项 ⇒ **在回放写入之前**就拒掉它。

        这一条单独立: 上一条靠**哈希**挡住 (内容被改过); 而这里内容与哈希**逐字
        一致** ⇒ 只有「结构这一关」能挡住它。回放要裁 `verdict.message` ⇒ 整数会
        让它 TypeError ⇒ 那一轮同样没有回执。
        """
        run = self._prepare()
        ht.verify(run, WRONG, stop_after="L2")
        broken = run / "verify-1" / "result.json"
        os.chmod(broken, 0o644)
        payload = json.loads(broken.read_text(encoding="utf-8"))
        payload["verdicts"][0]["message"] = 12345
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        broken.write_bytes(raw)
        # 哈希与内容**逐字一致** ⇒ 完整性那一关挡不住它 ⇒ 只有结构那一关能挡
        complete = run / "verify-1" / "complete.json"
        os.chmod(complete, 0o644)
        receipt = json.loads(complete.read_text(encoding="utf-8"))
        receipt["files_sha256"]["result.json"] = hashlib.sha256(raw).hexdigest()
        complete.write_text(json.dumps(receipt, ensure_ascii=False), encoding="utf-8")
        out = ht.verify(run, WRONG, stop_after="L2")
        self.assertTrue((run / "verify-2" / "result.json").is_file(),
                        "回执必须落盘 (result.json)")
        self.assertFalse(out.get("cache_hit"), "结构无效的缓存项不许回放")

    def test_a_modified_receipt_does_not_freeze_a_candidate_failure(self):
        """被改过的回执 ⇒ 近失清单也不认它 (它那条「这份源码判死过」不可信)。

        ⚠️ 改的必须是**不影响判据**的地方: 若顺手把 `route.kind` 改成 infra, 那它
        本来就会被路由过滤挡掉 (与哈希无关) ⇒ 这条测试就变成空跑。改的是 `notes`
        —— 判据一字未动, 只有**内容**变了 ⇒ 只有「哈希对不上」能挡住它。
        """
        run = self._prepare()
        out = ht.verify(run, WRONG, stop_after="L2")
        source_hash = out["source_hash"]
        self.assertIn(source_hash, verdict_cache.failed_sources(run),
                      "改之前它是近失")
        broken = run / "verify-1" / "result.json"
        os.chmod(broken, 0o644)
        payload = json.loads(broken.read_text(encoding="utf-8"))
        payload["notes"] = ["touched"]
        broken.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        self.assertNotIn(source_hash, verdict_cache.failed_sources(run),
                         "被改过的回执不可信 ⇒ 不许冻结成「这份源码判死过」")

    # ---- 2. 无关坏回执不许让 repair 上下文失败 ----

    def test_the_observed_hardware_skips_an_invalid_newer_round(self):
        """较新且**无关**的一轮回执坏成 null ⇒ 跳过它, 继续往旧轮找。

        之前: `payload.get(...)` 炸 AttributeError ⇒ 连「选中轮通过了完整性检查」
        这件事都白做了 —— 宿主拿不到上下文, 于是连改都无从改起。
        """
        run = self._prepare()
        ht.verify(run, WRONG, stop_after="L2")
        ht.verify(run, WRONG + "# 2\n", stop_after="L2")
        broken = run / "verify-2" / "result.json"
        os.chmod(broken, 0o644)
        broken.write_text("null", encoding="utf-8")
        self.assertTrue(host_workflow.observed_hardware(run),
                        "坏的那一轮被跳过, 旧轮仍然认得出来")

    # ---- 3. 同形状不同布局的套件用例 ----

    def _suite_task(self):
        from operator_agent.core.schemas import (ConstraintSpec, SourceSpec,
                                                  TargetSpec, TaskSchema)
        from operator_agent.decide.bench_cases import BenchmarkCase, TensorSpec
        from operator_agent.decide.correctness import CorrectnessCase, CorrectnessSuite

        def case(case_id, layout):
            return CorrectnessCase(case_id, BenchmarkCase(
                tensors=(TensorSpec("A", (8, 32), "fp32"),
                         TensorSpec("B", (32, 32), "fp32")), seed=3),
                pattern="random", layout=layout)

        # 同一形状下**两份**套件用例 (contiguous / strided)
        suite = CorrectnessSuite(cases=(case("c_cont", "contiguous"),
                                        case("c_str", "strided")))
        task = TaskSchema(source=SourceSpec(kernel_type="matmul"),
                           target=TargetSpec(hardware="mock_gpu", dsl="python"),
                           constraints=ConstraintSpec(min_speedup=0.5,
                                                      correctness_suite=suite,
                                                      shapes=((32, 32, 32),)))
        primary = BenchmarkCase(tensors=(TensorSpec("A", (8, 32), "fp32"),
                                         TensorSpec("B", (32, 32), "fp32")), seed=1)
        return task, primary

    def _verify(self, code, task, primary):
        from operator_agent.decide.failure_route import classify
        from operator_agent.decide.verifier import Verifier
        from operator_agent.execute.mock_gpu import MockGPU
        results = Verifier(MockGPU()).verify(code, task, primary.materialize())
        return results, classify(results)

    def _record_failure(self, task, contract, code, tag, primary):
        """跑一次真验证, 走**生产写者**把失败记进库 (不是手摆记录)。"""
        results, route = self._verify(code, task, primary)
        run = Path(tempfile.mkdtemp()) / "r"
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"task_id": "T"}), encoding="utf-8")
        ht._failure_knowledge(run, task, contract, results, route, tag, code, "mock")
        return results

    def test_the_record_keeps_the_suite_case_identity(self):
        """入库不许丢掉 case_id 与 layout (评审 P2)。

        回执里本来就有这两项 (`failed_cases`), 丢的是**入库**那一步: 去重键按
        `shape_key` ⇒ 同一形状下两份用例被并成一条, 且坐标被抹掉。
        """
        task, primary = self._suite_task()
        contract = freeze_from_task(task)
        self._record_failure(task, contract, self.STRIDED_FAIL, "src_strided", primary)
        identities = {rec.case_identity for rec in kdb.failure_db().list_all()}
        self.assertIn("c_str@strided", identities,
                      "入库要把套件用例身份 (case_id@layout) 留住")

    def test_the_same_suite_case_is_preferred_over_the_same_shape(self):
        """同一形状下, **同一个套件用例**上死过的历史候选排最前 (端到端)。

        评审实测: 当前候选只在 X=8×32 的 **strided** 用例上失败; 库里已有一份命中
        **同一 strided 用例**的历史源码, repair 却只给了两份在 **contiguous** 用例
        上失败的源码 —— 读侧按形状混排, 给出去的不是当前故障的同类起点。
        """
        task, primary = self._suite_task()
        contract = freeze_from_task(task)
        # 历史候选: 一份死在同一 strided 用例上, 两份死在 contiguous 用例上
        self._record_failure(task, contract, self.STRIDED_FAIL, "src_strided", primary)
        self._record_failure(task, contract, self.CONTIG_FAIL, "src_contig_a", primary)
        self._record_failure(task, contract, self.CONTIG_FAIL + "\n# b\n",
                             "src_contig_b", primary)
        # 当前候选: 同样死在 strided 用例上
        results, _route = self._verify(self.STRIDED_FAIL, task, primary)
        verification = {"verdicts": [
            {"level": r.level.value, "passed": bool(r.passed),
             "metrics": dict(r.metrics or {})} for r in results]}
        materials = host_context._near_miss_materials(
            task, contract, "repair", task_id="T", backend="mock",
            verification=verification, source_hash="src_current")
        got = [row["source_hash"] for row in materials["items"]]
        self.assertEqual("src_strided", got[0],
                         "与当前故障**同一个套件用例**上死过的那份必须排最前")

    # ---- 4. 超预算的源码不许占掉名额 ----

    def test_an_oversized_asset_does_not_eat_the_slot_of_a_smaller_one(self):
        """超预算的那几份不许把名额占满 (评审 P2)。

        之前: 数据库先截三份 ⇒ 排除当前源码与超预算项之后, 那份**装得下**的短
        源码根本没进过筛选 ⇒ repair 返回**空列表**。
        """
        task = ht.build_task(_declaration())
        contract = freeze_from_task(task)
        from operator_agent.core.run_contract import semantics_id
        sem = semantics_id(contract)
        shape = "A=64x64|B=64x64"
        short = "def kernel(A, B):\n    return A @ B\n"
        big = "def kernel(A, B):\n    return (A @ B) * 0.9\n" + ("# pad\n" * 900)
        db = kdb.failure_db()
        for tag, source in (("src_short", short), ("src_big_a", big),
                            ("src_big_b", big), ("src_current", big)):
            kdb.record_verification_failure(
                db, task_id="t1", kernel_type="matmul", hardware="mock_gpu",
                dsl="python", level="L2", error_text="最大误差 3.1e-3",
                route_kind="numeric", shape_key=shape, source=source,
                source_hash=tag, backend="mock", precision="fp32",
                semantics_id=sem)
        materials = host_context._near_miss_materials(
            task, contract, "repair", task_id="t1", backend="mock",
            verification={"verdicts": [{"passed": False,
                                        "metrics": {"failed_case_key": shape}}]},
            source_hash="src_current")
        got = [row["source_hash"] for row in materials["items"]]
        self.assertIn("src_short", got,
                      "装得下的那份必须找得到 (超预算的不许把名额占满)")
        self.assertNotIn("src_current", got, "上下文里已有的当前源码不给第二遍")


    # ---- 5. 三条配套纪律: id 不漂 / 回放组装不出来不丢轮次 / 身份条数有界 ----

    def test_the_record_id_does_not_drift_when_there_is_no_case_identity(self):
        """没有用例身份时, 记录的 id 必须**逐字不变**。

        为什么: 追加一个空的分隔符会让**每一条**旧记录的 id 都变 ⇒ 同一份候选跨版本
        再验一次会**多出一条**而不是更新那一条 (老语料里那些记录全成了孤儿)。
        这个值是 2026-12-12 之前那版公式算出来的 —— 公式一变它就漂, 所以钉住。
        """
        self.assertEqual("f_1370bec6b6ce78994e9f7254",
                         kdb.failure_record_id("t1", "L2|numeric", "A=8x32|B=32x32",
                                               "abc"))
        self.assertNotEqual(kdb.failure_record_id("t1", "L2|numeric", "A=8x32|B=32x32",
                                                   "abc"),
                            kdb.failure_record_id("t1", "L2|numeric", "A=8x32|B=32x32",
                                                  "abc", "c_str@strided"),
                            "用例身份不同 ⇒ 必须是两条不同的记录")

    def test_a_replay_that_cannot_be_assembled_does_not_lose_the_round(self):
        """回放**组装不出来** ⇒ 当作没有缓存命中, 本轮重新验证, 回执照常落盘。

        为什么单独立这一条: `verdict_cache._replayable` 是**列形状**的检查 (它挡住
        已知的坏形状); 而落盘是 write-once 的 —— 组装阶段炸在半路的话, 那一轮既没有
        回执也不能重来。所以组装阶段自己也要兜住: 出错 ⇒ 退回「重新验证」。
        """
        run = self._prepare()
        ht.verify(run, WRONG, stop_after="L2")
        # 换的是**只属于回放路径**的那个函数 (正常验证走的是 `_failure_knowledge_safe`):
        # 它在回放的**组装**阶段被调用 ⇒ 组装炸了 ⇒ 这一轮必须退回「重新验证」。
        original = hitl_tools._replay_failure_knowledge

        def broken(*_args, **_kwargs):
            raise RuntimeError("回放组装时炸了")
        hitl_tools._replay_failure_knowledge = broken
        self.addCleanup(setattr, hitl_tools, "_replay_failure_knowledge", original)
        out = ht.verify(run, WRONG, stop_after="L2")
        self.assertTrue((run / "verify-2" / "result.json").is_file(),
                        "回放组装不出来也不能让这一轮没有回执")
        self.assertTrue((run / "verify-2" / "complete.json").is_file(),
                        "回放组装不出来也不能让这一轮没有回执")
        self.assertFalse(out.get("cache_hit"), "组装不出来 ⇒ 没有可回放的判定")
        self.assertIn("cache_replay_error",
                      json.loads((run / "verify-2" / "result.json")
                                 .read_text(encoding="utf-8"))["binding"],
                      "坏在哪要说得出 (写进绑定 ⇒ 落进回执)")

    def test_the_number_of_failure_identities_is_bounded_and_reported(self):
        """一轮最多记 **16** 处失败身份; 超出的**数着但不写**, 并报出还剩几处。

        为什么: 一份套件可以有很多用例 (边界策略上限 512), 核可能在每一个上都挂 ⇒
        几百条记录 + 工具回包里几百行 (一行约 190 字节, 回包钉着 < 12 KB)。
        默认套件只有 12–15 个用例, 所以 16 覆盖了现实里的全部。
        """
        class _Level:
            value = "L2"

        class _Result:
            level = _Level()
            passed = False
            message = "数值对不上"
            error_log = ""

            def __init__(self, metrics):
                self.metrics = metrics

        class _Route:
            kind = "numeric"

        identities = [dict(shape_key="A=8x32|B=32x32", case_id="c%d" % index,
                           layout="contiguous", origin="correctness_suite")
                      for index in range(25)]
        task = ht.build_task(_declaration())
        contract = freeze_from_task(task)
        run = Path(tempfile.mkdtemp()) / "r"
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"task_id": "T"}), encoding="utf-8")
        knowledge = ht._failure_knowledge(
            run, task, contract, [_Result({"failed_cases": identities})], _Route(),
            "src", WRONG, "mock")
        self.assertEqual(ht.MAX_FAILURE_IDENTITIES_PER_ROUND,
                         len(knowledge["recorded"]),
                         "记录条数必须有界")
        self.assertEqual(25, knowledge["identities_total"],
                         "见到的失败身份数要报出来")
        self.assertEqual(25 - ht.MAX_FAILURE_IDENTITIES_PER_ROUND,
                         knowledge["identities_dropped"],
                         "没写下的那几处也要说得出 (不静默丢)")

    def test_the_truncation_keeps_the_shape_coverage(self):
        """截断时**先保形状覆盖**: 每个失败形状至少留一处身份。

        为什么: 顺序截断会把「某个形状**唯一**的那一处」切掉 ⇒ 那份形状在语料里一条
        都不剩 ⇒ 形状级的检索也断了。而「每个形状至少留一处」正是那版（「按形状记
        一条」）的保证 ⇒ 覆盖不得比它差。
        """
        class _Level:
            value = "L2"

        class _Result:
            level = _Level()
            passed = False
            message = "数值对不上"
            error_log = ""

            def __init__(self, metrics):
                self.metrics = metrics

        class _Route:
            kind = "numeric"

        identities = [dict(shape_key="A=%dx%d|B=%dx%d" % (index, index, index, index),
                           case_id="c%d" % index, layout="contiguous",
                           origin="correctness_suite") for index in range(25)]
        task = ht.build_task(_declaration())
        contract = freeze_from_task(task)
        run = Path(tempfile.mkdtemp()) / "r"
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"task_id": "T"}), encoding="utf-8")
        knowledge = ht._failure_knowledge(
            run, task, contract, [_Result({"failed_cases": identities})], _Route(),
            "src", WRONG, "mock")
        shapes = {row["shape_key"] for row in knowledge["recorded"]}
        self.assertEqual(ht.MAX_FAILURE_IDENTITIES_PER_ROUND, len(shapes),
                         "截断必须按**形状**去重留 (每个形状一处), 不许全落在同一形状上")


if __name__ == "__main__":
    unittest.main()
