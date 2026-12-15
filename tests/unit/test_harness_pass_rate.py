"""成功率量具的聚合逻辑离线标定

这一组不碰 GPU、不碰网络, 只用假记录验 `aggregate()` / `format_report()`。
理由是本项目反复踩的那一条 (doc 46): **判据方向写反时, 量具明明看见了信号却报「看不见」**,
而一份坏掉的报表会打印出很像样的百分数。真机跑一轮很贵, 所以聚合逻辑必须能离线验。

每条用例都尽量做成**方向检查**: 断言「两种相反的输入给出两种相反的输出」,
而不是只断言某一个具体数字 —— 后者在判据整体失效时也可能碰巧成立。
"""
import ast
import json
import unittest
from pathlib import Path

from benchmarks.drivers.harness_pass_rate import (MIN_DENOM, aggregate, compare_runs,
                                          cost_from_metadata, device_record,
                                          fisher_exact, first_pass_round,
                                          format_comparison, format_report,
                                          min_detectable_delta, record_rounds,
                                          required_runs_per_arm, threshold_curve)
from operator_agent.core.backend_caps import Cap
from tests.backend_fakes import DeclaredFakeBackend
from operator_agent.execute.llm_client import CostTracker
import inspect

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID, DEGRADED, UNINFO = "valid", "degraded", "uninformative"


def _round(n, l1=True, l2=None, l3=None, validity=None, speedup=None, action="optimize",
           signature=None, duplicate_of=None, recipes=(), candidates=0, l2_runs=1):
    """造一轮血缘记录。l2/l3 为 None 表示「没走到这一级」(键不存在, 不是 False)

    键集合必须与 Conductor 真写进 `iteration_history` 的一致 ——
    `TestLineageIsNotWhitelisted.test_the_fixtures_cover_every_real_key`
    会去 `app/conductor.py` 的 AST 里核对, 所以这里少写一个键就会红。
    """
    lv = {"L1": l1}
    if l2 is not None:
        lv["L2"] = l2
    if l3 is not None:
        lv["L3"] = l3
    return {"round": n, "action": action, "all_passed": all(lv.values()),
            "levels_passed": lv, "measurement_validity": validity,
            "gflops": None, "speedup": speedup, "recipes_applied": list(recipes),
            "candidate_signature": signature, "duplicate_of": duplicate_of,
            # P1-1 成本记账两键。默认值 = 单候选生成轮 (没触发选择, 真机 L2 一次):
            # 聚合逻辑不消费它们, 但**键必须在** —— 这就是上面那条守卫要的。
            "generation_candidates": candidates, "real_l2_runs": l2_runs,
            # 资格位与永久后果 (§14-9 对照实验的原料)。同样: 聚合不消费, 键必须在。
            "eligibility": None,
            # §12 / Stage 3: 这一轮的候选如果是模板点产出的, 身份与「怎么选的」一起进
            # 血缘 (代码型轮为 None)。聚合逻辑不消费它, 但键必须在 —— 与上面那条守卫
            # 同一理由 (它是「产物里的键集合」的一部分, 少写一个就红)。
            "template_selection": None,
            # 这一轮的回报记到哪个臂头上 (模板点去重键 / tiling 三元组 / None)
            "bandit_arm": None,
            # §21: 这一轮的 Agent 动作与裁决 (含七条独立检查逐条的结论与覆盖率)。
            # 聚合逻辑不消费它, 但键必须在 —— 与上面几行同一条纪律。
            "agent_action": None,
            # §21.3: 这一轮的修复提示里有没有注入那一段结构化证据 (注入留痕)。
            "fix_evidence": None,
            # §21.1 生产者侧 (接线后新增的两格): 这一轮的动作是哪来的（模型交的信封 /
            # harness 拼的）与修复那一步的询问留痕。聚合逻辑不消费它们, 但键必须在 ——
            # 与上面几行同一条纪律 (这条守卫就是靠它抓到「假血缘比真血缘少键」)。
            "action_envelope": None, "fix_action": None,
            # §10.3: 这一轮的选择 (模式/抽签/分数/顺序) 与它花的预算相位, 以及分母原料
            "selection": None, "phase": None, "measurement_wall_s": None,
            # §10.4: 覆盖判定 (轮首 append、轮中后填的空 dict —— 真实运行里也是这个形状)
            "coverage": {},
            "permanent_effects": {"best_updated": False, "recipes_disabled": [],
                                  "stagnation_counted": False}}


def _run(rounds, final=None, admitted=False, reason="", tokens=100, usd=0.01,
         wall=10.0, ok=True, error=None, calls=7, sampling=None):
    if final is None:
        final = bool(rounds) and any(r["all_passed"] for r in rounds)
    rtp, via = first_pass_round(rounds) if final else (None, None)
    return {"case": "c", "kernel_type": "matmul", "shape": [8, 8, 8],
            "ok": ok, "error": error, "rounds": rounds,
            "final_all_passed": final, "rounds_to_pass": rtp, "passed_via": via,
            "admitted": admitted, "admit_reason": reason,
            "tokens": tokens, "cost_usd": usd, "llm_calls": calls,
            # 少这个键就会红 (上面那条白名单守卫) —— None 表示「这次运行没产出账本」
            "llm_sampling": sampling, "wall_s": wall}
















class TestCostKeysMatchTheRealTracker(unittest.TestCase):
    """成本那一行曾经安静地全报 $0.0: 读的是 `cost_usd`, 真键名是 `total_cost_usd`

    540114 tokens 配 0 美元, 看起来像「自建端点不要钱」, 实际上是键名读错。
    这类错不会让任何断言变红 —— 所以守卫直接对着**真的** `CostTracker.summary()` 查键。
    """

    def test_the_keys_we_read_exist_in_the_real_summary(self):
        from operator_agent.execute.llm_client import CostTracker
        keys = set(CostTracker().summary())
        for k in ("total_tokens", "total_cost_usd", "total_calls"):
            self.assertIn(k, keys, f"账单摘要里没有 {k} —— 量具读到的会是默认值 0")

    def test_cost_is_extracted_not_defaulted_to_zero(self):
        meta = {"llm_cost": {"total_calls": 7, "total_tokens": 1234,
                             "total_cost_usd": 0.5678}}
        self.assertEqual((1234, 0.5678, 7), cost_from_metadata(meta))

    def test_missing_metadata_is_zero_but_not_a_crash(self):
        self.assertEqual((0, 0.0, 0), cost_from_metadata(None))
        self.assertEqual((0, 0.0, 0), cost_from_metadata({}))






def _dict_keys_in(source, required):
    """在 source 的 AST 里找出「键集合包含 required 的那个字典字面量」, 返回它的键集合们

    用来把测试里的假记录**钉在真代码上**: 手抄一遍键名, 抄的那一刻就准, 之后就开始漂。
    """
    hits = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Dict):
            continue
        keys = {k.value for k in node.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)}
        if required <= keys:
            hits.append(keys)
    return hits


def _real_lineage_keys():
    src = (REPO_ROOT / "operator_agent" / "app" / "conductor.py").read_text(encoding="utf-8")
    hits = _dict_keys_in(src, {"round", "action", "all_passed"})
    if len(hits) != 1:
        raise AssertionError(f"conductor 里认出 {len(hits)} 处血缘字典, 这条守卫的前提变了")
    return hits[0]








class TestOldPayloadStillRenders(unittest.TestCase):
    def test_a_report_replayed_from_an_older_run_does_not_crash(self):
        """`output/harness/20260928_174223/pass_rate.json` 是修缺陷之前落的盘

        它没有 `passed_via` / `llm_calls`, 轮记录里也没有 `candidate_signature`。
        「落原始记录以便离线重算」这个设计只有在**旧记录仍能被新报表读**的时候才算数,
        所以缺键必须降级成看得见的「(未记)」与「测不到」, 而不是 KeyError。
        """
        old = [{"case": "layernorm#2", "ok": True, "error": None,
                "rounds": [{"round": 1, "action": "generate", "all_passed": False,
                            "levels_passed": {"L1": False},
                            "measurement_validity": None, "gflops": None,
                            "speedup": None},
                           {"round": 2, "action": "fix", "all_passed": True,
                            "levels_passed": {"L1": True, "L2": True, "L3": True},
                            "measurement_validity": VALID, "gflops": 900.0,
                            "speedup": 1.0711}],
                # 缺陷 1 的现场: 任务过了, 但旧口径排除 `fix` 轮 ⇒ rounds_to_pass 是 None
                "final_all_passed": True, "rounds_to_pass": None,
                "admitted": True, "admit_reason": "",
                "tokens": 22355, "cost_usd": 0.0, "wall_s": 104.5}
               for _ in range(MIN_DENOM)]
        agg = aggregate(old)
        text = format_report(agg)
        self.assertIn("(未记)", text)
        self.assertIn("测不到", text)
        self.assertIn(str(22355 * MIN_DENOM), text)   # 成本仍按次求和
        self.assertIn("0 次调用", text)               # 旧记录没有 llm_calls ⇒ 0, 不是崩溃
        # 缺陷 1 的形状: 4 次运行都成功, 而 rounds-to-pass 的样本数是 0
        self.assertEqual((MIN_DENOM, MIN_DENOM), agg["task_success"])
        self.assertFalse(agg["rounds_to_pass"])


if __name__ == "__main__":
    unittest.main()




def _backend(caps=(), gpu=None, override=True):
    """一个能控制「实际用哪张卡」的假件

    `override=False` 走基类那个 `selected_gpu` (返回 None), 用来验「后端压根不固定卡」
    这一态 —— 它必须由**基类**回答, 不是由假件忘记覆盖来回答。
    """
    if not override:
        return DeclaredFakeBackend(caps=caps, label="FakeBackend")

    class _Pinned(DeclaredFakeBackend):
        @property
        def selected_gpu(self):
            return gpu

    return _Pinned(caps=caps, label="FakeBackend")


class TestReportedDeviceComesFromBackend(unittest.TestCase):
    """#52: 报表里的「跑在哪张卡」必须来自执行侧, 不是本地环境变量

    旧写法是 `"gpu": os.environ.get("OPERATOR_AGENT_GPU", "(未固定)")` —— 读的是用户**想**的卡,
    而 `SSHExecutor` 从不读那个变量 (它在本进程自动挑一张最闲的卡, 再把选中的号下发给远端)。
    第一份基线里那句「GPU 2 起跑」因此无法确认是报表值还是 runner 日志值 (实际是 GPU 7)。
    """

    def test_the_backend_wins_over_the_environment(self):
        """已知会被看见的信号: 两个来源给两个答案, 记录里必须是执行侧那个"""
        rec = device_record(_backend(caps={Cap.GPU_PINNING}, gpu=7),
                            env={"OPERATOR_AGENT_GPU": "2"})
        self.assertEqual(7, rec["gpu"])
        self.assertEqual("GPU 7", rec["state"])
        self.assertEqual("2", rec["requested_env"])
        self.assertTrue(rec["conflicts"], "用户想 2、实际 7 —— 这必须响, 不能静默换卡")

    def test_direction_is_right_not_just_a_value(self):
        """反向: 反过来设 (env=7、实卡=2) 时记录跟着变成 2, 而不是仍写 7"""
        rec = device_record(_backend(caps={Cap.GPU_PINNING}, gpu=2),
                            env={"OPERATOR_AGENT_GPU": "7"})
        self.assertEqual(2, rec["gpu"])
        self.assertTrue(rec["conflicts"])

    def test_matching_values_are_not_a_conflict_but_still_come_from_the_backend(self):
        rec = device_record(_backend(caps={Cap.GPU_PINNING}, gpu=7),
                            env={"OPERATOR_AGENT_GPU": "7"})
        self.assertFalse(rec["conflicts"])
        self.assertEqual("backend.selected_gpu", rec["source"])

    def test_no_env_var_means_no_conflict(self):
        rec = device_record(_backend(caps={Cap.GPU_PINNING}, gpu=7), env={})
        self.assertFalse(rec["conflicts"])
        self.assertIsNone(rec["requested_env"])

    def test_a_backend_without_pinning_is_not_reported_as_unpinned(self):
        """「没有固定卡号这件事」与「本来该固定但这轮没解析出来」不许共用一个字符串"""
        rec = device_record(_backend(caps=(), gpu=None, override=False), env={})
        self.assertIsNone(rec["gpu"])
        self.assertIn("不具备", rec["state"])
        self.assertNotIn("未固定", rec["state"])

    def test_declared_pinning_but_unresolved_is_its_own_state(self):
        rec = device_record(_backend(caps={Cap.GPU_PINNING}, gpu=None), env={})
        self.assertIn("远端自动选择", rec["state"])

    def test_the_three_states_are_mutually_distinguishable(self):
        states = {
            device_record(_backend(caps={Cap.GPU_PINNING}, gpu=7), env={})["state"],
            device_record(_backend(caps={Cap.GPU_PINNING}, gpu=None), env={})["state"],
            device_record(_backend(caps=(), override=False), env={})["state"],
        }
        self.assertEqual(3, len(states), f"三态塌成了 {states}")

    def test_record_is_json_serialisable(self):
        """这条数据要落进 `pass_rate.json` —— 不可序列化会在落盘那一步毁掉整份报表"""
        json.dumps(device_record(_backend(caps={Cap.GPU_PINNING}, gpu=3),
                                env={"OPERATOR_AGENT_GPU": "3"}))


def _env_lookup_sites(source: str) -> list:
    """哪个函数在读 `OPERATOR_AGENT_GPU` 这个环境变量

    ⚠️ 判据必须比「字面上的 `os.environ.get(...)`」宽一层: 真代码里 `device_record` 收的是
    `env=None → os.environ` 这个默认参数, 所以它写的是 `env.get(...)`。只认前一种写法的扫描器
    会对**真代码返回空集**, 于是那条守卫就变成恒真的绿 —— 这是「守卫空转」的镜像形态:
    不是解析区域找错, 而是解析的写法比被测代码窄。这里认任何 `.get("OPERATOR_AGENT_GPU")`
    (接收者是 `Name` 或 `os.environ`), 两种写法都漏不掉。
    """
    out = []
    for fn in [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]:
        for node in ast.walk(fn):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "get"
                    and isinstance(node.func.value, (ast.Name, ast.Attribute))
                    and node.args and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == "OPERATOR_AGENT_GPU"):
                out.append(fn.name)
    return out


class TestReportNeverReadsTheEnvForTheDevice(unittest.TestCase):
    """源码级守卫: 那个环境变量的读取只能活在 `device_record` 里当**对照**, 不能当来源"""

    def test_only_device_record_reads_it(self):
        source = (REPO_ROOT / "benchmarks" / "drivers" / "harness_pass_rate.py").read_text(
            encoding="utf-8")
        self.assertEqual(["device_record"], _env_lookup_sites(source),
                         "又有一处把本地环境变量当成了实际用卡")

    def test_the_scanner_is_not_vacuous(self):
        """两种写法都要认: 直接读 `os.environ`, 以及经过一个指向它的局部别名"""
        synthetic = (
            "import os\n"
            "def device_record(b, env=None):\n"
            "    env = os.environ if env is None else env\n"
            "    return env.get(\"OPERATOR_AGENT_GPU\", \"\")\n"
            "def main():\n"
            "    return {\"gpu\": os.environ.get(\"OPERATOR_AGENT_GPU\", \"(未固定)\")}\n"
        )
        self.assertEqual(["device_record", "main"], _env_lookup_sites(synthetic))


# ─── 判变化: Fisher / 样本量 / 门槛扫描 / A-B 判决 ───────────────
# 这一组对应 doc 48 §六B 那次亲自差点判错的现场: 任务级 5/6 → 3/6 看起来「掉了一半」,
# 而 Fisher 双侧 p = 0.545。报表若只印两个百分数, 读者会自己做出错误判决。

class TestFisherExactMatchesTheKnownAnswer(unittest.TestCase):
    def test_5_of_6_versus_3_of_6_is_the_reading_from_doc_48(self):
        """doc 48 §六B 的已知答案: p ≈ 0.545 —— 公式方向写反会撞红这一条"""
        p = fisher_exact(5, 6, 3, 6)
        self.assertAlmostEqual(0.545454, p, places=5,
                               msg="5/6 vs 3/6 的 Fisher 双侧 p 不再是 doc 48 那个 0.545")

    def test_total_separation_is_small_and_symmetric(self):
        p_fwd = fisher_exact(10, 10, 0, 10)
        p_rev = fisher_exact(0, 10, 10, 10)
        self.assertLess(p_fwd, 0.001, "10/10 vs 0/10 居然判不出差异")
        self.assertAlmostEqual(p_fwd, p_rev, places=9,
                               msg="换臂之后 p 变了 —— Fisher 不是对称的")

    def test_identical_tables_give_one(self):
        self.assertAlmostEqual(1.0, fisher_exact(5, 10, 5, 10), places=9)

    def test_one_difference_on_tiny_samples_stays_large(self):
        """1/2 vs 0/2 的 p 必须很大 —— 这是「n 小就该判不出」的最小复现"""
        self.assertGreater(fisher_exact(1, 2, 0, 2), 0.4)

    def test_illegal_tables_are_refused_not_clamped(self):
        for bad in ((-1, 5, 0, 5), (3, 2, 0, 5), (0, 0, 1, 1), (1, 5, 1, 0)):
            with self.assertRaises(ValueError):
                fisher_exact(*bad)


class TestPowerMathIsMonotoneAndHonest(unittest.TestCase):
    def test_smaller_delta_needs_more_runs(self):
        n_wide = required_runs_per_arm(0.5, 0.30)
        n_tight = required_runs_per_arm(0.5, 0.10)
        self.assertGreater(n_tight, n_wide,
                           "分辨更小的差却要更少样本 —— 公式反了")

    def test_more_runs_can_see_smaller_deltas(self):
        d6 = min_detectable_delta(6)
        d36 = min_detectable_delta(36)
        self.assertGreater(d6, d36, "样本变多反而说能分辨的差变大了")
        # 6 次运行分辨不出 30pp —— 正是 doc 48 那次 5/6→3/6 的处境
        self.assertGreater(d6, 0.30)

    def test_detectable_delta_covers_the_30pp_target_near_the_rough_estimate(self):
        """粗算 n≈20/臂 (doc 48) 的位置上, 量程应当已经不大于 40pp; 36/臂 才够 30pp"""
        self.assertLessEqual(min_detectable_delta(36), 0.30 + 1e-9)
        self.assertGreater(min_detectable_delta(20), 0.30)

    def test_required_n_rejects_impossible_inputs(self):
        for bad in dict(p_a=0.0, delta=0.3), dict(p_a=0.5, delta=0.0), dict(p_a=1.5, delta=0.1):
            with self.assertRaises(ValueError):
                required_runs_per_arm(**bad)

    def test_swap_direction_does_not_flip_sample_size(self):
        """要分辨「变好 30pp」和「变差 30pp」用的是方差更大的那一侧, 结果对称"""
        self.assertEqual(required_runs_per_arm(0.2, 0.3), required_runs_per_arm(0.8, 0.3))








class TestKnownAnswerOnTheTwoRealBaselines(unittest.TestCase):
    """拿 doc 48 §六B 那两份真机报表当已知答案: 判决必须是「判不出」"""

    def test_the_two_saved_baselines_do_not_claim_a_regression(self):
        root = REPO_ROOT / "output" / "harness"
        paths = sorted(root.glob("*/pass_rate.json"))
        if len(paths) < 2:
            self.skipTest("本地没有两份真机基线")
        a = json.loads(paths[0].read_text(encoding="utf-8"))
        b = json.loads(paths[1].read_text(encoding="utf-8"))
        cmp = compare_runs(a.get("runs") or [], b.get("runs") or [],
                           meta_a={"git_head": a.get("git_head")},
                           meta_b={"git_head": b.get("git_head")})
        # 5/6 → 3/6, Fisher p ≈ 0.545
        self.assertEqual("underpowered", cmp["verdict"])
        self.assertAlmostEqual(0.545454, cmp["task_success"]["p_value"], places=4)
        self.assertEqual(5, cmp["task_success"]["a"][0], "A 是更早那份基线 (5/6)")
        self.assertEqual(3, cmp["task_success"]["b"][0], "B 是更晚那份 (3/6)")
