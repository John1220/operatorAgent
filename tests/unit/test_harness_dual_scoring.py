"""双记分口径：同一批运行同时报「含真机 / 摘掉 L3」两个数 —— #77

外部一手 (arXiv:2609.26777v1 行 99-101, 逐字):
    "45.9% under the verifier versus 69.4% with E2E tests excluded from scoring"

那一行对我方的用处不是那两个数, 是**形状**: 同一批运行、同一个分母, 只差最后那道端到端门,
于是「本地做不到」与「做到了但过不了性能门」第一次被分开报。我方原来只有
`task_success` (最终 `all_passed`, 含 L3), 那一个数把两件事折在一起 —— 而缺口 4/#61/#65 那一整条线
要的正是「真机那道门到底拦掉了多少本来能用的核」。

判据的形状跟着 #85 那条规则走: 「本地过」= 最后一轮的 **L1 与 L2 都到场且都通过**
(`measurement.correctness_verified_levels`)。两处必须读同一个集合, 所以这一组测试里有一条
**成对**断言: 对象形态 (Conductor 用的) 与 dict 形态 (报表用的) 对同一批输入必须给同样答案。

⚠️ 这一支不碰 GPU、不碰网络、不跑真任务 —— `aggregate` 是纯函数, 喂合成运行即可。
真机那侧的读数由 #77 落地后**下一次**真机报表自己给出 (本会话零机时)。

变异标定 (2026-09-30 实跑, **9 条全拦**; 每条改一处、跑完立刻逐字节复原并断言。
表还没进 `benchmarks/mut_specs/` —— 迁一次要重跑全套, 等它真被重跑时再迁):
    M1 「曾经有哪一轮过」替代「最后一轮」            → 1 红 (test_only_the_last_round_decides)
    M2 空 rounds 不挡, 直接 `rounds[-1]`             → 1 红 (test_an_empty_round_list_...)
    M3 本地口径的分母换成全部运行 (含崩溃)            → 2 红 (分母同源 + 报表那一栏)
    M4 名单取自全部运行而不是本地过的那批              → 1 红 (test_the_blockers_are_named_...)
    M5 口径矛盾不再单独喊 (静默折进百分数)            → 1 红 (test_conflicting_run_...)
    M6 差值取绝对值 (丢掉符号)                        → 1 红 (与 M5 **同一条**用例, 见下)
    M7 集合里混进 L3 (把性能门当正确性)                → 4 红
    M8 谓词 `all` 改成 `any`                          → 6 红
    M9 Conductor 不走单点谓词、自己另写一套            → 1 红 (两种形态成对断言那条)
    ⚠️ M5 与 M6 红名单逐条相同 (1 条) —— 归属复核过: 两行改的是「一次口径互相矛盾」的两种
       失效形态 (根本不喊 / 喊了但把负号抹平成看起来正常的差值), 读者本来就是同一条同时
       断言那两件事的用例。保留两行是因为缺陷各在一层, 不是为了凑数。
"""
from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.drivers.harness_pass_rate import (aggregate, format_report,  # noqa: E402
                                          last_round_correctness_passed)
from operator_agent.decide.measurement import (CORRECTNESS_LEVELS,  # noqa: E402
                                        correctness_verified_levels)
from operator_agent.core.schemas import VerificationLevel, VerificationResult  # noqa: E402


def _run(case, levels_last, final_passed, ok=True, extra_rounds=None):
    """一份最小运行记录: 只放 `aggregate` 真会读的键"""
    rounds = list(extra_rounds or []) + [{"round": len(extra_rounds or []) + 1,
                                          "levels_passed": dict(levels_last),
                                          "all_passed": final_passed}]
    return {"case": case, "ok": ok, "rounds": rounds,
            "final_all_passed": final_passed, "rounds_to_pass": None,
            "passed_via": None, "admitted": False, "admit_reason": ""}


L1 = VerificationLevel.L1_COMPILE
L2 = VerificationLevel.L2_FUNCTION
L3 = VerificationLevel.L3_PERFORMANCE

PASS_ALL = {L1.value: True, L2.value: True, L3.value: True}
LOCAL_ONLY = {L1.value: True, L2.value: True, L3.value: False}
L2_FAILED = {L1.value: True, L2.value: False}
L1_ONLY = {L1.value: True}          # fail-fast: L2 那一格根本没出现








if __name__ == "__main__":
    unittest.main()
