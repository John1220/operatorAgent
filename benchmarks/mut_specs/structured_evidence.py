"""§21.3 生产者 + §21.4 依赖基线那张变异表的**可执行**形态

靶子是 `tests/unit/test_structured_evidence.py` 与两张既有用例表 (wiring / agent_runtime)。
为什么把计数与产它的锚点放在一起: 文档里的「N/N 拦住」不可复现就等于没有 (I15/I11 那一族)。

witness 一栏按 doc 57 §二 第 1 条分两类:
  · behavioral=True —— 有**具体输入或条件**让这次改动能被观察到 (写清那个输入是什么);
  · behavioral=False —— 今天在行为层与原文不可区分, 拦住它的只可能是结构守卫。

本片里只有 M6 是 structural: `COMPILE_FACT_KEYS` 换成手写子集, 在**今天这台 MockGPU**
上不改变任何一次裁决 (L3 的 metrics 里本来就没这些键), 拦住它的是
`test_the_profiler_whitelist_has_one_source` 那句源码断言 —— 它守的是「名单只有一份」,
不是某一次行为。

⚠️ 本表里有一条是**真机抓到的洞** (M11/M12, CHECKLOG I78): 「新增依赖」的基线若取
patch 的父代, 而父代可能是**上一轮被拒**的那份候选 ⇒ 同一份违规候选第二次提交就过门,
真的上了远端编译 (`benchmarks/drivers/agent_action_h20.py` 第一版实测: 第 3 轮 torch 候选
`L1 PASSED`)。修法与守卫都在表里, 不许再退回去。

跑: python3 -B -m benchmarks.calibration.mutation_calibrate --spec benchmarks/mut_specs/structured_evidence.py
"""
import sys
from os.path import abspath, dirname

_ROOT = dirname(dirname(dirname(abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.calibration.mutation_calibrate import Row  # noqa: E402

FILES = {
    "verifier": "operator_agent/decide/verifier.py",
    "tmpl": "operator_agent/prompts/fixer_repair.md",
}

TARGETS = [
    "tests/unit/test_harness_pass_rate.py",
]

ROWS = [
    # ── §21.3 的生产链路: 开关 / 拼装点 / 留痕 / 模板 ──
    Row("M5 模板里的占位符被删掉", "tmpl",
        "{{structured_evidence}}\n\n",
        "",
        "**具体输入**: 修复轮 ⇒ 证据段根本没地方放 (Conductor 拼了也进不去) ⇒ "
        "`test_the_eight_items_are_in_the_fixers_prompt` 红 —— "
        "证明那个占位符是**承重**的, 不是装饰; "
        "⚠️ 与 M4 的红名单相同 (4 条) —— 同一根通道的两端 (Fixer 传没传 / 模板放不放), "
        "归属已复核: 两条都是「证据到不了 LLM」这一件事"),
    Row("M6 profiler 名单分成两份", "verifier",
        "for k in COMPILE_FACT_KEYS if k in bench",
        "for k in (\"num_warps\", \"num_stages\") if k in bench",
        "**结构守卫**: 今天这台 MockGPU 的 metrics 里没有这些键 ⇒ 行为层不可区分; "
        "`test_the_profiler_whitelist_has_one_source` 那句源码断言红 "
        "(名单两份必然漂: L3 写进 metrics 的与喂给模型的是两套)",
        behavioral=False),
    # ── §21.4 依赖基线的那个洞 (真机抓到) ──
]

#: 2026-12-08：旧内层循环退役 —— 指向 ar, cond, fixer 的变异行已删除（源文件不存在了，
#: 变异无法再施加）。同一张表里其余指向活文件的行保留。
#: 2026-12-08：目标用例已随旧内层循环退役删除：tests/unit/test_structured_evidence.py, tests/unit/test_agent_runtime.py, tests/unit/test_agent_runtime_wiring.py
