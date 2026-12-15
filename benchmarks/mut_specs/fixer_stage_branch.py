"""`tests/unit/test_fixer_stage_branch.py` 那张变异表的**可执行**形态 (每行带 kill witness)

为什么要在仓里有一份 (而不是一段 /tmp 脚本): 本会话刚撞过一次 —— doc 41 里写的「13 行、13/13」
有两行的锚点在任何文件里都查不到 ⇒ 那个数字不可复现。计数要连着产它的锚点一起存放。

witness 一栏按 doc 57 §二 第 1 条 (arXiv:2609.22220v1 行 246-251) 分两类:
  · behavioral=True 的行 —— 「在哪个具体输入下它真的改变可观察结果」;
  · behavioral=False 的行 —— 今天行为层与原文不可区分, 拦住它的是结构守卫, 于是**不进行为分母**。
    这三行 (M11/M16/M21) 以前和新行为行混在同一个「21/21」里, 那句话把两种完全不同的覆盖
    说成了一种。

跑: python3 -B -m benchmarks.calibration.mutation_calibrate --spec benchmarks/mut_specs/fixer_stage_branch.py
"""
import sys
from os.path import abspath, dirname

_ROOT = dirname(dirname(dirname(abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.calibration.mutation_calibrate import Row  # noqa: E402

FILES = {
    "tpl": "operator_agent/prompts/fixer_repair.md",
    "kdb": "operator_agent/core/kernel_db.py",
    "gate": "operator_agent/core/interface_contract.py",
}

TARGETS = [
    "tests/unit/test_fixer_stage_branch.py",
    "tests/unit/test_prompt_placeholder_contract.py",
    "tests/unit/test_failure_memory.py",
    "tests/unit/test_interface_contract.py",
    "tests/unit/test_kernel_db_persistence.py",
]

ROWS = [
    # ── 第 1 片: 两态 (退让 vs 保持策略) ──
    Row("M4 模板删掉取向占位符", "tpl", "{{stage_directive}}\n", "",
        "任何一次 run() 渲染出的 prompt 里都没有取向段 (值算了没人读, #67 那一族)"),
    Row("M5 模板把取向写成死文字", "tpl", "{{stage_directive}}", "请按最小改动修复。",
        "换输入级别 (L1 vs L2) 后 prompt 不再变 —— 分支失去读者"),
    Row("M6 模板恢复被合写的旧句子", "tpl",
        "以下代码未通过验证。本轮报失败的阶段: {{failure_stage}}",
        "以下代码在编译 (L1) 或功能 (L2) 验证中失败",
        "L1+L3 与 L2 两类输入渲染出同一句话 ⇒ 阶段上报消失"),
    # ── 结构类: 今天行为不可区分, 只有结构守卫杀得掉 ──
    # Stage2 把轮次循环体整段搬进 _run_round (少一层缩进), 这条锚点跟着少 4 格 ——
    # 判据没变, 变的是它盯的那行代码现在住在哪儿。
    # ── 第 2 片: 第三路 interface repair 的整条链 ──
    Row("M17 failure_class_of 取错段", "kdb",
        '    return failure_signature(level, error_text).split("|", 2)[1]',
        '    return failure_signature(level, error_text).split("|", 2)[0]',
        "接口契约失败 ⇒ 分流键变成层级字符串, 第三路不触发"),
    Row("M18 归类词表里那条 marker 删掉", "kdb",
        '    ("签名与之对不上", FAILURE_CLASS_INTERFACE),\n',
        '',
        "门文本送进分类器 ⇒ 归成 TypeError (文本里那句举例外), 第三路与复发门的桶一起变"),
    Row("M19 门改文案一个字", "gate",
        '"kernel() 签名与之对不上 —— 真跑起来必然抛 "',
        '"kernel() 签名与它对不上 —— 真跑起来必然抛 "',
        "真门产出的文本不再命中词表 ⇒ 第三路哑掉 (这条同时证明词表与文案是两份字面量)"),
    Row("M21 只改桶名常量值", "kdb",
        'FAILURE_CLASS_INTERFACE = "interface_mismatch"',
        'FAILURE_CLASS_INTERFACE = "interface_contract"',
        "隔离理由: 生产代码里分流键是单点, 改名两侧一起动 ⇒ 今天行为不可区分; 杀它的是那条把 "
        "`L1|interface_mismatch|-` 整个钉成期望值的用例 —— 桶名已写进已入库记录 id "
        "(`cx-{task}:{signature}`), 改名会让历史与新归类分家 (CHECKLOG I20)",
        False),
]

#: 2026-12-08：旧内层循环退役 —— 指向 cond, fixer 的变异行已删除（源文件不存在了，
#: 变异无法再施加）。同一张表里其余指向活文件的行保留。
#: 2026-12-08：目标用例已随旧内层循环退役删除：tests/unit/test_fixer.py
