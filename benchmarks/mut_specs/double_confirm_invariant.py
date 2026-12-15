"""§3.5「长期记忆的独立确认」不变量那张变异表的**可执行**形态

靶子是 `tests/unit/test_spine_wiring.py::TestTheDoubleConfirmationIsAnInvariant`（四条行为守卫
+ 一条源码守卫）与 `tests/unit/test_kernel_db_persistence.py`（那条门的结果决定落盘的线）。

为什么单独一张表: 这一片修的是「**默认关的安全装置等于不存在**」那类缺陷 (CHECKLOG I79)，
而这类缺陷的特点是**守卫会把错的行为钉成正确行为** —— 翻转前有三条用例正在断言
「默认不强制两次确认」。所以这张表要能同时证明两件事:
  · 不变量真的在链路上（把生产者挂回开关后面 / 判据侧关掉 ⇒ 必红）;
  · 它真的**没有开关**（把构造参数加回来 / 加一行环境变量 ⇒ 必红, 后者只有源码守卫杀得掉）。

witness 一栏按 doc 57 §二 第 1 条分两类:
  · behavioral=True —— 有**具体输入或条件**让这次改动能被观察到;
  · behavioral=False —— 今天在行为层与原文不可区分（没有人会去设那个环境变量），
    拦住它的只可能是源码守卫。

⚠️ `requires_remeasure` 这个判据参数**不是**产品开关: 它只服务 §14-9 的消融臂, docstring
明文"不许接到配置文件/环境变量/命令行/任务字段上"。所以 M2 打的是**生产调用点**, 不是
判据的默认值 —— 默认值那一栏今天在生产路径上根本走不到 (恒传 True)。

跑: python3 -B -m benchmarks.calibration.mutation_calibrate --spec benchmarks/mut_specs/double_confirm_invariant.py
"""
import sys
from os.path import abspath, dirname

_ROOT = dirname(dirname(dirname(abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.calibration.mutation_calibrate import Row  # noqa: E402

FILES = {
    "confirm": "operator_agent/core/confirm.py",
}

TARGETS = [
    "tests/unit/test_spine_wiring.py",
    "tests/unit/test_kernel_db_persistence.py",
]

ROWS = [
    Row("M4 「没有重测就当过了」(判据反向)", "confirm",
        "    if remeasure is None:\n"
        "        return False, \"没有独立重测: 永久结论需要两次确认 (设计 §10.5-4)\"",
        "    if remeasure is None:\n"
        "        return True, \"没有独立重测也放行（变异）\"",
        "**具体输入**: 一份过了前两道门、但没有 `remeasure` 的产物 ⇒ "
        "`test_it_refuses_without_a_remeasure` 红; 同一条也把 "
        "`test_constructor_without_remeasure_refuses` 拉下水"),
]

#: 2026-12-08：旧内层循环退役 —— 指向 cond 的变异行已删除（源文件不存在了，
#: 变异无法再施加）。同一张表里其余指向活文件的行保留。
