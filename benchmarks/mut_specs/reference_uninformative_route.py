"""`tests/unit/test_reference_uninformative_route.py` 那张变异表的**可执行**形态 (#94 第 2 片)

与另两张 (`fixer_stage_branch.py` / `llm_sampling_knobs.py`) 同一个理由: 计数要连着产它的
锚点一起存放, 否则文档里那个「N/N」不可复现 (doc 41 的「13 行、13/13」有两行锚点查不到)。

witness 一栏按 doc 57 §二 第 1 条 (arXiv:2609.22220v1 行 246-251) 分两类:
  · behavioral=True —— 存在一个具体输入让这次改动能被观察到;
  · behavioral=False —— 今天在行为层与原文不可区分, 拦住它的是结构守卫, **不进行为分母**。
    本片有 M12 (只改桶名的值) 与 M13 (写库侧换成自己正则) 两行是这一类。
      M12 的先例是 `fixer_stage_branch.py` 的 M21 —— 桶名会被写进已入库记录 id
      (`cx-{task_id}:{signature}`), 「收成单点」只覆盖产它的那一半代码, 名字一旦被写进
      别的事实就不再是自由重构 (CHECKLOG I19/I20 那两次「只数产者、没数读者」)。

跑: python3 -B -m benchmarks.calibration.mutation_calibrate --spec benchmarks/mut_specs/reference_uninformative_route.py

⚠️ 这张表的靶子是**判决侧接上了没有**, 不是「坏参考被修好了」。后者是 #95 (任务准入要过
参考解自证可达那道门), 不在这一片。
"""
import sys
from os.path import abspath, dirname

_ROOT = dirname(dirname(dirname(abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.calibration.mutation_calibrate import Row  # noqa: E402

FILES = {
    "kdb": "operator_agent/core/kernel_db.py",
    "ver": "operator_agent/decide/verifier.py",
}

TARGETS = [
    "tests/unit/test_reference_uninformative_route.py",
    "tests/unit/test_fixer_stage_branch.py",
    "tests/unit/test_failure_memory.py",
    "tests/unit/test_reference_nonfinite.py",
    "tests/unit/test_kernel_db_persistence.py",
]

ROWS = [
    # ── 第 1 层: 分类器认得出那道门产的那句话 (两份字面量) ──
    Row("M1 词表里那条 marker 删掉", "kdb",
        '    ("本级判不出", FAILURE_CLASS_REFERENCE),\n',
        '',
        "门原文送进分类器 ⇒ 归成 unknown, 第四路与那两条写库守卫全部不触发"),
    Row("M2 门改措辞 (词表与文案脱钩)", "ver",
        'f"本级判不出, 这不是候选错; 该查的是 reference_source',
        'f"本级没有可比对象, 这不是候选错; 该查的是 reference_source',
        "真门产出的文本不再命中词表 ⇒ 夹具那条 `test_the_gate_still_owns_the_producer_side` "
        "红, 且整条分流哑掉 (与 fixer_stage_branch 的 M19 同一条纪律的另一侧)"),
    # ── 第 2 层: 取向分得到这一类 ──
    # ── 第 3 层: 错误段不再给处方 ──
    # ── 第 4 层: 语料不写 + 挡掉的量看得见 ──
    Row("M12 排除集合退回只挡 infra", "kdb",
        '_NOT_KERNEL_CLASSES = ("infra_no_baseline", FAILURE_CLASS_REFERENCE)',
        '_NOT_KERNEL_CLASSES = ("infra_no_baseline",)',
        "从文件重放回来的坏参考记录重新变成可注入的教训 (`usable()` 那条类别门放行)"),
    Row("M13 只改桶名的值 (改名)", "kdb",
        'FAILURE_CLASS_REFERENCE = "reference_uninformative"',
        'FAILURE_CLASS_REFERENCE = "reference_no_object"',
        "隔离理由: 分流键与签名都读同一个常量 ⇒ 今天行为不可区分; 杀它的是把 "
        "`L2|reference_uninformative|-` 整串钉成期望值那条 —— 桶名会被写进已入库记录 id "
        "(`cx-{task_id}:{signature}`), 改名会让历史与新归类分家 (CHECKLOG I19/I20 同族)",
        False),
]

#: 2026-12-08：旧内层循环退役 —— 指向 cond, fix 的变异行已删除（源文件不存在了，
#: 变异无法再施加）。同一张表里其余指向活文件的行保留。
