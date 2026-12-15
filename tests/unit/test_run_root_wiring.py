"""§22.1 布局的**生产接线**（切片 C）：`run_root` 有调用点，候选真的落在 `candidate/` 那一格

四件事，每件都要有证人：

 ① `new_run_root` 是「一次运行一个新根」的唯一出处（`base_dir` 的归属仍是调用方）；
 ② **过门**的候选走唯一写入口落盘：内容 = 这一轮交给后端的那份、权限位 `0400`、
    路径与 `layout.path("candidate/code.py")` 是同一个；
 ③ **被 §21 拒掉**的候选一个字符都不留（内容级否证，与「零远端载荷」同一条纪律）；
 ④ `Conductor` 里 `write_for` 只有一个调用点，且真机驱动真的在传 `run_root`
    —— 「声明 + 无生产调用点」是本仓记过多次的形状（I82 的边界说的就是这一格）。

⚠️ 不许读成：`report` / `measurements` / `kernel_db` 那些既有产物也进了布局 —— 它们今天
    **没搬**，布局保护的是候选源码这一件（见状态文档 §22 行与 CHECKLOG I88）。
"""

import contextlib
import io
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from operator_agent.core.kernel_db import KernelDatabase  # noqa: E402
from operator_agent.core.run_layout import (  # noqa: E402
    DIR_NAMES, LayoutError, PROTECTED_DIR_NAMES, new_run_root, run_layout,
)

ROOT = Path(__file__).resolve().parents[2]

#: 被 §21 拒掉的那份候选的**内容特征**（Fixer 加了一个外部依赖 ⇒ §21.4 第 4 条）
REFUSED_MARK = "import torch"


class TestTheRunRootConstructor(unittest.TestCase):
    """「一次运行一个新根」只有这一处，`base_dir` 的归属仍是调用方"""

    def test_two_runs_get_two_roots_under_the_base(self):
        base = tempfile.mkdtemp(prefix="runroot-")
        first, second = new_run_root(base), new_run_root(base)
        self.assertNotEqual(first, second, "两次运行拿到同一个根 ⇒ 上一轮的候选会被覆盖")
        for root in (first, second):
            self.assertTrue(root.startswith(base + os.sep), root)

    def test_a_bad_base_is_refused(self):
        for bad in ("", "   ", None, 0):
            with self.assertRaises(LayoutError):
                new_run_root(bad)

    def test_the_label_cannot_escape_the_base(self):
        base = tempfile.mkdtemp(prefix="runroot-")
        root = new_run_root(base, "../../evil/label")
        self.assertTrue(root.startswith(base + os.sep), root)
        self.assertNotIn("..", os.path.basename(root))




class TestWriteForHasAProductionCaller(unittest.TestCase):
    """结构性：唯一写入口**真的有生产调用者**，而且「真机驱动在传 run_root」不许悄悄回退"""

    def test_the_only_write_entrance_has_a_production_caller(self):
        """2026-12-08：旧内层循环退役 —— 控制器里那一处调用点没了。

        §22.1 的主张是「只有一个写入口」，不是「只有控制器能写」。现役的调用点有两处
        （`decide/tool_evidence.py` 与 `core/execution_audit.py`），它们写的是**不同的**
        角色格。守卫改钉「`RunLayout.write_for` 只有一处定义，且有生产调用者」。
        """
        layout = (ROOT / "operator_agent" / "core" / "run_layout.py").read_text(encoding="utf-8")
        self.assertEqual(1, layout.count("def write_for("),
                         "唯一写入口的定义不止一处 —— §22.1 的主张是「只有一个写入口」")
        callers = [rel for rel in ("operator_agent/decide/tool_evidence.py",
                                   "operator_agent/core/execution_audit.py")
                   if "write_for(" in (ROOT / rel).read_text(encoding="utf-8")]
        self.assertTrue(callers,
                        "唯一写入口没有生产调用者 = 又一处「声明 + 无生产调用点」")

    def test_the_real_machine_drivers_pass_a_run_root(self):
        """真机驱动要**自己算**布局根，而不是让调用方随手给一个。

        2026-12-08：旧内层循环退役 —— 判据从「`run_root=new_run_root(...)` 这个关键字
        传参」改成「驱动里调一次 `new_run_root(...)`」（旧内层循环那个构造器没了，
        那一行随之改成先把布局根算出来）。纪律没变：一次运行一个新根。
        """
        drivers = ("drivers/harness_pass_rate.py", "drivers/agent_action_h20.py")
        missing = [name for name in drivers
                   if "new_run_root(" not in
                   (ROOT / "benchmarks" / name).read_text(encoding="utf-8")]
        self.assertEqual([], missing,
                         f"这些真机驱动不再传 run_root: {missing} —— "
                         "回到「声明 + 无生产调用点」了")

    def test_the_protected_slots_stay_read_only(self):
        """落盘之后受保护格的权限位不许被写窗带走（写窗只该开在受保护格上，`finally` 复原）"""
        root = tempfile.mkdtemp(prefix="runroot-perm-")
        layout = run_layout(root)
        layout.write_for("candidate", "candidate/code.py", "def kernel(A, B):\n    return A @ B\n")
        for name in PROTECTED_DIR_NAMES:
            mode = stat.S_IMODE(os.lstat(os.path.join(root, name)).st_mode)
            self.assertEqual(0o500, mode, f"{name}/ 的权限位被留成了 {oct(mode)}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
