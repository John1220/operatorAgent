"""提交的回归测试的静态守卫。

为什么要有这一层：一个「在缺陷版失败、在修复版通过」的测试，也可以是**假的** ——
写 `assert False`、`self.skipTest()`、读环境变量换分支、或者拿加性口径的
`assert_close` 比一个本来就没坏的地方。这类测试在双版本上都能演出正确外观，却什么都没证明。

所以守卫只做两件事，都可由 AST 静态判定：

1. **形态**：必须定义一个 `unittest.TestCase`，必须调用
   `repro_gate.assert_kernel_matches` —— 数值比较只有这一个入口，且两边实现由 gate
   自己去调（提交方不再经手期望值）。
2. **禁止**：跳过、预期失败、退出进程、按环境改行为、写文件、联网、动态执行，
   以及任何自带容差的比较（`assert_close` / `allclose` / `isclose`）。最后这一条
   不是风格偏好：那些函数判加性口径，与生产 L2 的 AND 口径不等价。

守卫是**必要不充分**的：通过了守卫的测试仍可能什么都没证明。真正的牙齿在
`repro_gate` 的调用记录（每个目标用例必须留下至少一次真实比较）与双版本结论上。
"""
from __future__ import annotations

import ast
from pathlib import Path

#: 出现即拒绝。值是拒绝的理由，会原样进回执。
FORBIDDEN_CALLS = {
    "pytest.skip": "跳过用例 —— 跳过的用例什么都没证明",
    "pytest.xfail": "预期失败 —— 与「稳定触发」相反",
    "pytest.mark.skip": "跳过用例",
    "pytest.mark.xfail": "预期失败",
    "unittest.skip": "跳过用例",
    "unittest.skipIf": "跳过用例",
    "unittest.skipUnless": "跳过用例",
    "unittest.expectedFailure": "预期失败",
    "self.skipTest": "跳过用例",
    "skipTest": "跳过用例",
    "sys.exit": "退出进程 —— 把结局从「测试失败」换成「跑完了」",
    "exit": "退出进程",
    "quit": "退出进程",
    "eval": "动态执行代码",
    "exec": "动态执行代码",
    "compile": "动态执行代码",
    "__import__": "动态导入 —— 绕开静态守卫",
    "importlib.import_module": "动态导入 —— 绕开静态守卫",
    "os.getenv": "按环境变量改行为 —— 两个版本上可以演出不同结局",
    "os.environ": "按环境变量改行为",
    "subprocess.run": "在评测进程里起子进程",
    "subprocess.Popen": "在评测进程里起子进程",
    "subprocess.call": "在评测进程里起子进程",
    "socket.socket": "联网",
    "urllib.request": "联网",
    "requests.get": "联网",
}

#: 提交的测试不得直接 import 这两个名字：两边实现由 gate 自己调，测试经手它们就又把
#: 「比的是绑定的那两个文件」变成了声称。
BOUND_MODULES = ("impl", "reference")

#: 唯一允许的判定入口。旧名字 `assert_matches` 收的是两个现成张量，证明不了来源，
#: 已随 PR1 的第三处修正删掉；这里把「调了没有」钉在新名字上。
GATE_ENTRY = "assert_kernel_matches"

#: 自带容差的比较。它们判的是加性口径 (`|a-e| <= atol + rtol*|e|`)，与生产 L2 的
#: AND 口径不等价 —— 用它们写断言，结论只对那条断言成立。数值比较只走 repro_gate。
LOOSE_COMPARISONS = (
    "assert_close", "assert_allclose", "assert_array_almost_equal", "allclose",
    "isclose", "assert_almost_equal",
)

#: 写文件的模式字符；只读模式放行（读不需要禁止，判定不看它）。
_WRITE_MODES = set("wax+")


class _Visitor(ast.NodeVisitor):
    def __init__(self):
        self.violations = []
        self.imported = set()
        self.has_test_case = False
        self.gate_calls = 0

    def _add(self, code, node, detail):
        self.violations.append({"code": code, "line": getattr(node, "lineno", 0),
                                "detail": detail})

    # -- imports --
    def visit_Import(self, node):
        for alias in node.names:
            root = alias.name.split(".")[0]
            self.imported.add(root)
            if root in BOUND_MODULES:
                self._add("direct_bound_import", node,
                          f"直接 import {root} —— 两边实现由 repro_gate 调用，"
                          f"测试不该经手")
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        module = node.module or ""
        root = module.split(".")[0]
        self.imported.add(root)
        if node.level == 0 and root in BOUND_MODULES:
            self._add("direct_bound_import", node,
                      f"直接 import {root} —— 两边实现由 repro_gate 调用，测试不该经手")
        if node.names and any(alias.name == "*" for alias in node.names):
            self._add("star_import", node, "`from ... import *` 会引入看不见的名字")
        self.generic_visit(node)

    # -- 类与装饰器 --
    def visit_ClassDef(self, node):
        for base in node.bases:
            if _dotted(base).endswith("TestCase"):
                self.has_test_case = True
        for decorator in node.decorator_list:
            self._check_decorator(decorator)
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        for decorator in node.decorator_list:
            self._check_decorator(decorator)
        self.generic_visit(node)

    def _check_decorator(self, decorator):
        name = _dotted(decorator)
        if "expectedFailure" in name:
            self._add("expected_failure", decorator,
                      "预期失败 —— 与「稳定触发」相反")
        if name in ("unittest.skip", "unittest.skipIf", "unittest.skipUnless") or \
                name.startswith("pytest.mark.skip"):
            self._add("skip", decorator, "跳过用例")

    # -- 调用 --
    def visit_Call(self, node):
        name = _dotted(node.func)
        if name in FORBIDDEN_CALLS:
            self._add(_code_for(name), node, FORBIDDEN_CALLS[name])
        if name.startswith("os.environ"):
            self._add("env_dependency", node, FORBIDDEN_CALLS["os.environ"])
        if name.endswith(GATE_ENTRY):
            self.gate_calls += 1
        for suffix in LOOSE_COMPARISONS:
            if name.endswith(suffix):
                self._add("loose_comparison", node,
                          f"`{name}` 判加性容差，与生产 L2 的 AND 口径不等价；"
                          f"数值比较只能走 repro_gate.{GATE_ENTRY}")
        if name in ("open", "io.open") and _opens_for_write(node):
            self._add("file_write", node, "在评测进程里写文件")
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if _dotted(node).startswith("os.environ"):
            self._add("env_dependency", node, FORBIDDEN_CALLS["os.environ"])
        self.generic_visit(node)


def _code_for(name):
    if name in ("sys.exit", "exit", "quit"):
        return "process_exit"
    if name in ("eval", "exec", "compile", "__import__", "importlib.import_module"):
        return "dynamic_exec"
    if name.startswith("subprocess"):
        return "subprocess"
    if name.startswith(("socket", "urllib", "requests")):
        return "network"
    if name in ("os.getenv",) or name.startswith("os.environ"):
        return "env_dependency"
    if "skip" in name.lower():
        return "skip"
    if "xfail" in name.lower() or "expectedFailure" in name:
        return "expected_failure"
    return "forbidden_call"


def _dotted(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        return _dotted(node.func)
    return ""


def _opens_for_write(node) -> bool:
    mode = ""
    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
        mode = str(node.args[1].value)
    for keyword in node.keywords:
        if keyword.arg == "mode" and isinstance(keyword.value, ast.Constant):
            mode = str(keyword.value.value)
    return bool(set(mode) & _WRITE_MODES)


def check_source(source: str) -> list:
    """返回违规列表；空列表表示形态上可接受。"""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [{"code": "syntax_error", "line": exc.lineno or 0, "detail": str(exc)}]

    visitor = _Visitor()
    visitor.visit(tree)
    violations = list(visitor.violations)
    if not visitor.has_test_case:
        violations.append({"code": "no_unittest", "line": 0,
                           "detail": "没有 unittest.TestCase 子类；提交形态要求 unittest"})
    if visitor.gate_calls == 0:
        violations.append({"code": "no_gate_call", "line": 0,
                           "detail": f"没有调用 repro_gate.{GATE_ENTRY} —— "
                                     f"两边实现与数值比较都只有这一个入口"})
    return violations


def check_file(path) -> list:
    return check_source(Path(path).read_text(encoding="utf-8"))