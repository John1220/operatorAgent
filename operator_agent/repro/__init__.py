"""缺陷复现与回归测试：双版本评测器。

`runner.py` 与 `gate.py` 是**下发到评测目录**的单文件模块（stdlib only），其余是本仓
的控制面：`binding` 负责把一次判定要用的东西绑定到一次性目录，`evaluator` 负责判定与
回执，`static_checks` 是提交测试的静态守卫，`held_out` 管留出答案的密封与密钥边界。
"""
