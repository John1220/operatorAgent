"""远端沙箱的回执契约：profile、帧、自检判读。

设计见 `docs/design/archive/candidate-sandbox.md`。三个子模块**互不 import、也不 import
仓库里任何东西** —— 它们要作为同级裸模块部署到 GPU 主机，由 `sandbox_launch.py`
直接 import（与 `tolerance.py`、`gpu_claim.py`、`session_control.py` 同一处置）。
把它们写成互相依赖的包，远端就得靠 import 兜底把三条路径拼起来，而那种兜底正是
「部署了一半」时最难查的一类故障。

放置说明（2026-12-07）：逐候选容器沙箱已封存，整簇从发行包移到这里 —— `benchmarks/`
既不进 wheel 也不进 sdist（`MANIFEST.in` prune、`pyproject.toml` 的 include 不含它）。
原先在 `operator_agent/execute/sandbox/`，移出后发行包里不再有沙箱代码。
"""

__all__ = ["framing", "profile", "selfcheck"]