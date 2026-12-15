"""C2 热/冷两层上下文的守卫 (决策与实测见 docs/research/20 第三节、37)

要守住的性质只有一条大原则: **prompt 里只许有热层, 而且只许出现一次**。
冷层 (逐轮累计的 hint 日志) 留在 sketch 与快照里, 不进 Coder prompt。
"""
import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from operator_agent.core.interface_contract import broadcast_calling_convention  # noqa: E402
from operator_agent.core.schemas import UnifiedSketch  # noqa: E402












# 2026-12-08：`TestRenderSitesUseTheHotLayer` 整族删除 —— 它守的两条 coder 渲染路径
# （`generate/agents.py` 与 `generate/coder_pipeline.py`）随旧内层循环退役一并没了。
# 连带的后果：`UnifiedSketch.hot_hints()`（`core/schemas.py`）**没有生产读者了** ——
# 它原来只被那两条路径调用。这条「算了没人读」记在
# `docs/architecture/legacy-loop-retirement-20261208.md`（「覆盖缺口」一节）；
# 方法本身留在树上（它是 `UnifiedSketch` 的公开面，不属于「旧内层循环代码」）。

if __name__ == "__main__":
    unittest.main(verbosity=2)
