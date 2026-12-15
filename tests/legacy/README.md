# tests/legacy：已完成批次的守卫（默认不进日常门）

这些用例**不是**被判定为无用的测试，是**钉住已完成批次**的守卫。它们所保护的实验回执已经冻结，
日常改动不该再被它们的墙钟与抖动绑架 —— 所以从 `tests/unit/` 挪到这里，
并且**默认门（`pyproject.toml` 的 `testpaths`）不再收集**。

## 怎么跑

```bash
python -m pytest tests/legacy -q                     # 全部
python -m pytest tests/legacy/test_p1.py -v          # 单文件
```

需要注意的两条：

1. **它们仍然要绿**。谁改动了 `benchmarks/experiments/**` 或批次里用到的
   `operator_agent` 模块，就把对应目录跑一遍再合。红点在这里和在日常门里同样是真的。
2. **不要往里加新用例**。新行为进 `tests/unit/`（模块级）、`tests/acceptance/`（批次验收）
   或 `tests/hygiene/`（仓库守卫）。这个目录只减不增：某一批的驱动真的删掉了，
   对应子目录连同用例一起删。

## 2026-12-07：`v08/` 与 `phase1/` 已删除

按上面第 2 条「某一批的驱动真的删掉了，对应子目录连同用例一起删」执行：

- `benchmarks/experiments/s5/`（58 个 tracked 文件）与 `benchmarks/experiments/phase1/`（17 个）
  已整体删除 —— S5 supervised 模式的客户端 `execute/s5_verify_client.py` 退役后，这两个目录
  不再有任何可运行路径。
- 它们的守卫 `tests/legacy/v08/`（34 个文件）与 `tests/legacy/phase1/`（14 个文件）一并删除。
- `benchmarks/experiments/v08/` 保留，但其中 11 个文件仍 import 已删的 `s5` / `phase1`，
  **不再可运行**（它们是 v08 批次的驱动，v08 守卫已随之删除）。

## 2026-12-08：旧内层循环退役，`test_p1.py` 一并删除

按上面第 2 条「某一批的驱动真的删掉了，对应子目录连同用例一起删」执行：

- 旧内层循环（`operator_agent/app/conductor.py` 与 `operator_agent/generate/` 下 11 个模块）
  随第二批物理删除 —— `test_p1.py` 的若干段（`Router`、失败库接线、生成记录）钉的就是它。
- `tests/legacy/test_p1.py` 随之删除。**本目录现在只剩这份 README**，也就是它已经
  空了 —— 这个目录的存在意义（把已完成批次的守卫挪出日常门）暂时没有内容。

判断依据与数量见 [docs/design/repo-slimming-20261031.md §7.4](../../docs/design/repo-slimming-20261031.md)。
退役的完整清单与覆盖缺口见
[docs/architecture/legacy-loop-retirement-20261208.md](../../docs/architecture/legacy-loop-retirement-20261208.md)。
