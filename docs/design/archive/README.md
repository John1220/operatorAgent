# 设计文档归档（2026-11-26）

为什么有这个目录：`docs/design` 的平铺预算是 62（`tests/hygiene/test_repo_layout.py`），
而那份目录里**没有零引用的死文档** —— 61 篇里 59 篇有入链、12 篇还被 `.py` 引用。
所以按「最后修改日期最老」（LRU）挑出的 10 篇，做法是**移出而非销毁**：子目录不计入
平铺预算，归档后预算腾出 10 格，但一手核实的链条没有断。

指向它们的链接已在全仓改写为 `archive/...`，存档内部指向仍在 `docs/design` 的链接改成 `../`。
全仓 markdown 链接自检无新增断链（另有 7 条与本次无关的历史断链：绝对路径证据与跨仓引用）。

## 归档清单

| 文件 | 最后提交 |
|---|---|
| [autonomous-operator-agent-optimization-directions.md](autonomous-operator-agent-optimization-directions.md) |  |
| [bounded-workload-and-corpus-acceptance.md](bounded-workload-and-corpus-acceptance.md) |  |
| [correctness-boundary-generation.md](correctness-boundary-generation.md) |  |
| [correctness-suite-implementation.md](correctness-suite-implementation.md) |  |
| [default-correctness-profiles.md](default-correctness-profiles.md) |  |
| [fp16-layernorm-calibration.md](fp16-layernorm-calibration.md) |  |
| [generation-side-review.md](generation-side-review.md) |  |
| [input-fidelity-protocol.md](input-fidelity-protocol.md) |  |
| [remote-input-fidelity-protocol.md](remote-input-fidelity-protocol.md) |  |
| [spine-review.md](spine-review.md) |  |

2026-11-27 根据执行方式的选择另行封存了 [GPU 候选容器沙箱](candidate-sandbox.md)，其中保留实现进度与 H20 实测。日常开发采用的 [KernelAgent 式进程执行](../candidate-sandbox.md) 在主目录维护。

## 恢复

表内十篇按原名移回主目录即可恢复。

```bash
git mv docs/design/archive/<name>.md docs/design/<name>.md
# 再把引用里的 archive/ 前缀去掉（见本目录 README 的改写规则）
```

真删而不是归档时，`git log --diff-filter=D -- docs/design/<name>.md` 能找到删除提交，
`git checkout <sha>^ -- docs/design/<name>.md` 取回。
