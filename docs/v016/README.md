# v0.16 · FlashAttention 式 Prefill 专项总结

2026-12-14。基于 v0.15 提交 02008c4。复用 [Attention 契约](../design/v08/attention-family.md) 与宿主控制流程。当前仅测 FP16 MHA forward，B=1、H=16、D=128，不覆盖 GQA、Decode、反向或模型端到端。

## 收尾结论

- [P3.5](p35.md) 两轮修复通过扩展套件。[P4.5](p45.md) 按掩码分派，正式终评速度为 SDPA 的 0.9331×。保留原默认实现。停止继续扩大单形状搜索。
- [诊断器](../../operator_agent/generate/diagnostics/attention.py) 只给实验性提示。它依赖完整失败回执和特定 Triton 源码结构，包括 IS_CAUSAL、STAGE、q 和分块循环。变量改名或改写循环可能无法命中。提示不改变 L2 判据。
- [参数调优器](../../operator_agent/app/parameter_tuning/__init__.py) 留作可信宿主的 Python 接口，未新增 MCP 工具。当前仅 FlashAttention 适配器有真机闭环记录。未证明跨算子、跨硬件收益。
- v0.16 是研发里程碑，未更新发布包版本。下文首轮结果和预算为各阶段历史记录。

## H20 首轮结果

- SCNet DeepSeek low 一次生成，15,629 Token。提示指定分块、在线归一化和 FP32 累加，未提供历史源码。宿主未修改[候选](candidate.py)。[探索与独立终评](pilot.json)同哈希，均通过 8/8，包含非因果、因果、长度 1000、跨步布局、零值和大值。
- 相对 SDPA 的探索读数 0.9064×，终评 0.9138× 且计时 degraded，未达到 1×。不据此推算稳定差距。
- [独立探针](probe.json)固定新种子 1601，长度 1024、1537、4096 各测两种掩码。使用 SDPA 参考，atol=3e-4、rtol=1e-2，六组均无超差元素。1537 不在开发套件内。
- 源码按块更新最大值、归一化和与输出累加器。长度 4096 的热态增量峰值为 16 MiB，等于输出大小，完整 FP16 分数张量理论为 512 MiB。探针只观察 PyTorch 分配器，不统计所有 GPU 内存，也没有测量相对 SDPA 的节省量。
- 候选使用有限负数 −1e6 屏蔽无效位置，当前样本通过不能保证任意极端 logits 正确。后续应补针对性输入与掩码检查。

## 复跑

在仓库根目录用 Python 3.12，预检无需模型。执行时需全新目录，另设付费预算。第二条命令只检查已完成终评的目录。

```bash
.venv/bin/python3.12 -m benchmarks.experiments.v016.prefill --output debug/fa-preflight
.venv/bin/python3.12 -m benchmarks.experiments.v016.check debug/v016-fa
```

本次生成在 prefill 命令中使用 --execute --token-budget 48056 --output debug/v016-fa。累计余量 32,427 Token。

[P1 历史 Attention 修复对照](p1.md) · P1 后余 7,250 Token。

[P2 H20 数值诊断](p2.md) · 两类故障与一个正确对照，未调用模型。

[P3 H20 单次修复消融](p3.md) · 新增预算消耗 40,469 / 100,000 Token。

[P3.5 连续自主修复](p35.md) · 两轮 12,814 Token，扩展终评 9/9、新留出 6/6、压力回归 2/2，累计余量 53,967。

[P4.0 H20 配对基线与 NCU](p40.md) · 6 组热态对照，12 次 NCU 采集，无模型调用。

[P4.1 单变量实验与专项停止策略](p41.md) · 非因果 4096 延迟降低 4.70%，因果保留原版。

[P4.2 自主优化与回退](p42.md) · 两次退化，保留 P3.5，剩余 24,707 Token。

[P4.3 12 组参数搜索](p43.md) · 快筛首名主场景同场降低 2.77%，漏选最快配置。

[P4.4 两阶段调优](p44.md) · 两种模式均命中最快配置，计时段缩短，进程总耗时增加。

[P4.5 Host 参数调优](p45.md) · 自动选中分派候选，正式终评耗时下降 2.11%，未达到 SDPA 1×。

## 收尾复验 · SwiGLU

[2026-12-14 H20 回执摘要](swiglu-recheck.json) · [原始候选与运行条件](../v014/general/README.md)

用工具协议 33 的开发 wheel 和 Python 3.12 重新提交 v0.14 已封存的 DSH 候选，没有重新调用模型。开发输入和历史跨层留出输入各 6/6，摘要分离，重复输出一致且最大误差为零。本轮重复使用历史留出集。开发探索、独立终评、留出 L2 的源码哈希一致。

在 BF16 [1, 4096, 6144] 上，独立终评 eager 91.072 µs、候选 49.056 µs，额外峰值显存分别为 96 和 48 MiB。读数 1.8565×，有效性 degraded。启动地板为 20.24 µs，占比 29.2%，超过 10% 阈值。可用于本轮门禁，不作为稳定加速承诺。未修改计时判据，也未将该候选替换到模型中。

复验沿用 v0.14 general 的 --source 路径，将源码设为 docs/v014/general/dsh_candidate.py。留出使用本轮 verify-2/candidate.py 和 --recheck。原始张量及回执位于本地 debug/v014/p1/general 和 debug/v016-close 下的 dsh33、holdout33。归档中的 wheel 哈希对应本次开发构建，未发布。
