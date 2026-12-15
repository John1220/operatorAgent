# v0.15 · KernelBench Mini-5 与反馈消融

2026-12-14。单卡 H20，Python 3.12，Triton FP32，SCNet DeepSeek low。结果仅适用于所选样本。

- [P0 统一入口](../benchmark/mini5/runner.md) 由宿主调用 MCP 准备任务、验证和独立终评。终评回退到不同源码时拒绝归因。用量缺失时按请求预留，预留记录也损坏时扣除当前可用额度。
- [P1 正式五题](../benchmark/mini5/low.md) 通过 4/5，只有 LogSoftmax 快于 eager。Softmax 截断后的补测单列。
- [P2 NCU 对照](../benchmark/mini5/p2/README.md) 方阵乘相对初始候选延迟下降 7.70%，仍慢于 eager。非规则矩乘因时钟漂移保留父代。
- [P3 反馈消融](../benchmark/mini5/p3/README.md) 固定预算修复从 1/2 到 2/2，普通组有一次输出截断。方阵乘两臂选择相同改动，非规则矩乘加入 NCU 的方案配对快 0.97%。每臂一次模型调用，不能外推总体收益。

P1 至 P3 含先导截断及补测累计 151,944 / 200,000 Token，剩余 48,056。早期 [off 探索](../benchmark/mini5/README.md) 使用独立预算。P2 和 P3 提供实验材料与计时脚本，未集成为通用自动调参入口。

[早期 SwiGLU 模型接入提案](swiglu-proposal.md) 留作后续参考，不计入本版完成项。
