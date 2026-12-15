# KernelBench Mini-5 初版实验报告

2026-12-14 · NVIDIA H20 · Python 3.12 · SCNet DeepSeek-V4.1-Flash-1017-Event · reasoning off · 精简 MCP

## 样本和口径

从[静态盘点](../kernelbench-l1.csv)中选取五道预计接入成本较低的题。固定 KernelBench 423217d9fda91e0c2d67e4a43bf62f96f6d104f1。样本有选择偏差，不能外推 Level 1 全集成绩。

- [ReLU](../README.md) 和 [Softmax](../softmax.md) 沿用先导实验的精简版成功会话。两题有分块提示，开发形状小于原题，单次输出上限分别为 8192 和 4096。早期调试、其他 MCP 配置和故障注入不纳入五题统计。
- 新增三题各一个隔离会话，提示禁止使用历史答案，单次输出上限 2048，最多两次正确性修复，L2 通过即用原文件独立终评。矩乘要求 IEEE FP32、支持尾块。开发形状分别为 #24 的 32 × 393216 和两道矩乘的原题形状。未搜索性能参数。
- 使用上游 eval 和 timing，禁用未使用的模型生成客户端。原题仅追加 ModelNew 调用包装，5 次正确性检查，CUDA Event 各计时 100 次。加速比取独立 eager 均值除以候选均值。共享 GPU 单轮计时不作显著性推断。
- #24 在 operator_prepare 返回 contract_refused。内置正确性套件未覆盖 log_softmax，未生成候选或在 GPU 执行。计入接入失败，无法评价模型生成能力。[校验逻辑](../../../operator_agent/decide/correctness_profiles.py)。

## 结果

| 题目 | 首版 L2 | 修复次数 | 原题正确性 | 候选 / eager 均值 ms | 相对 eager | Token |
|---|---|---:|---|---|---:|---:|
| #19 ReLU | 通过 | 0 | 5/5 | 3.58 / 3.56 | 0.994× | 43,920 |
| #23 Softmax | 通过 | 0 | 5/5 | 8.11 / 8.00 | 0.986× | 44,853 |
| #24 LogSoftmax | 未生成 | — | 未评分 | — | — | 13,057 |
| #1 Square MatMul | 通过 | 0 | 5/5 | 6.40 / 4.52 | 0.706× | 45,657 |
| #8 Irregular MatMul | 失败 | 2 | 未评分 | — | — | 61,319 |

五题首版 L2 通过和最终原题通过均为 3/5。只看生成候选的四题，两项均为 3/4。自然修复成功 0/1 题，超过 eager 的有 0/3 个有效计时样本。这轮以正确性为停止条件，不能据此判断性能优化闭环的效果。

[新增三题用量](usage.json)按 step_end 汇总，含失败和缓存读取，共 120,033 / 250,000，剩余 129,967。五个选定会话共 208,806，平均每题 41,761，含失败每成功一题 69,602。全项目含先导调试和注入实验累计 714,231 Token。用量不等于计费金额。

## 失败分析和下一步

#8 的 M、N、K 为 8205、5921、2949。[首版](failed8-1.py.txt)、[第一次修复](failed8-2.py.txt)、[第二次修复](failed8-3.py.txt)均通过 L1，L2 匹配率依次为 51.88%、7.08%、0.27%。首次错误位置从 1024 移至 128。末版列块编号在 mt 和 nt 都是 GM 的倍数时恒为 0，行块编号也会重复，无法一一覆盖输出。下一轮建议提供分块覆盖诊断，引导模型先回退到直接行列映射。另在静态盘点中增加 prepare 预检，补齐 LogSoftmax 可信参考后另列复验，不改本轮分数。

[方阵乘源码](solution.py) · [原题评分](score.json) · [先导 ReLU 评分](../compact-score.json) · [先导 Softmax 评分](../softmax-score.json)

[H20 失败题复验、分块重放和用量](retest.md)

[v0.15 Mini-5 预检与正式评测入口](runner.md)

[SCNet DeepSeek low 两题联调结果](p1-low.md)

[Mini-5 low 五题正式成绩与 Softmax 补测](low.md)

[P2 矩乘 NCU 对照与独立评分](p2/README.md)

[P3 自动修复和 NCU 反馈消融](p3/README.md)
