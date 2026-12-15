# KernelBench Level 1 静态盘点与 SCNet 单题试跑

2026-12-14 · Python 3.12 · [固定上游版本](https://github.com/ScalingIntelligence/KernelBench/tree/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1)

## 静态范围

[100 题清单](kernelbench-l1.csv)按试跑前的接入成本分组。逐题验证 Git 版本与文件摘要，解析 Python AST，结合人工审核的题号映射分类。13 道具有候选映射的题目额外调用 build_task 和 cases_from_shapes，检查能否声明 FP32 任务并构造形状描述。未生成原题大张量，未调用模型。静态分组不代表实测成功率、精度等价或内存可行性。

| 类别 | 题数 | 含义 |
|---|---:|---|
| A | 1 | 第 1 题已具备专用运行和评分入口，有历史 H20 回执 |
| B | 9 | 2、4、6、7、8、9、19、23、24 可映射到标准形状，仍需接原题输入、ModelNew 和评分 |
| C | 27 | 需要适配布局、参数、参考语义或验证范围，包含 Swish、GELU 和 SDPA 等待核实项 |
| D | 63 | 当前内置形状路径没有直接映射，评估新契约或自定义参考的成本 |

复算命令为 `python3.12 -m benchmarks.delivery.kb_l1_inventory "$KERNELBENCH" > inventory.csv`。按固定版本复核题号，换版本后需重新审阅。矩乘形状列为 M、N、K。现有 [DSH 驱动](../../benchmarks/delivery/dsh_kernelbench.py)和[评分脚本](../../benchmarks/delivery/eval_kernelbench_l1.py)默认针对第 1 题。

## 第 19 题 ReLU

使用 SCNet 的 DeepSeek-V4.1-Flash-1017-Event，单卡 NVIDIA H20，PyTorch 2.14.0+cu130、Triton 3.8.0。原题使用 torch.rand，输入均非负。开发时以 4096 × 4096 计时，另用 12 组包括负值、非连续布局和尾块的小输入检验正确性。独立评分保留原题 4096 × 393216 及其输入分布。

| 会话 | inputTokens | cacheReadTokens | outputTokens | totalTokens | 结果 |
|---|---:|---:|---:|---:|---|
| 1 | 23,305 | 21,888 | 4,544 | 49,737 | low，第三步达到单次 4096 输出上限，未提交源码 |
| 2 | 125,735 | 78,464 | 4,032 | 208,231 | off，修复后 L2 通过，但重写源码导致终评拒绝，模型额度耗尽 |
| 3 | 64,990 | 107,008 | 3,757 | 175,755 | off，通过已验证文件提交终评，正常结束 |
| 合计 | 214,030 | 207,360 | 12,333 | 433,723 | 三个独立会话，含失败成本 |

[逐步用量](usage.json)取自 DSH step_end 的 usage，含 prepare 前调用及缓存读取。未重复叠加账本记录，未折算账单。后两次单次输出上限为 8192，绑定后模型调用上限为 6。第三次调整了提示，强调按总元素数分块及列索引语义，指定用 code_file 终评。三次不构成同条件模型对照或一次无提示通过。

第三次会话首版漏定义连续路径函数，重复失败候选被拦截。DeepSeek 修复后，第 2 轮探索和第 3 轮独立终评源码逐字节一致，L1 与 L2 通过，L3 未达 1×。小尺寸终评候选 49.12 µs，eager 43.23 µs，0.8801×，计时 degraded，不写入性能知识。独立评分只在[终评源码](relu_solution.py)后追加 ModelNew 调用包装。采用上游 eval 和 timing，隔离禁用未使用的 OpenAI 和 LiteLLM 生成客户端，保留原题及评分函数。

[原题独立评分](score.json)通过 5/5，CUDA Event 各 100 次，候选均值 3.81 ms。评分器内置参考 3.80 ms，另测 eager 3.56 ms、torch.compile 3.80 ms，分别为 0.934× 和 0.997×。compile 最大值 30.2 ms，波动较大。单题无明确加速，不推算全套 fast₁。

## 12 月 14 日 · ReLU 回执精简对照

[逐步 Token](compact-usage.json) · [精简适配器](../../benchmarks/delivery/kb19_compact.py) · [用量统计](../../benchmarks/delivery/kb19_usage.py) · [候选](compact_solution.py) · [评分](compact-score.json)

同一 H20、模型、off 档、8192 输出上限、题目和开发提示模板，路径按会话隔离。只在本次 headless 实验中将 MCP 服务启动参数换为 `-I /绝对路径/benchmarks/delivery/kb19_compact.py`，保留原服务的验证与磁盘回执。仅展示 prepare、context、verify、resume、status、cancel。生成阶段返回接口、输入、布局和契约，验证回执保留各级判定、消息、有效性和源码路径。终评使用已有 code_file。第一次精简误删绑定字段，prepare 后宿主拒绝继续，消耗 6320 Token。恢复完整绑定后成功。最终脚本还保留原始错误和非验证类响应，离线核对两份成功验证的摘要均与实测一致。

| 项目 | 原成功会话 run3 | 精简成功会话 compact2 |
|---|---:|---:|
| 首步输入，含缓存 | 10074 | 6032 |
| prepare 后输入 | 12015 | 7552 |
| generate 后输入 | 23282 | 8219 |
| 最后一步输入 | 37788 | 10639 |
| 模型步数 | 7 | 5 |
| 非缓存输入 / 缓存读取 / 输出 | 64990 / 107008 / 3757 | 14210 / 27776 / 1934 |
| 总 Token | 175755 | 43920 |

首步含系统提示、工具定义和任务，无法分别精确计费。读取生成上下文前后，相邻请求输入净增长从 11267 降至 667，包含工具调用及协议文本。总消耗下降 75.0%，同时受首版直接通过、少两步及缓存命中差异影响。一次对照不能证明其他题目也能节省相同比例。新增两次共 50240 Token，全部五次累计 483963。复算命令为 `python3.12 -m benchmarks.delivery.kb19_usage "$ROOT" run1 run2 run3 compact1 compact2`。

精简会话探索与终评源码一致，12/12 用例通过，内部 L3 为 0.9912×，计时 uninformative。原题 5/5 通过，候选 3.58 ms，独立 eager 3.56 ms。内置参考和 compile 分别有 40.3 ms 和 33.4 ms 的长尾，不据此宣称加速。仅用于本题试验，未改默认工具集，也未验证精简后复杂故障的修复率。

## Softmax

见 [L1 #23 原题评测和独立故障注入](softmax.md)。

[Mini-5 初版实验报告](mini5/README.md)
