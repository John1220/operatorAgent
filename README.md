# Operator Agent · GPU 算子开发与可信评测

Operator Agent 把外层模型编写的 Triton / CUDA 算子放到真实 GPU 上验证。宿主冻结任务、输入和预算，检查数值与性能，保存可复验的源码和回执。优化建议需要经过独立计时，性能退化或证据不足时可保留原实现。

## 三个 H20 案例

| 问题 | 实测结果 | 证据与复现 |
|---|---|---|
| 融合 RMSNorm 能否改善模型推理？ | Qwen3-1.7B，BF16 eager，batch 1，输入 1024 token。相对原生 PyTorch，Prefill 延迟降低 **12.61%**，Decode 每 token 延迟降低 **19.83%**，两阶段各 8/8 配对更快。 | [整模计时与热点归因](docs/v013/README.md) · [真实输入修复](docs/v012/repair/README.md) |
| 硬件计数器改善是否等于加速？ | 4096³ MatMul 的 DRAM 读取降低 48.14%，延迟只降低 0.0062%。模型换方向后延迟增加 2.63%，系统回退并独立终评。 | [NCU 对照与实验轨迹](docs/v011/README.md) · [NSYS 时间线](docs/v010/p2.md) |
| Attention 修复后能否超过 SDPA？ | FP16 MHA 前向完成两轮数值修复，终评 9/9。按掩码选择参数后，非因果 S=4096 正式耗时比修复版降低 2.11%，速度为 SDPA 的 **0.9331×**，未达目标。 | [修复](docs/v016/p35.md) · [分场景调优](docs/v016/p45.md) · [数据](docs/v016/p45.json) |

整模计时覆盖 Prefill 和 32 步贪心 Decode，未计入服务排队或模型加载。历史 RMSNorm 首版在扩大真实激活回放后发现超差，上表采用后续修复版。算子微测、模型延迟和服务吞吐需分别报告。

## 工作流程

```mermaid
flowchart LR
    A[冻结契约和真实输入] --> B[外层模型提交源码]
    B --> C[L1 编译与静态检查]
    C --> D[L2 正确性套件]
    D --> E[L3 独立性能测量]
    D -->|数值失败| B
    E --> F[账本选优或回退]
    E -->|仍有预算| G[NCU / NSYS 诊断与实验登记]
    G --> B
    F --> H[封存源码独立终评]
```

[研发里程碑 v0.16](docs/v016/README.md) 包含实验性 Host Python 调优接口。当前 FlashAttention 适配器由实验脚本调用，未作为 MCP 工具发布。另见 [SwiGLU 真实输入](docs/v014/general/README.md) 和 [KernelBench Mini-5](docs/v015/README.md)。

[v0.17 有界策略自改进实验](docs/v017/README.md) 已完成。H20 上两代四份提案均未通过配对复验，保留固定工作流。见[三组对照](docs/v017/p4.md)和[权重级自改进展望](docs/v017/p5.md)。

**[v0.19 最终报告](docs/v019/final.md)**　自主搜索作为实验能力保留，默认关闭。[P4.10](docs/v019/p410.md)修复共享设备未启动时的重复扣额与提前终评资格问题。[P5 长程验证](docs/v019/p5.md)中，MatMul 连续和计划中断两次均完成 10/10 个新配置及 15/15 例独立终评，一次保留超过 2.5% 的时延改善，两次均未达到参考实现的 1.2 倍。

[v0.19 自主算子性能优化与搜索决策](docs/v019/README.md) 已完成 [P3 MatMul 开发对照](docs/v019/p3.md)和 [P4 三题冻结策略对照](docs/v019/p4.md)。H20 上使用 MiniMax DeepSeek-Flash low，原 Harness 和新策略分别有效终评 8/12、6/12，独立改善 4/12、3/12，正式增益 1/12、0/12。P4 未通过，搜索策略保持默认关闭。[实验协议与验收指标](docs/v019/acceptance.md)

[P4.9 离线决策复盘](docs/v019/p49.md)回放了 P4.8 的 16 场轨迹。两组各有 6 场发现达标候选，原 Harness 和 v3 分别完成其中 4 场和 6 场有效终评。FlashAttention 首次达到改善门槛后的 10 次探索均未更新最佳候选。

[P4.8 共享 H20 真实模型对照](docs/v019/p48.md)完成 RMSNorm、FlashAttention 各 4 对。原 Harness 与冻结 v3 有效终评分别为 4/8 和 6/8，正式增益 1/8 和 2/8。v3 总 Token 少 13.17%，结果对个别配对敏感。仅 3 对双方可比，尚未证明速度优势。

[P4.7 RMSNorm 显存标定](docs/v019/p47.md)取得 3/4 个可比窗口，6 次完整验证均通过，9/9 个会话命中大输入预加载。分配器保留峰值 9,606 MiB，尚缺低显存边界实测，保留 12 GiB 门槛。

[P4.6 共享 H20 无模型标定](docs/v019/p46.md)完成两题各 4 个窗口。FlashAttention 4/4 可比，RMSNorm 仅 1/4 选卡成功。已派发的 10 次验证均启动且无计时污染，最大同源码偏差 0.0502%。整批未通过。

[P4.5 共享 H20 本地回归](docs/v019/p45.md)完成整对选卡、验证前等待、设备故障分类和终评预算保护。复核 P4.4 全部 43 次预留，保留原始交付率与成本。v3 策略未改动。

[P4.4 冻结 v3 两题对照](docs/v019/p44.md)在 H20 上完成 8 对 MiniMax DeepSeek-Flash low 实验。原 Harness 和 v3 分别交付 1/8 和 4/8 次有效终评。v3 截断后 3/3 完成终评，2 场实际继续探索。总 Token 少 16.78%，成本差异主要来自 RMSNorm 第四对。搜索仍默认关闭。

[P4.3 离线回归](docs/v019/p43.md)用 P4.2 的 24 场轨迹复核搜索策略 v3。RMSNorm 同一场的 4 次超限请求均能登记，FlashAttention 的共享内存超限不再阻止已有最佳版终评。真实交付率和成本有待 H20 新实验验证。

[P4.2 冻结搜索策略 v2 对照](docs/v019/p42.md)已完成 24 场。MiniMax 原 22 场中 13 场受限，最后一对 RMSNorm 使用 Tokens Anywhere DeepSeek Flash low。v2 的 4 场截断均恢复会话，2 场完成独立终评。两组各有 2/12 次独立改善，只有 1 对双方均有可比终评，未通过验收。

[P4.1 离线回归](docs/v019/p41.md)已用 24 场真实轨迹验证截断恢复准入、候选身份归一化、优化上下文压缩和提前终评。历史胜负与成本保持原值。

[v0.18 最终报告](docs/v018/final.md) 汇总七项工程目标和 H20 正反例。Operator Agent 保留为可选预设。工具契约 37 核对融合 LayerNorm 公式中的 eps，新 FP16 FlashAttention Prefill 任务固定九例，覆盖非因果尾块。

[v0.18 Operator 专用 Harness 初版](docs/v018/README.md) 在 DSH 新会话提供可选的 Operator Agent 预设。只向模型开放清单中的算子工具，按验证回执取回修复证据。[P1 真实模型 H20 对照](docs/v018/p1.md)中两组独立终评均为 3/3，专用组总 Token 多 11.08%。每题每组仅跑一次。 [P2–P5 扩展对照](docs/v018/README.md#p2p5-真实模型扩展对照)中，自然任务的标准组与专用组均通过 7/8，专用组每个成功任务少用 34.56% Token，精简插件以更低成本通过 8/8。后续[契约 34 优化](docs/v018/improvements.md)支持封存源码终评和固定清单恢复。

[契约 34 十候选实测](docs/v018/incremental.md)中，精简插件与专用 Harness 各发出 14 次模型请求，均按序完成 10/10，独立终评通过同一份源码的全部正确性用例，均未达到 1.2× 性能目标。专用组使用增量回执，总 Token 从精简组的 760,201 降至 478,801。每组仅一次固定清单实验。

[固定清单生成上下文对照](docs/v018/generate.md)在专用 Harness 内单独比较完整与精简 generate。两组均完成 10/10 并通过独立正确性终评，精简组含一次参数重试，总 Token 从 479,393 降至 348,174，减少 27.37%。开放式开发保留完整生成材料。

[固定清单恢复上下文对照](docs/v018/resume-context.md)中，精简 operator_resume 后恢复正文缩小 74.85%。两组均按序完成 10/10，选中相同源码并通过独立正确性终评。精简组在终评后多查询一次状态，全程总 Token 从 332,614 降至 329,777，降幅 0.85%。

[终评与状态对照](docs/v018/terminal.md)中，单独核对同一份终态账本时，精简 operator_status 的两轮总 Token 下降 38.92%。四条完整轨迹均未在终评后查询状态，两组各用 28 次模型请求，优化组全程 Token 多 2.20%。两组独立正确性终评均为 2/2，均未达到 1.2×。

[契约 34 三组自然任务回归](docs/v018/natural34.md)启动 24 个会话，3 个受 SCNet 配额影响。三组用量完整的 6 个配对题次中，标准 DSH、精简插件、专用 Harness 独立终评分别为 5/6、4/6、6/6。专用组每成功任务比精简组少用 42.19% Token。只比较三组都成功的 4 个题次时，两者总 Token 差 0.15%。

[契约 35 本地回归](docs/v018/prepare.md)改进任务声明、起点校验和 L2 停止条件。回放用上轮真实工具参数，未新增模型或 GPU 用量。

[契约 35 三组 H20 实测](docs/v018/natural35.md)使用 Tokens Anywhere DeepSeek，思考强度 low。三组各通过 8/8 独立终评，58 次验证均未进入 L3。专用 Harness 比标准组少用 44.33% Token，比精简组少用 6.52%，修复轮数为 4、精简组为 3。

[契约 36 错误分类与修复证据](docs/v018/repair36.md)将两条真实 JIT 误分类纠正为编译失败。[H20 三组回归](docs/v018/natural36.md)中三组各交付 7/8，Attention 第二轮都缺少设备回执。其余 7 个配对题次中专用组比精简组少用 13.25% Token。单独补跑完整题次后，按 8 个题次比较少用 10.43%。统一 9 例复核发现精简组一份非因果尾块失败。

[P7 思考强度对照](docs/v018/p7.md)固定 Tokens Anywhere DeepSeek Flash，在 H20 上用两份故障原稿完成 24 个会话。专用 low 与精简 high 均交付 6/6，专用 low 少用 38.82% Token。同档对照中，专用 low 比精简 low 少用 14.71%。专用 high 一次终评缺失设备回执，单列原源码复核。

[P7.1 自动修复证据消融](docs/v018/p71.md)固定 DeepSeek Flash low、15 个工具和相同角色提示，完成 12 对 H20 实验。自动组首修 12/12，手动组 9/12。排除一对设备回执异常的会话后，两组各交付 11/11，自动组少用 19.95% Token、少发 7 次请求、少修 3 轮。

[P7.2 未见故障泛化](docs/v018/p72.md)在 H20 上用 Tokens Anywhere DeepSeek Flash low 测试 LogSoftmax、MatMul 和 LayerNorm。手动组、自动组均 12/12 首修通过并独立交付。自动组少用 14.09% Token、少发 5 次请求，修复轮数相同。72 轮验证均有设备记录，LayerNorm 的 792 份参考回执均通过校验。

[P7.3 高难度故障](docs/v018/p73.md)完成 24 个会话。切换模型入口后，同走 MiniMax DeepSeek-Flash 的 9 对均首修通过并独立交付，自动组少用 2.03% Token、少发 2 次请求。LayerNorm 节省 29.99%，两个编译开局任务的自动组均补读 repair，合计多用 10.52%。首轮 3 对跨入口单列。

[P7.4 编译证据与重复读取](docs/v018/p74.md)在 H20 上用 MiniMax DeepSeek-Flash low 完成 12 对。手动与自动组均独立交付 12/12，自动组少用 3.45% Token、少发 3 次请求、多修 1 轮。MatMul 节省 21.81%，FlashAttention 增加 8.13%，LayerNorm 总用量基本持平。建议冻结这三题的优化。

## 离线核对与真机复验

在仓库根目录、已安装 NumPy 和 pytest 的 Python 3.12 环境运行。第一条复核历史证据，第二条检查调优、实验与诊断逻辑。均无需 GPU 或模型调用。

```bash
python3.12 -m benchmarks.experiments.v016.verify_archive
python3.12 -m pytest -q tests/unit/v016
```

完整 H20 复验需要 SSH、受支持的远程运行时和独立工作目录。各案例的输入、硬件限制和运行命令见上表。下方保留已发布版本的安装与使用说明。

## 发布版本与使用说明

- 版本：`0.7.2`，采用 [DSH 外层组装上下文与迭代](docs/design/dsh-host-context-workflow.md)。本地交付状态及工件身份见 [v0.7.2 封版记录](docs/status/v072-release-20261106.md)，能力与限制见 [支持清单](docs/testing/v072-support.md)。已封版的 `0.7.1` 与[安装回退记录](docs/testing/v07-delivery.md#12-v071-本地封版)保留。已发布：PyPI [`dsh-operator-agent==0.7.2`](https://pypi.org/project/dsh-operator-agent/) / npm `dsh-operator-agent@0.2.5`；GitHub `main` 与版本标签已推送。
- 当前开发与封版剩余事项见 [v0.7.2 封版待办](docs/status/v072-todo.md)。
- [v0.7.2 技术方案与图示](docs/design/dsh-host-context-workflow.md)包含总体架构图、开发流程图、恢复时序图和模块职责映射。
- [完整执行示例与日志](docs/examples/v072-h20-softmax.md)：真实 DSH 外层在 H20 上生成 Softmax、完成验证和独立终评，并附修复与同会话恢复实例。
- [v0.7.2 自助试跑指南](docs/testing/v072-quickstart.md)：本机配置、可复制的 ReLU 提示词、日志查看与取消/恢复。
- 固定 DSH 模型路由已完成[真实模型与 H20 验收](docs/status/v071-model-relay-acceptance-20261105.md)，转发仍需显式启用，性能提升未确立。历史 `0.7.0` 的[冻结支持清单](docs/testing/v07-support.md)保持原样。
- 运行模式：DSH 外层驱动上下文、生成与迭代（**2026-12-08 起旧内层循环已退役** —— `operator_run` / `operator_repair` / `operator_bench` 从工具面删除，写核回到外层模型；见 [退役记录](docs/architecture/legacy-loop-retirement-20261208.md)）
- DSH 默认配置为绑定后的主模型请求执行任务级调用与输出预留硬门；同会话恢复保留原任务和预算，`operator_resume` 返回候选与证据引用。任务结束后可讨论，用户在新一轮直接提出新任务，由 DSH 自动准备独立任务；`/op new` 保留为手动入口。绑定前准备和辅助调用不在该限额内，费用未知。
- DSL：Triton / CUDA 为主；后端接口预留模板型后端

## 30 秒开始

默认开发版本为 **Python 3.12**，由仓库根目录的 `.python-version` 固定；包的最低兼容版本仍为 3.9。
使用 uv 时可运行 `uv venv --python 3.12`，然后激活 `.venv`。

```bash
# 依赖极少，本仓库没有 requirements.txt
pip install numpy            # 必需：参考实现 / MockGPU
pip install torch triton     # 仅真机执行需要

# 全部单元测试（离线，不碰 GPU / LLM）
python -m pytest tests/ -q

# 零依赖演示：亲眼看一下「判定链能不能被外层串起来」
# ⚠️ 它默认用 output/kernel_db.jsonl 那个 KernelDatabase（会往语料追加 retrieved 事件），
#    所以先把三个落点指到仓库外 —— 与跑测试同一个理由：
OPERATOR_AGENT_OUTPUT_DIR=/tmp/oa-demo/out \
OPERATOR_AGENT_LOG_DIR=/tmp/oa-demo/log \
OPERATOR_AGENT_KERNEL_DB=off \
python3 benchmarks/demos/demo_hitl_chain.py

# 真机端到端（需要 GPU + ~/.ssh/config 里的别名）
# ⚠️ 2026-12-08：根目录的 test_nvidia_*.py 已随旧内层循环退役**物理删除**，
#    「一条命令跑完 LLM 全流程」的入口**不再存在** —— 写核回到外层模型后，
#    真机全流程由宿主（DSH）走 prepare → verify → status 驱动。
#    仓内真机驱动（benchmarks/drivers/*_h20.py）的执行段现在会**显式报错**停下，
#    判据层的前半段（计划冻结、授权哈希、准备、claim、清理、留痕）仍然可跑。
```

> ⚠️ 请始终用 `python -m pytest tests/`：`pyproject.toml` 已设 `testpaths`，裸跑也只收集
> `tests/`，不会扫到根目录那几个需要真机的 driver 或 vendored 的 `triton/` 检出。

日常循环不必跑全量（全量约 12 分钟，含真实 DSH/沙箱子进程）：`tests/acceptance` 整组和
LeetCUDA 评分器子进程自测标了 `slow`，`-m "not slow"` 可跳过；进程/截止/取消敏感的用例标了
`serial`，并行运行时须单独串行。常用组合：

```bash
python -m pytest -q -m "not slow and not serial" -n 4 --dist loadfile    # 日常，约 80 s
python -m pytest -q -m "slow"                                             # 验收组，约 4 min（普通终端）
python -m pytest -q -m "serial"                                           # 时序组，约 20 s
python -m pytest -q                                                        # 全量（封版前），约 12 min
```

> 需要 `pytest-xdist`（`uv pip install pytest-xdist`）。并发度别开到 `-n auto`：
> 本机 11 核实测会让几个依赖时序/共享状态的用例偶发失败（`-n 4` 连跑两遍全绿）。

## 先读哪份文档

本仓把同一个「事实」按**边界**拆成三份，读之前先记住这个分工（设计规范 §0.1）：

| 文档 | 只回答 | 不回答 |
|---|---|---|
| [设计规范](docs/design/autonomous-operator-agent-design.md) | 应该是什么：接口 / 不变量 / 状态机 / schema / 验收标准 | 现在做到了哪一步 |
| [实现状态](docs/status/autonomous-operator-agent-status.md) | 现在是什么、被哪条守卫守着、边界在哪 | 应该是什么 |
| [研究日志](docs/research/CHECKLOG.md) 与[研究索引](docs/research/README.md) | 为什么这么改、哪次实验推翻了什么 | 当前口径（历史结论**可被推翻**） |

除此之外：

- **长期产品路线**：[算子开发助手：可用版本迭代路线](docs/design/operator-development-product-roadmap.md) —— v0.7 基础闭环 → v0.8 优化增强 → v0.9 业务接入 → v1.0 稳定发布 → v1.1 团队复用 → v1.2 批量运行；每版的用户工作流、交付与验收条件，未来版本均为计划
- **方案评审（2026-10-26）**：[算子开发方案评审](docs/design/operator-development-review-20261026.md) —— 当前入口与设计的一致性、生成质量与成本证据、后续改进优先级；评审建议不替代设计规范
- **插件封版待执行计划**：[收尾顺序与验收清单](docs/design/dsh-operator-completion-plan-20261026.md) —— 证据留存、任务取消、资源预检、当前入口验收、整体对照及交付包
  ；[S0 固定起点验收](docs/status/dsh-operator-s0-20261026.md) —— 工作区快照、实际入口能力、历史证据清单与持久归档
  ；[S1 独立留存验收](docs/status/dsh-operator-s1-20261026.md) —— 每轮源码、完整判定、报告、修复/探索证据与回归记录
  ；[S2 取消与中断验收](docs/status/dsh-operator-s2-20261026.md) —— 按实例取消、MCP/CLI 中断、本机清理和预算保留
  ；[S3 资源预检修复](docs/status/dsh-operator-s3-20261026.md) —— 混合精度、配置作用域、明确存储证据与未知状态
  ；[S5 有限范围结项](docs/status/dsh-operator-s5-closeout-20261030.md)与[三分钟演示/简历口径](docs/design/dsh-operator-s5-resume-demo-20261030.md) —— 真实插件闭环、脱敏案例及独立批次结果；完整重复对照未完成，未建立插件整体增益
 ；[S6 安装与交付验收](docs/status/dsh-operator-s6-acceptance-20261030.md) —— 本地工件安装/卸载、离线证据包和演示材料；按用户决定不录制视频
- **操作指南**：[docs/user_guide.md](docs/user_guide.md) —— 安装、示例、宿主路径参数、环境变量全表
- **无 GPU 的功能检查**：[FakeBackend 使用说明](docs/testing/fake-backend.md) —— 脚本模型、故障场景、预算/取消与测试结果隔离；真实 GPU 验收另行执行
  ；[一期 A/B 自动执行与回放](docs/testing/phase1-rehearsal.md) —— 八格离线演练、统一预算核对、独立终评和带来源的事件汇总
  ；[模型 / SSH / DSH 入口接入](docs/testing/phase1-connected.md) —— 显式模型与 GPU 身份、共同预算、独立终评；正式同卡对照另行冻结
  ；[v0.7 候选安装与交付](docs/testing/v07-delivery.md) —— Python 3.12、wheel/tgz 干净安装、随包离线示例、导出与回退
- **生成与修复质量**：[共享规约、诊断与固定任务对照](docs/design/operator-quality-improvement.md) —— 插件修复闭环、离线回放和真实评测入口
  ；[预检与同候选配对](docs/design/operator-quality-paired-evaluation.md) —— 模型调用前检查环境，生成一次、独立比较两种修复策略
  ；[三候选完整 L2 筛选](docs/design/operator-quality-portfolio.md) —— 三种生成策略、首槽基线、完整费用与失败记录
  ；[十任务 H20 实测](docs/research/operator-quality-portfolio-20261024.md) —— 首槽 8/10、组合 9/10，区分数值失败与预检未知
  ；[边界修复验收](docs/research/operator-quality-boundary-fixes-20261024.md) —— 三项固定问题验证通过，新生成首槽 2/2、全部候选 3/6
  ；[编译与列 stride 诊断](docs/design/compile-repair-diagnosis.md) —— 绑定实际编译节点、可信单列输入与 rank=2 寻址证据
  ；[重复故障修复对照](docs/research/operator-quality-diagnosed-repair-20261024.md) —— 两组各修好 2/2，新增诊断覆盖 2/2，额外修复收益 0
- **DSH 插件（判定层工具面）**：[实现说明](docs/design/dsh-plugin-implementation.md)（契约/状态机/拒绝码/扩展点）
  与[方案评估](docs/dsh-plugin-evaluation.md)（为什么是这个形态、真机读数）；
  可安装壳在 [integrations/dsh-operator/](integrations/dsh-operator/README.md)，
  安装形态（profile / 组合包 / 手工条目的区别，为什么 GUI 看不见）见
  [DSH profile 与组合包](docs/design/dsh-profile-and-bundles.md)
  ；[内层/外层模型的分工边界](docs/design/hitl-generation-boundary.md) —— 写核与搜索为什么归内层、
  这条边界目前只是建议性的、以及启用生成工具的判据
  ；[H20 冻结验收（2026-10-30）](docs/status/dsh-operator-gpu-freeze-20261030.md) ——
  v0.6.0 的 4096³ `valid` L3、§14 冒烟与 launch/冲刷复标
  ；[GPU2 中断与后续任务验收](docs/status/gpu-interrupt-recovery-20261030.md) ——
  常驻 SSH 默认精确清理，真实执行中取消/超时后两个新任务均完整 L2 12/12 通过
- **阅读路线**：设计规范 §0.2 给了按依赖顺序的读法；**实现状态 §五** 是一张
  **机制 → 代码位置 → 守卫**的对照表，它才是本项目的目录
- 根目录**没有** `CLAUDE.md`：原件的规范 / 状态 / 历史混在一起，已按治理规则（§25）归档到
  [docs/archive/CLAUDE-md-archived.md](docs/archive/CLAUDE-md-archived.md)

### 磁盘上什么在仓里、什么不在

工作树约 1.0 GB，其中 905 MB 是 `triton/` 本地检出；1.0 GB 的审计证据（各批次冻结计划、
候选、判定回执、GPU 快照）**不在仓内**，仓里只有 `output` → `~/op-agent-evidence/output`
的符号链接。为什么这样：那些证据既不可 diff，也不该被 `git status`/`rg`/`find` 每次扫过，
而 `.gitignore` 让任何提交都不会提醒它正在膨胀。位置、重建方式与注意事项见
[docs/research/evidence-location.json](docs/research/evidence-location.json)；
布局由 [tests/hygiene/test_repo_layout.py](tests/hygiene/test_repo_layout.py) 守住（根目录白名单、
平铺目录条目预算、缓存与产物禁止入库、证据目录只能是链接）。

## 代码怎么读

规范 §1–§19 的编号是**稳定契约**：代码注释按号引用它（想复算：
`grep -rho '设计 §[0-9]' operator_agent/*.py | wc -l`，本轮 111 处）。所以读任何模块的第一步，
是读它 docstring 顶部的 §号，翻到规范那一节，再回来看代码。

逻辑依赖顺序是 **先可信 → 再可搜 → 最后可生成**。推荐这条路线：

包里按**层**分五个子包（2026-10-31 起；`operator_agent/` 根目录只剩 `__init__.py`）。

> **2026-12-08**：旧内层循环退役 —— `from operator_agent import Conductor` **不再可用**
> （`Conductor` 与 `Router` 随 `operator_agent/app/conductor.py` 一起删除）。
> 现在包根导出的是宿主路径那一套（`TaskSchema` / `MockGPU` / `KernelDatabase` /
> `LLMClient` / `RemoteExecutor` …）。退役清单与覆盖缺口见
> [旧内层循环退役记录](docs/architecture/legacy-loop-retirement-20261208.md)。

1. `core/` —— 词汇与产物：[schemas.py](operator_agent/core/schemas.py)（`TaskSchema` /
   `SourceSpec` / `TargetSpec` / `ConstraintSpec`）、`contract.py`、`run_contract.py`、
   `artifact_store.py`、`kernel_db.py`
2. `decide/` —— 判定：`verifier.py` → `measurement.py` → `eligibility.py`，
   以及 `correctness*`、`anticheat`、`reference*`、`resource_check`
3. `execute/` —— 执行：[remote_executor.py](operator_agent/execute/remote_executor.py)、
   `exec_guard.py`、`task_budget/cancellation/clock`、
   [remote_scripts/run_kernel.py](remote_scripts/run_kernel.py)
4. `generate/` —— 生成侧：`single_candidate_coder.py`（一次调用出**一个**候选）、
   `host_context.py`（宿主路径的上下文材料）、`generation_spec.py` /
   `generation_context.py`（共享规范与上下文校验）、`prompt_manager.py`、
   `repair_*` / `optimize_diagnoser.py` / `bounded_repair.py` / `search_objective.py`，
   以及 [prompts/](operator_agent/prompts) + [skills/triton_skill.md](operator_agent/skills/triton_skill.md)
   —— ⚠️ **2026-12-08**：`agents.py` / `coder_pipeline.py` / `fixer.py` 等 11 个旧内层
   循环模块已物理删除；「多轮 agent」这个形态不存在了
5. `app/` —— 入口与编排：`cli.py`、`mcp_server.py`、`hitl_tools.py`、
   `host_workflow.py`、`framework_accept.py`、`tool_calls.py`
   —— ⚠️ **2026-12-08**：`conductor.py`（`Router` 与主循环 `_execute_inner()`）与
   `autonomous.py` 已物理删除

依赖方向是单向的：`app → generate → decide → execute → core`（由
[tests/hygiene/test_repo_layout.py](tests/hygiene/test_repo_layout.py) 与各层 docstring 守着）。

## 目录结构

```
operatorAgent/
├── operator_agent/          # 核心包（按层分组，根目录只有 __init__.py）
│   ├── core/                # 词汇/契约/产物：schemas contract run_contract artifact_store kernel_db …
│   ├── decide/              # 判定：verifier measurement eligibility correctness* anticheat reference* …
│   ├── execute/             # 执行：remote_executor exec_guard task_budget task_clock mock_gpu …
│   ├── generate/            # 生成侧：single_candidate_coder host_context generation_spec prompt_manager repair_* …
│   ├── app/                 # 入口与编排：cli mcp_server hitl_tools host_workflow framework_accept tool_calls
│   ├── ops/  prompts/  skills/   # 资源与内嵌子包
│   └── __main__.py          # `python -m operator_agent` 的委托入口
├── remote_scripts/          # 远端执行载荷（run_kernel.py）
├── tests/                   # 按用途分三层（见下）
│   ├── conftest.py  fixtures/  golden_regression.py  # 共享夹具与 golden harness
│   ├── unit/                # 179 个单模块/单机制用例（2026-12-08 旧内层循环退役后）
│   ├── acceptance/          # 5 个批次验收（协议、网关、隔离、交付）
│   └── hygiene/             # 仓库守卫：打包、凭据扫描、布局预算、契约冻结
├── benchmarks/              # 按用途分目录（见下）
│   ├── probes/  verify/  calibration/  measurement/  demos/
│   ├── drivers/             # 真机驱动（*_h20 同族；执行段随旧内层循环退役 → 显式报错）
│   └── experiments/s4 s5 misc/   # 批次实验与服务
│   └── _scratch.py _remote_bench.py …   # 多个驱动共用的私有辅助
├── docs/                    # design / status / research / user_guide
├── output -> ~/op-agent-evidence/output   # 审计证据的**符号链接**，!不! 在仓内
├── logs/                    # 运行期日志（gitignored）
└── triton/                  # 本地 vendored 检出（gitignored）
```

## 配置

`config.yaml` **不是生效配置** —— 全仓没有 `import yaml`，它零消费者。真正生效的是三处：
`SSHExecutor.__init__` 的默认值、driver 里的 `build_llm()` / `ssh_config()`、以及环境变量。
[config.example.yaml](config.example.yaml) 保留为这些默认值的**可读索引**（改环境时请三处同步）。

常用环境变量（全表见 [user_guide](docs/user_guide.md) §4.2）：

| 变量 | 作用 |
|---|---|
| `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` | LLM 端点与凭据 |
| `REMOTE_SSH_HOST` / `_PORT` / `_USER` / `_KEY` | 真机连接（推荐用 `~/.ssh/config` 别名） |
| `OPERATOR_AGENT_OUTPUT_DIR` / `OPERATOR_AGENT_LOG_DIR` | 产物与日志落点（跑测试时指到仓库外） |
| `OPERATOR_AGENT_KERNEL_DB` / `OPERATOR_AGENT_FAILURE_DB` | 经验库路径；取 `off` 则关闭持久化 |

## 仓库纪律（改代码前请读）

- **凭据不进仓**：真实主机名 / IP / 用户名 / 密钥路径一律走 `~/.ssh/config` 与环境变量。
  [tests/hygiene/test_repo_hygiene.py](tests/hygiene/test_repo_hygiene.py) 会机械扫描所有已跟踪文件里的凭据形态
  （含家目录绝对路径与真实端口），命中即红。
- **`config.yaml` 不进仓**：它含真实值，已被 `.gitignore` 忽略；模板是 `config.example.yaml`。
- **根目录的 `_*.py` 是临时脚本**：由 `.gitignore` 的 `/_*.py` 忽略，**不要 `git add -f`**
  （历史上含过旧凭据）。
- **跑测试不要污染仓库**：运行期无条件落盘（产物与日志），见 [tests/conftest.py](tests/conftest.py)
  如何把 `output/` 与 `logs/` 重定向到 tmp。
- **改实现要留守卫**：本仓的验收标准是「一条能变红的守卫」，而不是一句描述 ——
  规范章节 → 守卫的对应关系见[实现状态 §五](docs/status/autonomous-operator-agent-status.md)。

## 回归与真机

```bash
python tests/golden_regression.py compare   # exit 0 无回归 / 1 有回归 / 2 期望过期需人签认
python3 benchmarks/demos/demo_spine_local.py      # 零依赖：看脊柱判定（会写 output/，见上文 ⚠️）
python3 benchmarks/demos/smoke_spine_h20.py       # 真机版（要 GPU + ~/.ssh/config 别名）
```

Golden 的 CPU 对照保留真实计时：matmul 比较 GFLOPS，零 GFLOPS 的内存算子比较平均延迟。
`compare` 默认将 mock 产物/日志写到临时目录并关闭经验库持久化，不污染真实运行现场；
旧失败基线或缺失的延迟仍返回 `REVIEW`（exit 2），不会自动刷新 registry 或放宽门槛。

## 版本与依赖

- Python >= 3.9
- **没有 `requirements.txt`**：`numpy` 必需；`torch` / `triton` 真机执行才需要；
  LLM 客户端只用标准库 `urllib`（零依赖）

## License

**Apache-2.0**，见 [LICENSE](LICENSE)。版权：`Copyright 2026 the operator-agent authors`（见 [NOTICE](NOTICE)）。
第三方组件（ECharts / Mermaid）保留各自许可，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
