# 阶段 A：真实任务台账、人工投入缺口与场景选择（2026-10-31）

> **2026-12-08 提示**：本文按**当时**的形态写，文中引用的 `operator_agent/app/conductor.py`、`operator_agent/generate/` 下的模块等
> 路径已随旧内层循环退役**物理删除**（这是第二批的事，见[退役记录](../architecture/legacy-loop-retirement-20261208.md)）。
> 本文作为**历史记录**保留，不按新形态改写。

> **2026-11-01 方案修订说明**：本文保留台账与当时决策事实；其中“每次运行当场填表”“贡献矩阵是出口条件”等安排已被用户本轮调整。当前由 Agent 执行两臂并自动汇总机器指标、记录有来源的人工介入事件，不要求用户补跑或填表；人工记录完整度不阻塞阶段推进。人时继续未知，本期不证明节省人时。执行方案与尚待实施的采集能力以 [runbook §0](stage-b-runbook-20261101.md) 为准。

| 项目 | 说明 |
|---|---|
| 文档性质 | 阶段 A 的证据整理与预登记骨架；零 GPU 机时、零模型调用 |
| 对应任务 | [一期清单 T2.1–T2.7](operator-development-phase1-execution-20261031.md) |
| 上游判据 | [产品路线 §2.4](../design/operator-development-product-roadmap.md#L70-L78)、[§5 阶段 A](../design/operator-development-product-roadmap.md#L159-L166)、[§6](../design/operator-development-product-roadmap.md#L230-L277) |
| 还原方式 | 按路线要求优先用**现有任务、代码与实验记录**还原流程；本文不含任何访谈或用户自述 |
| 读数复核 | 表格内每个数字都由本次实读得出（非二手转述）；引用处给 file:line |

## 0. 四条结论

1. **阶段 A 的出口判据不能只靠存量证据达成。** 「谁在哪个环节花时间」需要人工活跃时间，而本仓**从未记录过人时**（§2）。**处置（2026-10-31 定案）**：路线 §5 的条件已按「甲」拆成两半——机器侧的「哪些环节会失败、单次代价多少」留在门槛内（本档 §4 已答），历史人时移出门槛，未来人时由 [T3.7 量具](operator-development-phase1-execution-20261031.md)当场记录（`core/human_ledger.py`：六环节、unknown 缺省、分母恒全、人档与机器秒不折叠）。存量证据只能回答「哪些环节会失败、失败一次花多少机器时间」。
2. **机器侧基线已经能建起来，且失败高度集中在两处**：L3 性能判定（两批独立复现：L2 通过率 100%，而 L3 分别 5/10 与 3/12=25%，加速比中位 0.99x）与 L1/契约形状一致性（matmul 三臂 0/3，全是 `expected 3, got 2` 这类维度不一致）。第 2 处还有**外部同向**证据（§3.1）。
3. **外部一线流程最耗时的前两段，本仓仪器数量为零。** KernelAgent 把循环定为 Profile→Diagnose→Prescribe→Orchestrate→Explore→Measure，并明说人工这套循环「要数天到数周」；而我们的 `TOOL_PROFILER` 与 `TOOL_SHAPE_SWEEP` 都是 `None`（[generate/agent_runtime.py:153](../../operator_agent/generate/agent_runtime.py#L153-L154)，本次实读）。
4. **拿别人的数替这个格子也不行——因为没有人有这个数。** 本轮专门去找「按环节的人工时间百分比」，公开材料里**一条都没有**（§3.1）：只有定性表述、「12 天 / 283 小时」这类**总耗时（含排队，不是人时）**、以及端到端可改份额。所以缺口不在「谁忘了记」，而在**这个口径从没被定义过**；可执行的动作是定义口径并当场测，而不是等回忆。

## 1. 台账：本仓有真实记录的算子任务

单位分列：**调用** = 模型调用数，**token** = DSH 记账输出，**s** = 墙钟，**×** = 对各自基线的加速比。**账单一律未知**（provider usage 缺失）。

| # | 任务 / 族 | 验收目标 | 结局 | 记录的投入 | 卡点与出处 |
|---|---|---|---|---|---|
| L1 | 30 次三臂对照（3 matmul / 4 layernorm / 3 softmax × A 裸 DSH、B +CLI、C +插件） | 完整 L1+L2 + 套件 + 输入保真 | A 6/10、B 5/10、C 7/10；**matmul 0/3 三臂全灭**（8 失败 + 1 unknown） | 调用 23/33/34；token ≈11.7k/15.4k/15.8k；通过运行 111–123 s（其中约 100 s 是 GPU 验证，**不能当性能指标**） | 任务提示与评测器维度不一致：`expected 3, got 2`；[s5-formal-results:21-46](../status/dsh-operator-s5-formal-results-20261028.md#L21-L46) |
| L2 | 24 格协作研究（6 任务 × A/C × 2 重复） | 同上，最多 72 次验证 | 12 passed / 0 failed / **12 unknown**（1 次设施中断 + 11 格未执行） | A 76 调用 / 2571.281 s；C 46 / 2016.817 s；13 格耗时 4896.627 s | DSH `pi-ai stream idle timeout after 300000ms` 停在 13/24；C 用 `check.py` 7 次、`operator_verify` 0 次；[s5-cooperative-study:31-50](../status/dsh-operator-s5-cooperative-study-20261029.md#L31-L50) |
| L3 | 性能 A/C：LayerNorm 16384×6144、Matmul 4096³ | ≥1.05× 且两次 L3 确认 | LayerNorm C−A 只有 **1.34% / 0.24%**，且 C 终稿 SHA 等于种子 SHA；Matmul C **0.9867×**（更慢）、A `call_budget_exhausted` 无终稿候选 | 18/20/19/24 调用；138 次调用合计；L3 配对样本 195/191/47/193 | [s5-kernel-performance-results:11-14,47-49](../status/dsh-operator-s5-kernel-performance-results-20261030.md#L11-L14) |
| L4 | 端到端成功率量具（matmul 4096³ + layernorm）。**两个批次、两个 `git_head`**：`20260928_174223`（6 运行 / 12 轮，856 s）与 `20260929_142830`（6 运行 / **16 轮**，1096.7 s、208,233 token、`git_head 4e80b13`） | L1→L2→L3 逐级 | 批次一 **L1 10/12=83.3%、L2 10/10=100%、L3 5/10=50%**，加速比中位 **0.99x**（min 0.9697 / max 1.3196），任务成功 5/6。批次二 **L1 12/16=75%、L2 12/12=100%、L3 3/12=25%**，任务成功 3/6 | 856 s 墙钟；真实 token 总量 166,345（批次一，修正后）；派生成本 `cost_usd` 逐运行留存（如 0.01845 / 0.009436 / 0.017044） | 失败全在 L3 的 ±3% 刀刃上；**33% 首轮 L1 失败，每次代价一整轮 ≈20 s + 22k token**；[research/48:138-172](../research/48-端到端成功率量具.md#L138-L172)、[:193-196](../research/48-端到端成功率量具.md#L193-L196)、[:302](../research/48-端到端成功率量具.md#L302)；两批 aggregate 本次直读自 `output/harness/*/pass_rate.json`。**L2 全通过与「L3 才是瓶颈」在两批上同时复现** |
| L5 | 插件修复验收：LayerNorm 注入方差缺陷 | 经插件走 判→修→再判 | 首判 `accepted=false`（max err 2.42546，缺 `/n_cols`）→ 追加 L2 **12/12**，max err 2.38e-7 | 9 调用 / 170.009 s；恢复轮 106.086 s、**0 新调用** | [s5-plugin-repair-acceptance:27-46](../status/dsh-operator-s5-plugin-repair-acceptance-20261029.md#L27-L46) |
| L6 | 一次真实会话：手搓 vs 插件（matmul 4096³ fp16，同一契约 `ee6734fa…`） | 同一契约的 L1/L2/L3 | 手搓 **1.0568x**（独立复核确认）vs 插件 `operator_run` **1.0036x** | 79 次工具调用：`bash` 45、`write/edit/read` 24、`operator_verify` 3、**`operator_run`/`repair`/`status` 0** | 用户绕开委托执行、自己扫 tile；插件模板空间缺 `stages=4` ⇒ 该轴**结构性不可搜**；[hitl-bench-sweep:6-20](../design/hitl-bench-sweep.md#L6-L20)、[:129](../design/hitl-bench-sweep.md#L129) |
| L7 | LeetCUDA pilot 20 题（MockGPU 对拍） | NumPy 参考一致 | **15/20 = 75%**；失败种类 crash 3 / interface 1 / numeric 1 | 族：activation 4/7、norm **1/3**、gemm/softmax/reduce/transpose/elementwise/embedding 满分；难度 easy 72.7% / medium 71.4% / hard 100% | 本次读自 `output/leetcuda_bench/agent_full20/results.json` 的 `aggregate`；同批 `llm_calls` 字段为 0，**该批量投入不可核**（见 §9） |
| L8 | Golden 4 例 CPU/MockGPU 回归（matmul 256×64×128、softmax、layernorm、relu） | 与登记基线一致 | 首跑 3 PASS / 1 FAIL，复核 4 PASS；Softmax 0.0869 ms vs 历史 0.0062 ms | 仅 5 个计时样本，max=0.3761 ms 占总耗时 86.6%；**0 模型调用** | CPU 计时长尾，根因未确立，未追改基线；[gpu-interrupt-recovery:49-51](../status/gpu-interrupt-recovery-20261030.md#L49-L51) |

## 2. 从未被记录的字段（这是阶段 A 的硬缺口）

| 字段 | 现状 | 证据 |
|---|---|---|
| **人工活跃时间 / 人时** | **无任何读数**。全 `docs/` 里像「人时」的字面只有 `无人时 peers=0`，指的是同卡并发对手进程，不是人 | [CHECKLOG:1682](../research/CHECKLOG.md#L1682)（唯一的近似）；路线把该字段列为**待收集**而非数据：[§2.4](../design/operator-development-product-roadmap.md#L70-L78) |
| 人工时间的唯一近似 | 一次会话的**工具调用分布**（79 次、45 次 bash、「≈2–4 分钟」）——是散文估算、不可复现，且计的是调用次数，不含阅读/决策/等待 | [hitl-bench-sweep:8-16,137](../design/hitl-bench-sweep.md#L8-L16) |
| 环节位置 ≠ 环节时长 | 每条记录带 `first_candidate_write_step` / `first_verification_step`，但字段自述 `model_step_basis = ordinal ... not provider API calls` | 例如 `output/plugin_completion/20261029-s5-cooperative-study-v1/execution/records/*.json` |
| 账单金额 | **分两类，都还不能当账单**：① S5 各批 provider usage 全部缺失 → 成本一律未知（[s5-kernel-performance-results:34](../status/dsh-operator-s5-kernel-performance-results-20261030.md#L34)）；② harness 批次**有** `cost_usd`（逐运行，如 0.01845），但它取自 `LLMUsageTracker.summary()['total_cost_usd']`，即**价格表 × token 的派生值、不是发票**；且 [harness_pass_rate.py:283-290](../../benchmarks/drivers/harness_pass_rate.py#L283-L290) 自己记着「第一版读错了键，于是整场测成 0」 |
| 部署 / 接入 / 端到端业务结果 | **代码与设计里没有这个阶段**：Conductor 状态机止于 `REPORT`（[设计 §状态机](../design/autonomous-operator-agent-design.md#L646)）；只有路线把「业务交付结果」列为一个层次 | [roadmap:35](../design/operator-development-product-roadmap.md#L35) |

⇒ 可复现的机器时间线是有的（`phase-events/verification-event-*.json` 的 `started_at/completed_at`、`tool-calls/<id>/run-status.json`、`execution/records/*.json` 的 `wall_seconds` 与 `first_complete_correct.elapsed_seconds`），但**它们全是等待与机器耗时，不能替人时**。

⇒ 这一格自 2026-10-31 起**不再要求历史补齐**：量具已落（[core/human_ledger.py](../../operator_agent/core/human_ledger.py) + 15 条用例 + 8 行变异表全拦），阶段 B 的每次运行当场填表。

## 3. 外部一线流程（T2.3；这是公开资料核查，不是本项目用户访谈）

来源：**PyTorch 官方博客 KernelAgent**（2026-03-06，本次 2026-10-31 直接抓取全文核对；页面可能变更，复用时重核）。

| 他们的环节 | 做什么 | 关键读数 |
|---|---|---|
| Profile | ProfilerAgent 用 Nsight Compute 采硬件指标（DRAM 吞吐、L2 命中、warp stall、SOL） | 指标以结构化字典交给下一段 |
| Diagnose | SOL 做 roofline + LLM 找根因，产出 `BottleneckReport` | 示例：memory-bound，70.3% DRAM，long-scoreboard 37.69%，occupancy 30.08% |
| Prescribe | 结合 GPU 规格与配方库给具体修法 | 例：加 `num_stages` / 降 BLOCK_K / 控寄存器 |
| Orchestrate | 汇总历史轮次 + reflexion 定搜索策略 | reflexion 明确记「诊断对但修复无效，性能退化 37.4%」 |
| Explore | 多 worker 并行探不同修复（beam，2 核 × 2 瓶颈 = 4 worker） | Round1 4/4 成功、Round2 3/4 |
| Measure | 先对拍正确性再测性能（warmup 25 / repeat 100 / 基准锁） | 逐轮 7.80 → 4.0457 → 3.1118 ms |

他们的头条：100 道 L1 KernelBench 上，对同 correctness-only 基线 **2.02x**、对默认 `torch.compile` **1.56x**（赢 65/100），H100 roofline 效率 **89%**；单个 matvec 案例经 4 次**架构性**改动 9.52 → 6.80 → 6.20 → 4.03 → **1.95 ms**，每次由寄存器压力/占用/合并访存指标定瓶颈；文中明说工程师手工做这套循环「**通常要数天到数周**」，且大部分收益在首轮拿到、之后靠 hill-climb；停止判据是「连续轮次在 roofline 效率与运行时间上都无有意义改善」。

**与本仓的对照（这才是阶段 A 的产出）**：他们最前两段（Profile / Diagnose）在本仓是 `None` —— 我们既采不到指标也没有瓶颈分类，所以「读性能数据—提假设—排实验—判结果」这个外部认定的人工耗时主环节，我们**连基线都无从测量**（[roadmap §5.1](../design/operator-development-product-roadmap.md#L180) 也要求把已有与新增分开写）。路线里另外两条实践（Meta GDPA、NVIDIA 工具链）**本次未重新核查**，沿用路线 §2.3 的记录与核查日期。

### 3.1 追问：有没有人给出「按环节的人工时间百分比」——没有（2026-10-31 核查）

因为本仓缺的就是这个数，本轮专门去找外部能否代替。**结论：公开材料里找不到任何按环节拆分的人工时间百分比**，能找到的只有定性表述、总耗时、或端到端可改份额。逐条如下（访问日期均 2026-10-31）：

| 来源 | 它说了什么 | 是不是人时 |
|---|---|---|
| [KEET, arXiv 2605.04467](https://arxiv.org/abs/2605.04467) | 开发者「spend significant time analyzing and comparing profiles」——**唯一明确把「解读性能指标」点名为成本环节**的来源 | 定性 |
| [Harness Engineering, arXiv 2607.17979](https://arxiv.org/abs/2607.17979)（Baidu，MLSys-26 FlashInfer，B200） | 附录 Table 5「**Human and Agent Contribution Matrix**」把人与 agent 的贡献按 目标与指标 / harness 与工具 / 参考与检索 / 搜索策略 拆开；明说「humans design the harness, curate references, decide evaluation budget, and make final promotion decisions」 | **最接近「谁在干什么」的公开读数，但是定性的、不是分钟** |
| [FuriosaAI RNGD 案例, arXiv 2610.38329](https://arxiv.org/abs/2610.38329) | 「Our run lasted **12 days (283 h)**」，人只提交任务文件 | **总耗时≠人时**：这是机器与排队时间，恰是我方路线 §6.3 禁止混用的那种 |
| [NVIDIA 博客：Spark UDF 改写, 2026-10-13](https://developer.nvidia.com/blog/rewrite-apache-spark-udfs-gpu-acceleration-ai-agents/) | 「on the order of **hours rather than days or weeks**」 | 量级表述，供应商自述 |
| [KernelBench, arXiv 2502.10517](https://arxiv.org/abs/2502.10517) | 「writing them is a time-consuming challenge」；「it took **5 years** from the release of the Transformer architecture to obtain performant kernels」 | 定性 + 历史数字 |
| [Astra 2509.07506](https://arxiv.org/abs/2509.07506) / [TritonBench 2502.14752](https://arxiv.org/abs/2502.14752) / [综述 2601.15727](https://arxiv.org/abs/2601.15727) | 「time-consuming engineering cycles」「labor-intensive…trial and error」「notoriously time-consuming and non-scalable」 | 全部定性 |
| [arXiv 2609.21058](https://arxiv.org/abs/2609.21058) | 端到端可改份额被量化：transformers 上 **80–86% 运行时间花在 cuBLAS GEMM 与 FlashAttention，把真实的端到端改善限制在约 1%**；「Benchmark results supply σ and are silent on s」 | **量化，但量的是可改份额不是人时** |

四条直接可用的推论：

1. **本仓缺这个数不是本地孤立缺陷，而是全行业没有这个口径。** 那么「等有人回忆出来」就不是可执行的路线，能执行的是**定义口径并从现在起测**。
2. **接口/契约问题被外部独立复现。** [AgentKernelArena, arXiv 2605.16819](https://arxiv.org/abs/2605.16819)：「The dominant failure mode is a missing or malformed `PYBIND11_MODULE` entry point」——失败在**接线与入口契约**而非数值。这与本仓 matmul 三臂 0/3 全是 `expected 3, got 2` 同向，使 §4 的第 2 位从「我方单批」升级为「外部同向」。
3. **接入阶段全行业都没有小时数。** [Sakana 2509.14279](https://arxiv.org/abs/2509.14279) 明确「many LLM-optimized kernels fail to translate their benchmark performance to real-world applications due to…diverse input shapes, precision requirements, and integration with existing frameworks」；Astra 虽有把核接回 SGLang 的 post-processing 步骤，也**没报耗时**。所以本仓「没有接入阶段」是与外部一致的缺口，不是独有的偷懒；但 2609.21058 的「端到端约 1%」提醒：**kernel 达标不等于业务收益**，两档必须分开报。
4. 一条不得混用的提醒：2609.21058 的「约 1%」与我方 A/C 实测的 C−A 1.34%/0.24% **是两个不同的量**（前者是端到端可改份额，后者是同预算下两个候选的相对差），数值巧合不构成证据。

可达性备注：`export.arxiv.org`（仅 https）、`arxiv.org/html`、`developer.nvidia.com`、`sakana.ai` 本机直连可；`pytorch.org` 本轮一度返回 200 但博客索引里检索不到该篇（同一条 URL 在本会话早些时候可正常取全文）——**按主机名记，别把一次失败当不可达**。

## 4. 环节排序（频率 × 问题成本，只用有读数的行）

| 排序 | 环节 | 频率证据 | 单次代价 | 证据强度 |
|---|---|---|---|---|
| 1 | **L3 性能判定 / 是否值得继续** | L4 全部失败都在这里；批次一中位 0.99x，批次二 **L3 仅 3/12=25%**（两批、两个 `git_head` 同向）；L2 在两批都是 100% | 一整轮预算，且门槛设在哪决定成败（L4 自述「量的是门槛位置不是能力」） | **强：两批独立复现**；外部 KEET 也把「解读 profile」点名为成本环节 |
| 2 | **L1 接口 / 形状契约一致性** | L1 行 matmul 三臂 0/3；L4 批次一 33% 首轮失败、批次二 L1 通过率 12/16=75%（即 4/16 轮卡在 L1） | ≈20 s + 22k token（一整轮 Fixer） | **强：我方两批 + 外部同向**（AgentKernelArena：主导失败是入口/接线契约，不是数值） |
| 3 | **委托执行被绕过** | L6 一次会话里 `operator_run`/`repair` 使用 **0** 次 | 整条产品主张失效的风险 | 弱：n=1，但方向明确 |
| 4 | **传输 / 宿主中断** | L2 停在 13/24（300 s idle timeout）、L1 行 C 组 12 次后断流、`TRANSPORT` 未知 | 整批未执行，只记 unknown | 中：多次但异质 |
| 5 | **测量有效性与共享机污染** | 工具开销 99.8%（8.6 s 墙钟对 18.8 ms 读数）、`launch floor` 实为空闲等待、配对排名 6/10 反转 | 判据方向错，代价不可计 | 中：[32](../research/32-吸纳Triton-do_bench计时口径.md)/[34](../research/34-util快照去污染复核.md)/[56](../research/56-共享机测量保真与记录的可核性.md)/61/62 |
| — | **接入 / 端到端业务结果** | 无阶段、无读数 | **未知** | 无：不可建基线 |

## 5. 场景选择（T2.4）

选 **1 条完整工作流**：在目标硬件上对**已有正确实现**做性能确认与优化（LayerNorm 大形状 + matmul 尾段类），不是从零生成算子。

一句可反驳的理由：**在所有有记录的运行里，正确性几乎不是瓶颈（L2 10/10、layernorm/softmax 接近满），失败集中在「L3 判定」与「契约形状一致性」两处；因此先缩短「值不值得继续优化」的判定过程，比再生成一个候选更能省达标时间。**

推翻条件：一旦 §6 的真实人时读数显示工程师实际卡在写核与编译（而非判定与形状契约），本选择作废，改从第 2 位（L1/契约）起。

## 6. 复盘提纲（T2.2 字段表，必须由人来填；本轮一律记「未知」）

任务与验收标准 / 当时用的工具与助手（含是否用 AI）/ 逐环节**人工活跃时间**与实际等待 / 反复失败的原因 / 最终是否接入 / 哪些环节愿意委托 / 额外配置与纠错成本。

选任务的标准（T2.1）：3–5 例，每例须有可描述的输入范围、精度要求、目标硬件、参考实现与预算；优先「最近完成或卡住」的真实任务；允许用当事人自己的既有代码与实验记录还原。

**本文不替人填这些格子。** 上一节排序里第 1、2 位已经能用存量证据成立，第 3–5 位需要人时读数才能定。

**从下一次运行起改用形式**：这四格不再依赖回忆，而由 [T3.7 量具](../../operator_agent/core/human_ledger.py)当场记录（`involved / action / reason / minutes_band`，缺省 `unknown`、未答进分母、人档与机器秒分列）。本节提纲保留为**历史任务的唯一补救途径**——若将来真的找回了某次的人时，按同一字段补记，并注明是事后追认而非当场读数。

## 7. T2.5 预登记骨架（跑之前必须钉死；门槛待人确认）

| 项 | 本期建议 | 依据 |
|---|---|---|
| 主评价问题 | **固定开发预算**（预算结束时达标任务数、最终性能） | 固定验收目标依赖同条件 A/C 对照，而 H20/P800 已下线、那条主张永久不可补 |
| 收益门槛 | **待用户确认**。两个约束必须先摆出来：门槛设在 1.00x 时量到的是门槛位置（L4 实测中位 0.99x、±3% 刀刃）；预注册 1.05× 在 A/C 上实测只有 1.34%/0.24% | [48:163-172](../research/48-端到端成功率量具.md#L163-L172)、[s5-kernel-performance-results:47-49](../status/dsh-operator-s5-kernel-performance-results-20261030.md#L47-L49) |
| 重复方式 | 同任务同预算至少 2 次独立运行；跨身份禁止同表混报（[重绑记录](delivery-identity-rebind-20261031.md)） | 路线 §6.2 |
| 停止规则 | 预算耗尽、设施中断、或连续轮次无有意义改善即停；不中途改门槛（KernelAgent 用的正是最后这条） | 路线 §5.1 |
| 分母 | 全部已派发任务保留，成功 / 失败 / 未知分列；预登记未执行单列 | 路线 §6.2 |

## 8. T2.6 口径表：单位不得混

| 指标 | 单位 | 取数字段 | 已知陷阱 |
|---|---|---|---|
| 达标任务数 / 率 | 个 | `execution/records/*.json` 终态 | 分母含未执行时必须单列；L2 行「12 unknown」就是这种 |
| 首次正确时间 | s | `first_complete_correct.elapsed_seconds` | `workflow_progress` 只有 ordinal，**不是时长** |
| 验收总时间 | s | `execution-started.json` → 终评 | 含启动与清理；文档已两次警告「不是 GPU 核耗时」 |
| 人工实际投入 | 分钟（自述） | §6 提纲 | **禁止用模型墙钟代替**；本期无读数 |
| 开发资源投入 | 调用数 / token / case 数 / GPU s / 账单 | 账本与 provider usage | 曾因 `CostTracker` 跨运行累加把 token **高估 3.25 倍**（540114 vs 166345）；provider usage 缺失就记未知，[48:216](../research/48-端到端成功率量具.md#L216)、[:411-413](../research/48-端到端成功率量具.md#L411-L413)「不要引用省 61%」 |
| 最终运行性能 | ×基线 + 档位 | ruler / L3 | `utilization.memory` 是时间占比；launch floor 含空闲等待；同核可因 L2 冲刷从 0.895x 翻到 1.346x；配对排名会反转 |
| 业务收益 | 端到端 | 无阶段 | **未知**，不得由 kernel 读数外推 |
| 持续使用 | 人次 | 无记录 | **未知**，属 §6 复盘项 |

## 9. T2.7 无 GPU 还能再榨一层的存量问题（列成待办，不占本期工时）

- `output/leetcuda_bench/agent_full20/results.json` 里 `llm_calls` 为 0：需查这批是否走了模板/`--from-json` 评分路径；若是，其「成功率」不能当 LLM 生成的投入产出读数。
- 48 号已修 token 跨运行累加缺陷，但 540114 这个错值是否还被别处引用需要扫一遍（同条 :411 已禁止引用「省 61%」）。
- 语料不可作分母：2942 产物 / 8017 轮 / **带轴的为 0**（[51](../research/51-可达上界与分母的口径.md)）。
- 44 的峰值显存阈值 4 点未交、47 的重复基数因 n=2 被拒答、76「有希望的区域已穷尽」与 79 的真机复跑结论都欠一次外部资料复核。
- 61/62 两轮显示**工具与传输本身吃掉绝大部分墙钟**（心跳 8.6 s 对 18.8 ms 读数、单臂 1.87 s 里约 1.47 s 是量具自己的策略）：任何阶段 B 的「省时」读数都必须把这一段单独列出，否则会把它算成收益。

## 修订记录

| 日期 | 变更 | 依据 |
|---|---|---|
| 2026-10-31 | 创建：八条真实任务台账、人工投入从未记录的缺口证明、KernelAgent 外部流程核查、环节排序、场景选择与可反驳理由、复盘提纲、T2.5 预登记骨架、T2.6 口径表、T2.7 待办 | 本次实读的 S5 各批与 research 48/51/32/34/56、`hitl-bench-sweep`、`leetcuda_bench/agent_full20/results.json` 的 aggregate、PyTorch 博客全文抓取 |
| 2026-10-31 | v0.2：用户答「没记录过」，于是把「能否用外部读数代替」查到底。新增 §3.1（八条来源、逐条标注是否人时；**结论是按环节的人工时间百分比在公开材料里一条都没有**）；L4 行补入第二批 `20260929_142830`（16 轮、L1 12/16、L2 12/12、L3 3/12=25%、任务 3/6、1096.7 s、208,233 token、`git_head 4e80b13`）→ 排序第 1 位升级为两批复现；第 2 位补外部同向（AgentKernelArena 的入口契约失败）；§2 账单一行改为区分「S5 无 usage」与「harness 有 `cost_usd` 但属价格表派生、且曾读错键测成 0」；结论从三条增为四条 | 直读 `output/harness/*/pass_rate.json` 两批 aggregate 与逐轮结构；[harness_pass_rate.py:283-290](../../benchmarks/drivers/harness_pass_rate.py#L283-L290)；§3.1 所列八个 URL 于本日实际取回并逐条引原文 |
| 2026-10-31 | v0.3：用户选定「甲」，路线 §5 的阶段 A 出口条件已改写（机器侧代价 + 人的出现，历史人时移出门槛），本档结论 1、§2、§6 同步到新形式；T3.7 量具落地（`core/human_ledger.py`、15 条用例、变异表行为分母 8/8 全拦），历史四格改为「事后追认才补」 | [一期清单 §5.1](operator-development-phase1-execution-20261031.md) 的定案记录；`pytest tests/unit/test_human_ledger.py` 15 passed；`benchmarks.calibration.mutation_calibrate --spec benchmarks/mut_specs/human_ledger.py` |
| 2026-11-01 | 新增顶部修订说明：原台账与定案保持历史含义，取消强制当场填表与贡献矩阵出口条件，当前自动执行/记录方案转引 runbook §0；未补写历史人时 | 用户本轮方案调整指令 |
