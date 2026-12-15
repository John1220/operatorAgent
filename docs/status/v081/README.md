# v0.8.1 优化分支进度入口

> **2026-12-08 提示**：本文按**当时**的形态写，文中引用的 `operator_agent/app/conductor.py`、`operator_agent/generate/` 下的模块等
> 路径已随旧内层循环退役**物理删除**（这是第二批的事，见[退役记录](../../architecture/legacy-loop-retirement-20261208.md)）。
> 本文作为**历史记录**保留，不按新形态改写。

更新于 2026-11-18 · 分支 `codex/v0.8.1-optimize`（11 月 14 日由 `codex/v0.9-optimize` 改名）。

> **为什么是 v0.8.1 而不是 v0.9**：产品路线里的 **v0.9 是「业务接入版」**（把已验证核接进真实
> 框架/模型、端到端回归，见 [产品路线](../../design/operator-development-product-roadmap.md) §5.3），
> 尚未开始。本分支做的是判定缓存、异步验证、任务族选型与性能 parity 测量，是 **v0.8 优化工作的
> 延续**，故按 minor 递增记 v0.8.1，不占用路线的 v0.9 语义。基线分支 `codex/v0.8`。

## 0. 主线（2026-11-18 定）

**v0.8.1 的主线是「已有算子的复现、定位和修复」**，不是从零生成新算子。本版先回答一件事：
给 Agent 一份现有实现和一个真实故障，它能否在固定预算内交付**可复现、通过独立验收的补丁**。
依据见 [专家纪要](../../operator-agent-strategy/README.md)（§3 测试/复现/修复 Agent、§7 首个原型范围）。

已交付四个回放包（一条命令即可重跑，判据含契约哈希、修前源码哈希、级别与具名用例）：

- [编译失败包](../../../benchmarks/repro/fused_ln_compile_20261118/README.md)：`tl.arange` bound 非 2 的幂；
- [尾块数值包](../../../benchmarks/repro/fused_ln_tail_20261118/README.md)：`1×33` 超差 9.96e-02（补齐 lane 计入方差 + 内层 stride 被忽略）；
- [MatMul 非连续布局包](../../../benchmarks/repro/matmul_strided_20261107/README.md)：`4096³` 全过、只有 strided 用例差 9.69140625（写死连续寻址）；
- [Attention 因果掩码包](../../../benchmarks/repro/attention_causal_20261109/README.md)：五条 causal 用例差 1.95e-03，匹配率仍 0.9999（Q 预缩放后舍入到 FP16）。

**修复闭环已验收一例**：同一份坏核、同一预算下两臂都修好并过独立终评
（插件臂 3 次提交 / 1960.5 s，裸臂 1 次提交 / 621.4 s），人工接管 0 次。
这一例只验收"闭环能跑通"，**不构成修复能力差别**（n=1，两臂都一次就中）。

两条并行的工作：

1. **失败修复（主线）**：真实故障 → 一条命令复现 → 补丁 → 独立 L2 回执。下一批用专家实际遇到的
   尾块/步幅/精度问题，普通 DSH 与插件从同一份源码出发，记录达标与否、耗时与人工接管。
2. **融合 A/C v8（已收尾，2026-11-18）**：两对均为 C 达标、A 未达标（+1 / +1），
   序列判 `reproduced`，`formal_gain_claim=true`。回答的是 H20 上从零交付融合核的能力，
   结论只作对照，不并入主线；判据边界见 [融合 A/C 结果](../../testing/v08-fused-ac-preregistration.md#13b-正式轮结果v82026-11-18)。

## 1. 当前状态

- **验证链路增强（已提交 `9fb3ce7`）**：判定缓存与异步验证落地，P0 计量漏计修复 + 文档勘误，
  方向1 任务族选型定案。
- **P1 性能 parity 已完成。** `0c83cd1` 已提交测量和判读工具。真机复测 v6 两臂都交付的三个配对，
  三对 C 臂时延均更高，判为 `C_worse_observed`，`formal_parity_claim=false`（见 §3）。
- **P2 优化诊断闭环已完成正式判读。** 正式两对（pair-1/2）均完整 L2、独立 L3 `valid`；
  pair-1 诊断组低 8.49%、pair-2 仅 0.15%（落当窗带内）⇒ 整轮 `no_increment_observed`，
  `formal_gain_claim=false`；四份终稿均慢于起点核。见 [P2 正式结果](../../testing/v08-p2-preregistration.md#p2-formal-result)。
- **方向2 Q1 真机已跑（2026-11-17，GPU7）。** 16 点确定性参数扫描（零模型调用、字面量机械注入），
  量具判 `no_increment`：best=bs1024-w4 比起点快 1.31%（>噪声门 0.71%，<效应阈 2.5%），15/16 合格，
  复算器重验 58 件证据一致；formal_gain_claim=False，主张留给人。见 [D2 预登记](../../testing/v08-d2-preregistration.md)。
- **D2 整行加载试验已完成，暂缓 Q2。** 同卡独立终评中，整行加载版比 Q1 最佳版慢 26.21%，两份实现
  均通过 32 项 L2 用例，L3 均为 `valid`。[D2 结构试验记录](../../testing/v08-d2-preregistration.md#d2-structure-probe-result)
- **融合 A/C v8 收尾（2026-11-18）。** 两对（反序）均 C 达标、A 未达标：C 两次 `qualified`
  （2.2387× / 2.1801×，各 3 次调用），A 一次 `correct_only`（被冻结的单核静态规则误伤）、
  一次真实失败（尾块 `1x33` 挂，用满 20 次调用）。序列 `reproduced`；边界写在结果节。
- **失败回放包已交付（2026-11-18）。** 27B/medium 的 A 臂候选在 L2 启动期编译失败
  （`tl.arange` bound 非 2 的幂）；修掉后暴露第二个缺陷（补齐 lane 计入方差）。补丁后
  L2 32/32、独立终评 L2 32/32。见 [失败回放说明](../../../benchmarks/repro/fused_ln_compile_20261118/README.md)。
- **融合头寸门已过（2026-11-17，GPU7）。** 新注册 `residual add + LayerNorm` 族（独立参考 primitive、
  32 条显式 case、atol=5e-3 真机标定）。手写融合核 vs eager 两 kernel：**0.331968 ms vs 0.739968 ms，
  快 55.14%（2.229×）**，当窗带宽 0.42%，终评 `valid`、完整 L2 32/32，判 `headroom_confirmed`。
  这是头寸门，不是插件读数；`formal_gain_claim=false`。见 [融合头寸预登记](../../testing/v08-fused-headroom-preregistration.md#10-头寸结果2026-11-17gpu7)。

## 1b. 结项材料（v0.8.1 交付什么）

**给的是"给定故障后的修复闭环"**：一个真实故障 → 一条命令复现 → 补丁 → 独立正确性验收。
不包含"主动发现未知故障"和"稳定降低工程师投入"——那要真实业务任务验证。

### 四个可回放的故障样本

全部零模型调用、一条命令可重跑（`sh benchmarks/repro/run_all_replays.sh`），最新一次全绿：

| 包 | 故障 | 判据 | 修前 → 补丁 |
|---|---|---|---|
| [编译期](<../../../benchmarks/repro/fused_ln_compile_20261118/README.md>) | `tl.arange` bound 非 2 的幂 | 编译失败 | `CompilationError` L30C11 → L2 32/32 |
| [尾块数值](<../../../benchmarks/repro/fused_ln_tail_20261118/README.md>) | 补齐 lane 计入方差 + 内层 stride | 32 条 case | `1x33` 9.96e-02 → L2 32/32 |
| [非连续布局](<../../../benchmarks/repro/matmul_strided_20261107/README.md>) | 写死连续寻址 | 15 条 case | strided 9.69140625 → L2 15/15 |
| [因果掩码](<../../../benchmarks/repro/attention_causal_20261109/README.md>) | Q 预缩放后舍入到 FP16 | 8 条 case | 5 条 causal 1.95e-03 → L2 8/8 |

回放判据含**契约哈希、修前源码哈希、级别、具名用例与误差**四项，任一项不符即判不成立。

### 两例修复对照（都通过独立验收，都**没有**测出两臂差别）

| 样本 | A（裸 DSH） | C（插件） | 判读 |
|---|---|---|---|
| 融合尾块 `1×33` | 1 次提交 / 7 调用 / 621.4 s | 3 次提交 / 7 调用 / 1960.5 s | `both_qualified` |
| MatMul 非连续 | 2 次提交 / 11 调用 / 355.9 s | 2 次提交 / 6 调用 / 527.3 s | `both_qualified` |

两例都**不支持**"插件修得更好"的结论；它们验收的是闭环本身。

## 1c. 分支收尾（2026-11-19）

本分支（`codex/v0.8.1-optimize`）**就此收口**，后续工作在
[`codex/v0.8.2-profile-optimize`](../../../operatorAgent-v082/docs/status/v082/README.md) 的独立 worktree 里并行开展
（范围：保留实测最佳候选 / NCU 采集真实候选 / 完成一次证据指导的优化）。

worktree：与本源仓同级的 `operatorAgent-v082`，从本分支 `296ee47` 建出。

## 2. 已完成

| 交付 | 提交或状态 | 验收证据 |
|---|---|---|
| **判定缓存**（契约 × 源码 × 判定深度 × 环境身份 × 实现。回放范围为探索阶段的决定性 L1/L2，命中也按次扣预算） | `9fb3ce7` + `db176f8` | `tests/unit/v08/test_verdict_cache.py`（15 项，含 `unknown` 重试和仅返回 `backend` 时的两条回归） |
| **异步验证**（`operator_verify` 增 `wait=false` → 脱离提交返回 `invocation_id`，`operator_status` 带终态 `result`，`operator_cancel` 不变） | `9fb3ce7` | `operator_agent/app/mcp_server.py`；`tests/unit/test_mcp_server.py::TestAsyncVerify`（3 项） |
| **P0 计量漏计修复**（A/C 两条早退路径都过 `_counts`，不再漏成 None） | `9fb3ce7` | `tests/unit/v08/test_ac_round.py::test_failed_cell_early_return_still_meters_dispatches`（变异验证） |
| **P0 文档勘误**（报告 §7 两级正式信用 + n=1 措辞、README §3、`ac_aggregate` docstring；冻结回执不改，round-1 哈希复算 intact） | `9fb3ce7` | `docs/status/v08/ac-workflow-round-report-20261110.md` |
| **方向1 任务族选型定案**（性能基线认 eager 组合，不认厂商库；只有库基线的任务只进交付数对照） | `9fb3ce7` | [任务族选型定案](../../design/v08/task-family-selection.md) |
| **P1 预登记 + 判读量具 + 测量执行器** | `0c83cd1` | `benchmarks/experiments/v08/p1_plan.py`（judge_pair/judge_series/validate/freeze）、`p1_run.py`；`tests/unit/v08/test_p1_plan.py`（11）+ `test_p1_run.py`（8）；[P1 预登记](../../testing/v08-p1-preregistration.md) |
| **P1 真机取数 + 判读** | 已归档（仓外证据树） | `output/v08-p1-20261114/run3/series.json` + 三对 `pair.json`；计划哈希 `529b499e…` |
| **融合 residual+LayerNorm profile + 头寸门**（新参考 primitive、32 case、fused 噪声通道、手写核头寸） | `4ba5022` | `tests/unit/v08/test_fused_layernorm_residual.py`（11）+ `test_fusion_headroom.py`（6）；[融合头寸预登记](../../testing/v08-fused-headroom-preregistration.md)。`headroom_confirmed`（+55.14%） |
| **失败回放包**（residual+LayerNorm 编译失败 → 定位两个缺陷 → 补丁 → L2 32/32 + 独立终评 32/32；一条命令可重跑） | `a9eea61` | [回放说明](../../../benchmarks/repro/fused_ln_compile_20261118/README.md)；`tests/unit/v08/test_failure_replay.py`（4 项）；回执 `replay-candidate{,_fixed}.json` |
| **融合 A/C v8 正式两对**（qualified delivery：L2 + L3 valid + ≥1.5× + 单核融合核验） | `761f1d2` | `fused_ac_aggregate`（10 项测试）；两对 +1 / +1 ⇒ `reproduced`；[结果](../../testing/v08-fused-ac-preregistration.md#13b-正式轮结果v82026-11-18) |
| **P2 诊断开关量具 + 起点核 + 正式两对判读** | `f318910` | `p2_plan.py` / `p2_run.py` / `p2_optimize.py` / `p2_seed.py` + 两组提示；`tests/unit/v08/test_p2_*`（29 项）；[P2 预登记](../../testing/v08-p2-preregistration.md#p2-formal-result)。整轮 `no_increment_observed` |

协议身份（`protocol_identity`）随判定缓存加入扩到 **78 文件**（融合族的参考 primitive 入表）（`tests/unit/test_input_seed_spec.py` 钉住）；
旧证据不会命中新缓存（实现身份已变）。

## 3. P1 性能 parity 判读（核心结果）

**问题**（预登记写死）：同一冻结契约下，C 交付的核是否比 A 交付的核**更慢超噪声带**？
是 parity（不劣于），**不是**「C 更快」，**不是**打赢 cuBLAS/SDPA。

三对全部可判（两臂都过完整 L2、`measurement_validity=valid`、绑定各自提交源码哈希、独立终评
`purpose=final`/`stop_after=L3`）：

| 配对 | 任务 | A median | C median | 配对差 (C−A)/A | A vs库 | C vs库 | 判 |
|---|---|---|---|---|---|---|---|
| p1-matmul-r1 | matmul-4096-fp32 | 5.725 ms | 7.150 ms | **+24.89%** | 0.79× | 0.63× | C_worse |
| p1-matmul-r2 | matmul-4096-fp32 | 5.085 ms | 5.179 ms | **+1.85%** | 0.89× | 0.87× | C_worse |
| p1-attention-r2 | attention-prefill-4096 | 1.186 ms | 1.638 ms | **+38.13%** | 0.89× | 0.64× | C_worse |

系列终判：**`C_worse_observed`**，`decidable_pairs=3`、`worse_pairs=3`、`formal_parity_claim=false`。

**口径（不许临场改）**
- 主指标是 **C vs A 的配对差**；「vs库」两列（cuBLAS IEEE fp32 / SDPA fp16）只作上下文，两臂都慢于库，
  与 parity 是两条轴，别混。
- 噪声带 0.1%（门 `action=start` 放行）。matmul-r2 的 +1.85% 幅度小，但超带即判 C_worse，规则写死。
- 范围：**n=3 对、2 任务、单卡（H20 GPU3）、单模型族（v6 弱宿主 27B/xhigh）**，无显著性。
  候选是弱宿主**一次交付**的核，**不是优化核**——本轮测交付性能，不测 optimize 闭环（那是 P2）。
- C 臂 matmul-r1 终评遇 transport-unknown，执行器自动换新 run_dir 重试（attempt 2 拿到决定性读数）；
  那是基础设施抖动，不是候选失败。

**怎么读这个负结果**：插件提供的是验证/反馈/预算闭环，**不抬高核的峰值性能上限**。v6 证明它能让弱宿主
「更少调用交付正确核」（交付数轴）；P1 证明它交付出来的核**并不更快**（性能轴）。两者兼容。
「赢 eager 组合」的正主张需要新的 eager 基线任务，明确不在本轮（方向1 定案 §6）。

## 4. 进行中 / 待办

| 项 | 状态 | 说明 |
|---|---|---|
| **方向3 真机标定** | **已标定（2026-11-14）** | 异步全链路 6/6 过；身份+缓存机制全对，环境身份为型号级（已接受，见下） |
| 方向2 autotune 拆分 | **Q1 `no_increment`，Q2 暂缓（2026-11-17，GPU7）** | 16 点确定性参数扫描，GPU7 计划冻结 `d8c2f735…`。最佳点快 1.31%，超过当窗噪声，低于 2.5% 门槛。[D2 预登记与后续试验](../../testing/v08-d2-preregistration.md) |
| P2 诊断增量 | **已完成正式判读（2026-11-16）** | 两对可判：pair-1 `optimize_helps`（+8.49%），pair-2 `no_increment`（+0.15%，带内）⇒ 整轮 `no_increment_observed`，`formal_gain_claim=false`。见 [P2 正式结果](../../testing/v08-p2-preregistration.md#p2-formal-result)。 |
| P3 中档模型探点 | 未开始 | 测「模型变弱时诊断增益是否变大」 |
| **融合 A/C v8** | **已完成（2026-11-18）** | 两对 +1 / +1 ⇒ `reproduced`、`formal_gain_claim=true`；C 各 3 次调用达标，A 一次 `correct_only`（判据误伤）、一次尾块真失败。[结果](../../testing/v08-fused-ac-preregistration.md#13b-正式轮结果v82026-11-18) |
| **修复对照（一例）** | **已完成并更正（2026-11-19）** | 同一份修前源码、同一预算、人工接管 0 次：**两臂都修好**（`both_qualified`）。插件臂 3 次提交 / 1960.5 s；裸臂 1 次提交 / 621.4 s。首轮曾把 A 的设施故障记成失败判了 `+1`，**已撤回**（缺 `execution_context` 导致 A 拿不到 L2 反馈）。[结果与勘误](../../testing/v08-repair-ac-preregistration.md#7d-勘误-a-臂的-l2-结果没有回到模型2026-11-19-复核采纳外部意见) |
| **验证入口校准（零模型）** | **已完成（2026-11-19）** | 同一份补丁走 A/C 两条入口：A 16.0/16.1 s、C 15.1/15.5 s，无系统性差异；v9 那 298.7 s 的停顿未复现，归因已更正。[预登记 §7e](../../testing/v08-repair-ac-preregistration.md#7e-第二例fp16-matmul-非连续布局v92026-11-19) |
| **修复对照第二例（matmul 非连续）** | **已完成（2026-11-19）** | 回放先对上（修前复现具名用例、历史补丁 15/15），再跑一对：**两臂都修好**（`both_qualified`），A 2 次提交 / 11 调用 / 355.9 s，C 2 次提交 / 6 调用 / 527.3 s。[结果](../../testing/v08-repair-ac-preregistration.md#7e-第二例fp16-matmul-非连续布局v92026-11-19) |
| **失败回放下一批** | 待专家样本 | 需要真实尾块/步幅/精度故障：现有实现、失败输入、参考与误差要求；按同一 case 格式做成可重跑包 |
| **国产卡试点** | 待输入 | 按纪要 §7.2：**一张卡 + 固定工具链 + 一个任务 + 真实失败输入 + 现有实现与参考**；先跑通编译/正确性/计时，再谈局部优化 |
| **缓存环境身份边界**（标定捕到） | **已接受型号级身份**（2026-11-15） | 当前工作树已拒绝仅有 `backend` 的身份。后端返回 `Unknown GPU` 等占位值时仍可能命中。见 [`_identified`](../../../operator_agent/decide/verdict_cache.py#L79)。 |

<a id="v081-next-steps"></a>

### 下一步

1. **收口 D2。** 把扫描工具、回归测试、Q1 判读和整行加载试验记录整理成一组可复验的变更。
   用冻结计划和原始回执复算 Q1，核对整行试验的候选源码和独立 L3 回执。Q2 继续暂缓。
   [D2 试验记录](../../testing/v08-d2-preregistration.md#d2-structure-probe-result)
2. **融合任务头寸门：已通过（2026-11-17）。** 任务 `residual add + LayerNorm`，形状 32768×6144 fp16，
   eager 基线 = fp16 add + native LN；手写融合核快 55.14%（2.229×），当窗带宽 0.42%、L3 `valid`、
   L2 32/32。预登记与结果见 [融合头寸预登记](../../testing/v08-fused-headroom-preregistration.md#10-头寸结果2026-11-17gpu7)。
3. **融合 A/C 对照：已完成（2026-11-18）。** v8 计划（27B/medium）两对均为 C 达标、A 未达标
   （+1 / +1）⇒ `reproduced`。**注意判据边界**：A 的 pair-1 被冻结的单核静态规则误伤，
   两次"未达标"原因不同；若按分支感知规则重判，pair-1 为 0、整轮会落到 `not_established`。
   详见 [结果节](../../testing/v08-fused-ac-preregistration.md#13b-正式轮结果v82026-11-18)。
4. **主线下一批：真实故障修复包。** 拿专家实际遇到的尾块/步幅/精度故障，做成与首个包同格式的
   case（复现命令 + 补丁 + 独立 L2 回执）；同一源码下再对比普通 DSH 与插件，记录达标与否、耗时与人工接管。
5. **国产卡试点（待输入）。** 需要一张卡 + 固定工具链、一个任务、真实失败输入、现有实现与参考、
   误差要求；先用同一套编译/验收/计时骨架跑通，再做一次有实测依据的局部优化。

### 方向3 标定读数（2026-11-14，H20 GPU3）

量具 `benchmarks/experiments/v08/d3_calibrate.py`，候选复用 P1 绑定哈希的 attention 核
（`abb98d4d…`），不新生成、不调模型。回执 `output/v08-d3-20261114/{identity-cache,async-chain}.json`。

**A. 身份 + 缓存（8/9 过）**：环境身份回读到真实 `torch 2.14.0+cu130 / triton 3.8.0 /
NVIDIA H20 / cc 9.0`；同源码重复 verify 第二次 `cache_hit=True` 且 `cached_from` 指回第一轮、
换源码哈希不命中、预算按派发扣（`reserved` 1→2→3，命中也扣）——**缓存机制全对**。

**型号级身份（已接受的边界）**：标定初版有一项 `environment_has_gpu_uuid` 检查未过——
SSH 的环境身份不含 `gpu_uuid/driver_version/cuda_version`。根因两层都没产出：
- 远端 runner [run_kernel.py:1808](../../../remote_scripts/run_kernel.py#L1808) `get_gpu_info` 没采这三键；
- 控制端 [remote_executor.py:1397](../../../operator_agent/execute/remote_executor.py#L1397) 重建字典也没透传。

⇒ 缓存的 `_EXTRA_IDENTITY_KEYS=(driver_version, cuda_version, gpu_uuid)` 在 SSH 上机会性收录、
当前收不到，有效环境身份是 **GPU 型号级**（name+device+cc+torch+triton+backend），不绑具体卡 UUID。
缓存只回放决定性 L1/L2（正确性），同型号+同 torch/triton ⇒ 正确性一致，故功能正确。
**2026-11-15 用户决定：接受型号级身份，不补字段**；设计措辞已改实（`verdict_cache` docstring/注释
写明 SSH 为型号级、额外键后端产出才收），标定预期同步改为型号级完整性检查、UUID 降为观测项。
要绑卡实例需 runner+executor 两层补采集，届时三键自动生效。

**B. 异步全链路（6/6 过）**：spawn 真实 `operator-agent-mcp` 走 JSON-RPC，分钟级 attention L2：
- `operator_verify(wait=false)` **21 ms** 立即返回 invocation_id（`phase=running`，不阻塞）；
- `operator_status` 轮询 50 次 / **246.9 s** 到终态 `done`，`L1/L2=True`、`ok=True`（后台 worker 真跑出决定性判定）；
- `operator_cancel`  accepted，终态 `cancelled`。

**结论**：异步量具完全可用；缓存量具机制正确，环境身份为型号级（已接受边界，设计措辞已改实）。

### P2 接线前置（2026-11-16，H20 GPU3）

起点核量具 `benchmarks/experiments/v08/p2_seed.py`（`--mode probe|generate`），复用 phase1 已标定
的 study 机制，不改核心默认值。已确认的接线与标定：

- **隧道已确认可用。** 重启本地 SSH 转发后，`/v1/models` 返回 `Qwen3.8-27B`。
- **测量卡 GPU3**：UUID `GPU-634bbc76-9ab6-220a-48a8-27247d7acbe2`（与 P1/方向3 同卡；当前最空，
  单个睡眠邻居共存，不 kill）。状态易变，正式轮以当窗 preflight 噪声门为准。
- **内层采样身份（用户 11-16 定：接成真 xhigh）**：v6 的 xhigh 原是**外层** DSH 宿主经 phase1
  `wire_sampling` 注入的 `reasoning_effort`；内层 Conductor 的 `LLMClient` 默认思考关/4096/无
  reasoning_effort（[autonomous.py:102](../../../operator_agent/app/autonomous.py#L102)）。本量具用
  `connected_worker.run`（`environment+bounded` 上下文进程内跑 `_worker_main`），把冻结 cell config 的
  `sampling`（reasoning_effort=xhigh / enable_thinking=True / max_tokens=32768）normalize 进内层 bounded
  client 请求体。**正控全过**：`sampling-inner.jsonl` 记 requested{思考关,4096,0.3} → effective{xhigh,思考开,32768,0.1,n=1}。
- **凭据**：本机 vLLM 27B 无鉴权（不带 key 也 200，已实证）；client 强制非空 key，用**非密占位**
  `LLM_API_KEY=EMPTY`（用户 11-16 定），不落盘真实密钥。
- **起点核声明（本地纯函数标定）**：`request='fp16 16384x6144 layernorm'`、shapes[[16384,6144]]、
  fp16/triton/nvidia_gpu ⇒ kernel_type=layernorm、profile=`builtin-layernorm-fp16-cuda-v2`、
  contract_hash `642b52781c88fb890fb7f96110fda1fa42b71574438a3c7f6c8175721499cee7`。SSH 后端代码型
  （`param_space` 继承返回 None），起点核确由 LLM 生成而非模板参数空间。

**两个标定发现（先复现再修，已落进量具）**：
1. **EXISTING_REMOTE_ONLY provisioning 坑**：`connected_worker.environment` 设
   `OPERATOR_AGENT_EXISTING_REMOTE_ONLY=1`，deploy 只**检查**现有环境（`.venv/bin/python`+脚本哈希）、
   不 provisioning（[remote_executor.py:1208](../../../operator_agent/execute/remote_executor.py#L1208)）。
   首跑新 work_dir 时检查失败 ⇒ 参考身份 unknown ⇒ Conductor 在 Designer 前早退（rounds=0、无模型调用）。
   修：`generate` 前先**不带**该 flag 跑 `reference_preflight`（触发完整 provisioning + 校验冻结参考身份）。
2. **xhigh Coder 输出预算（超时 → 撞顶 → 内层硬上限；成分已查清、用户定起点核降 medium）**：三次真机生成逐步暴露——
   - ① phase1 `request_timeout` 用 16s/1k，×32768=524s；本机 vLLM ~53 tok/s，xhigh Coder 把整核写进
     思考需 ~618s ⇒ call-003 `wall=524.3s` **超时** failed（api_usage=null）。放宽 `sampling.request_timeout`
     到 30s/1k（`--call-s-per-1k`）后超时解除。
   - ② 超时解除后 call-003 `completion=32768` **写满撞顶截断**、核 JSON 未发出 ⇒ bounded failed。
     根因：phase1 POLICY 默认 max_tokens=32768 把 Coder 正常请求值（40960，见 agents.py「Coder 0.1/40960」）
     **压低**了。提到 40960。
   - ③ 40960 仍 `completion=40960` **写满截断** failed（wall=829.5s）。**40960 是内层 bounded 预算硬上限**
     （[task_budget.py:41](../../../operator_agent/execute/task_budget.py#L41) `llm_limits` 硬编
     `max_output_tokens=40960`；[llm_budget.py:208](../../../operator_agent/execute/llm_budget.py#L208)
     `output <= max_output_tokens` 拒超）。xhigh 真实 Coder（11 配方+RAG）思考写满 40960 仍截断 ⇒ 起点核未冻住。

**截断成分探查（11-16，`p2_truncation_probe.py`，仓外 `output/v08-p2-trunc-{xhigh,medium}-20261116/`）**：
用忠实但简化的 Coder prompt（无 11 配方、ref_code='无'）直发 vLLM，读 `usage.completion_tokens_details.reasoning_tokens`
拆分思考/代码（vLLM qwen3 用 `message.reasoning` 字段，非 `reasoning_content`）：

| 档位 | prompt | finish | 思考 token | 代码 token | 思考占比 | 完整核 |
|---|---|---|---|---|---|---|
| medium | 简化 | stop | 7963 | 787 | 91% | ✓ |
| xhigh | 简化 | stop | 29743 | 1552 | 95% | ✓（31295<40960）|
| xhigh | 真实 Coder（11 配方） | length | ≥40960 | 未发出 | — | ✗ |

**关键 nuance**：代码本身极小（~0.8–1.5k token），**思考占 91–95% 是撞顶主因**。xhigh 思考随 prompt 复杂度涨——
简化 prompt 31295 能 fit，真实 Coder 加 11 配方就把思考推过 40960；medium 思考量只有 xhigh ~1/4。
故「xhigh 必然 >40960」的早先措辞不准确：是**配方复杂度×xhigh** 共同把思考推过上限。

**用户定案（11-16）：起点核生成降 medium**（保 40960 上限、零核心改动；`--reasoning-effort medium`）。
起点核只需正确，medium 思考量轻松 fit；optimize 闭环采样身份另定（Search 诊断调用产小 JSON，非整核，可仍 xhigh）。
不提内层硬上限（避免改核心预算、影响其它路径冻结身份）。v6 提示做法（源码只进最终输出）保留，对 medium 同样有益。

**起点核状态：已冻住（2026-11-16，medium + bounded 修复循环）**。`output/v08-p2-seed7-medium-20261116/`：
Coder 生成（strided 挂）→ Fixer 修 stride（根因「硬编码 row*N+col，未读运行时 tensor.stride()」）→
CorrectnessSuite 32 case 全过 → L1/L2/L3 全过（generate+repair，未进 optimize）。独立验收 explore_l2=True /
final_l2=True / correctness=passed / delivered=True ⇒ FROZEN。
**seed source_hash=`cb851b67bc11530fe4da0b7043f5aaf2fb296c95dedd4b529409bff60d65ee96`**，契约 `642b5278…99cee7`。
L3 speedup=**1.4615× vs pytorch_eager**（min_speedup=1.0），但 `measurement_validity=degraded`
（launch 地板 12.7%>10% + 1 个 harness 共卡进程；can_verdict/can_tune=True，can_persist=False）。
xhigh 失败回执在 `output/v08-p2-seed{2,3,4,5,6}-20261116/`（①超时 ②32768 撞顶 ③④40960 撞顶 ⑤medium strided L2 挂）。

**step 2 机制（L3-gate 发现 → 用户定方案②，11-16）**：种子 L3 已达标（1.46×≥1.0），内层 Conductor
optimize **只在 L3 未过且 round<max_rounds 时才进**（[conductor.py:1822](../../../operator_agent/app/conductor.py#L1822) /
[2627](../../../operator_agent/app/conductor.py#L2627) 全过即停）；且升级门缺省拒绝只在 L3-fail 轮重算
（[2660](../../../operator_agent/app/conductor.py#L2660)/[2766](../../../operator_agent/app/conductor.py#L2766)）⇒
已达标种子强制续跑会两臂都退规则搜索、prompt 差分不渲染。用户选择方案②，用 [固定轮数驱动](../../../benchmarks/experiments/v08/p2_optimize.py)
直接调用 `SearchAgent.run`。两组使用共同的已达标任务描述，开启组插入 Roofline 诊断块。本地测试逐字比对两组提示差异，
并验证模型调用、提示哈希和规则回退记录。

**32768×6144 起点复测。** 输入传输上限由 256 MiB 提到 512 MiB。同一份源码在新契约 `cc9122d1…` 下独立终评，
完整 L2 为 32/32。L3 中位时延 0.268672 ms，相对 PyTorch `F.layer_norm` 为 1.4939×。
启动开销占 **7.01%**，低于 **10%** 门槛。当时 H20 GPU3 上有两个测试进程共卡，L3 档位为 `degraded`。
回执见 §7。

**恢复后的首对试跑。** [双组驱动](../../../benchmarks/experiments/v08/p2_run.py) 已接通真实模型、候选验算和独立终评。
起始噪声带为 0.430926%。起点核独立 L3 为 `valid`，中位时延 0.267744 ms，同卡测试进程为零。
两臂各完成一次 Search 和一次 Coder，终评前的噪声带为 0.88191%。开启组中位时延 0.399200 ms，关闭组 0.749248 ms。
各臂完整 L2 均为 32/32，独立 L3 均为 `valid`。见 [P2 真机试跑](../../testing/v08-p2-preregistration.md#p2-pilot-result)。

## 5. 边界与对外表述（继承，仍有效）

- 不写「插件显著优于原生 DSH」「性能全面达标」「提高正确率 X%」「模型调用下降 X%」。
- 不把单形状历史读数（手写核 CLI/core 路径）归因于插件；不把 case 数写成「N 个算子」或「正确率 100%」。
- P1 只能报「这 3 对上 C 慢于 A、parity 不成立」，带 §3 的 scope；不外推到优化核、其它任务族或强模型。
- 交付数增益（v6 reproduced）逐字带 scope：*weak host (Qwen3.8-27B, xhigh) on tasks that one
  generation can deliver*；无性能/人时主张。

## 6. 文档索引

**设计**：[任务族选型定案](../../design/v08/task-family-selection.md) ·
[产品路线（v0.9=业务接入）](../../design/operator-development-product-roadmap.md)

**测试/操作**：[P1 性能 parity 预登记](../../testing/v08-p1-preregistration.md) ·
[P2 优化闭环预登记草案](../../testing/v08-p2-preregistration.md) ·
[D2 参数扫描 Q1 预登记](../../testing/v08-d2-preregistration.md) ·
[融合头寸预登记与结果](../../testing/v08-fused-headroom-preregistration.md#10-头寸结果2026-11-17gpu7) ·
[融合任务 A/C 预登记（草案）](../../testing/v08-fused-ac-preregistration.md) ·
[noise preflight](../../testing/v08-noise-preflight.md)

**上游进度**：[v0.8 进度入口](../v08/README.md)（A/C 复现 reproduced 的完整过程与回执）·
[A/C 工作流轮报告](../v08/ac-workflow-round-report-20261110.md)

## 7. 实验回执（不纳入 Git）

| 目录 | 内容 |
|---|---|
| `output/v08-p1-20261114/preregister-p1-parity-v1.json` | P1 冻结计划，hash `529b499e…` |
| `output/v08-p1-20261114/run3/series.json` | 系列终判 `C_worse_observed` |
| `output/v08-p1-20261114/run3/p1-{matmul-r1,matmul-r2,attention-r2}/pair.json` | 三对判读 + 两臂源码哈希 |
| `output/v08-p1-20261114/run3/<pair>/<arm>/verify-2/result.json` | 各臂独立终评 L3 回执 |
| `output/v08-d3-20261114/identity-cache.json` | 方向3 身份+缓存标定（8/9，含环境身份缺口） |
| `output/v08-d3-20261114/async-chain.json` | 方向3 异步全链路标定（6/6） |
| `output/v08-p2-seed7-medium-20261116/seed.json` | 起点核冻结记录，源码 `cb851b67…`，原尺寸契约 `642b5278…` |
| `output/v08-p2-probe-l3-32768c-20261116/verify-2/result.json` | 32768×6144 独立终评，新契约 `cc9122d1…`，L2 32/32，L3 `degraded` |
| `logs/p2-pilot.kdTGD8/run/seed/evaluation/verify-2/result.json` | 恢复后起点核独立终评，完整 L2 通过，L3 `valid` |
| `logs/p2-pilot.kdTGD8/run/pilot.json` | 首对试跑判读，`optimize_helps`，`formal_gain_claim=false` |
| `logs/p2-pilot.kdTGD8/formal-plan.json` | 正式轮冻结文件，哈希 `b000d8d6123f…`，两对按相反顺序执行 |
| `logs/p2-formal-pair1-20261116/pilot.json` | 正式 pair-1 判读，`optimize_helps`（+8.49%），带宽 0.3376% |
| `logs/p2-formal-pair2-20261116/pilot.json` | 正式 pair-2 判读，`no_increment`（+0.15%），带宽 0.5621% |
| `logs/p2-formal-series-20261116.json` | 正式两对聚合，`no_increment_observed`，`decidable_pairs=2`、`helps=1`、`hurts=0` |
| `logs/fused-calib-20261117-{c,d,e,f}/` | fused profile 真机标定：good/alt 在 atol=5e-3 全过，bad（漏 R）被拒 |
| `logs/fusion-headroom-plan-20261117.json` | 融合头寸冻结计划，hash `d0497326…`，契约 `88f248ae…`，候选 `500c84d0…` |
| `logs/fusion-headroom-20261117b/{receipt,judgement}.json` | 头寸终评：fused 0.331968 ms vs eager 0.739968 ms，`headroom_confirmed` |
| `output/v08-d2-gpu7-20261117/sweep-plan.json` | D2 Q1 冻结计划（GPU7 绑定），哈希 `d8c2f735…`，16 点格、零模型预算 |
| `output/v08-d2-gpu7-20261117/sweep3/` | D2 Q1 真机回执：sweep.json（no_increment）+ replay.json（58 件证据重验）+ points/best/seed |
| `logs/v8-fused-ac-plan.json` | 融合 A/C v8 冻结计划（27B/medium、GPU7、2 对、20 调用/8 验证/2400 s），hash `f44e750c…` |
| `output/ac-v08f-pair{1,2}-{A,C}.json` | 四格回执：L2/L3、达标分类、融合静态核验、调用与验证数、墙钟 |
| `logs/v8-fused-ac-pair{1,2}.json` | 两对判读：pair-1 `+1`、pair-2 `+1` |
| `logs/v8-fused-ac-series.json` | 序列终判 `reproduced`，`formal_gain_claim=true` |
| `benchmarks/repro/fused_ln_compile_20261118/replay-candidate.json` | 复现原始失败（`CompilationError` line 30 col 11，`passed=true`） |
| `benchmarks/repro/fused_ln_compile_20261118/replay-candidate_fixed.json` | 补丁：L2 32/32 + 独立终评 L2 32/32 |

GPU 身份钉在 GPU3（UUID 见冻结件与 `series.json`）；源码哈希按文件重算与预登记逐字一致。

## 8. 测试现状

**2026-11-14 聚焦读数：73 passed**（`test_p1_plan` + `test_p1_run` + `test_verdict_cache` +
`test_mcp_server` + `test_ac_round` 五个文件，21.8 s）。全量基线最近一次记录见
[v0.8 入口 §8](../v08/README.md)（2026-11-08：6439 passed）；本会话未重跑全量。

**2026-11-16 收尾复跑同五文件：73 passed, 2 failed**。两条失败都是 `test_ac_round` 的 C 臂
DSH-headless 沙箱集成测试（`test_the_c_arm_session_delivers…` / `test_the_c_arm_runs_inside_a_repo_blind_sandbox`），
**环境性、不在本批改动代码路径**：repo-blind 沙箱挡住系统 CommandLineTools Python3 的 dylib
（`dyld: Library not loaded … Python3 (blocked by sandbox)`）⇒ operator-agent MCP server 子进程起不来
⇒ `mcp-operator … tool synchronization failed` ⇒ 无通过候选 ⇒ `state=crashed`。缓存修复批次本身绿
（`test_verdict_cache` 15 项含两条新回归全过）。这两条要绿需沙箱放行一个 dylib 可达的解释器（如 .venv），
属 DSH 沙箱环境接线，另议，不在 P2 收尾里动。

**2026-11-16 本地复核 383 passed，1 skipped，30 subtests passed。** 覆盖 P2 开关和起点核验收、缓存、
输入传输、步幅诊断、搜索、提示模板、测量有效性与仓库布局。

**首对试跑驱动相关回归 175 passed，30 subtests passed。** 含提示差分、出窗暂停和宿主终评状态检查。

**2026-11-16 P2 正式轮后复核：`test_p2_*` 29 passed；缓存/步幅 125 passed。** 正式轮未改代码路径，
两批提交为 `db176f8`（缓存身份/unknown 加固）与 `f318910`（P2 量具与预登记）。

**2026-11-17 融合族新增：`test_fused_layernorm_residual.py` 11 passed；`test_fusion_headroom.py` 6 passed。**
参考契约/套件/输入保真等受影响套件同批复跑。

**2026-11-18 失败回放与 A/C 收尾：`tests/unit/v08` 365 passed，0 failed。** 新增
`test_failure_replay.py`（4）、`test_fusion_check.py`（4）、`test_ac_qualified.py`（3）、
`test_fused_ac_aggregate.py`（10）、`test_ac_counts_and_fixture_wiring.py`（3）；
`test_ac_round.py` 的 repo-blind 沙箱两条在本会话的 danger-full-access 下也转绿。
环境说明：A/C 格目录必须放在仓库之外（否则 DSH 启动会 `realpath` 到仓库 `.git` 被 seatbelt 拒绝）。

**2026-11-17 D2 Q1 量具 + 真机：`test_d2_{rewrite,plan,sweep}` 43 passed；P1/P2/噪声门回归合计 101 passed。**
量具为新增受控驱动（`benchmarks/experiments/v08/d2_*`），未改核心代码路径。真机（GPU7）判 `no_increment`
（best 快 1.31%，<阈 2.5%），复算器重验一致。真机暴露并修复三个离线 mock 未抓到的缺陷：host 预算契约
（max_verifications≥2 / max_model_calls≥1 / 终评需 explore L2 先行）、参考服务 linger 自污染（owned scope
回收）、复算器终评结构（verify-2 两条记录）+ 符号链接路径解析；均已重标定。
