# 基于 DSH 的 GPU 算子开发 Agent 工程架构

这套工程面向两类使用者。算子开发者提交接口或参考实现，希望得到可交付的内核；框架维护者提出现有算子的精度报障或性能退化，希望得到可重跑的测试、补丁或测量结果。两类任务共用一个 DSH 主会话、一组设备执行工具和一套证据记录。从哪一步开始，取决于用户手里已经有什么。

**Kernel Repro Agent 在整套工程里承担数值缺陷复现。** 当一个报障还没有稳定的小用例时，主会话调度复现实验，向修复者交付失败测试。当补丁出现后，独立评测器用原封不动的测试复验。第一版可以让同一 DSH 会话先后承担实现、调查和修复职责，独立保留最终判分。

设计依据为 2026 年 12 月 4 日的 `feat/kernel-repro-agent`，代码基线为 `f01c79d`。下文用“已有”表示在该分支可找到对应实现，“建议”表示生产集成或后续开发。已有组件的实测范围另行注明。[分支上的复现工作流设计](../../../operatorAgent-kernel-repro/docs/kernel-repro-agent/README.md) · [DSH 宿主工作流](../../../operatorAgent-kernel-repro/docs/design/dsh-host-context-workflow.md)

若先看行业共性，参见[行业参考架构总图与三个系统对照](industry-architecture.md)。

对照当前 v0.9 主线时，可查阅[八个模块的实现核对与分阶段开发路线](v09-module-coverage-and-roadmap.md)。

## 一　组件如何协作

![算子开发 Agent 总体架构。DSH 主会话按任务选择工具，插件在设备端执行，独立评测器与下游 CI 消费冻结产物。](operator-agent-components.svg)

[打开可放大的组件图](operator-agent-components.svg)

| 组件与状态 | 决策或执行职责 | 交给下一环节的内容 |
| --- | --- | --- |
| 任务声明与 DSH 主会话 · 已有 | 识别开发、修复或优化目标，调用 `operator_prepare` 固定契约，用 `operator_context` 取得生成或修复所需材料。DSH 编辑候选源码并选择下一次工具调用。 | 任务标识、接口与约束、目标设备、候选源码及身份 |
| 领域知识与 Skill · 已有部分材料，建议补复现 Skill | 现有 Triton 和优化材料为实现提供上下文。建议新增专用 Skill，把报障分类、实验设计、缩减与停止规则提供给主会话。独立的复现子 Agent 适合需要隔离上下文或单独分配预算的任务。 | 调查假设、拟改变的变量、不同结果分别支持的解释、交付条件 |
| DSH 插件与 MCP · 已有 | 插件把 Python 能力提供给宿主。`operator_verify` 验证候选，`operator_profile` 对支持的 NVIDIA 环境采集 NCU 数据，`operator_repro_observe` 执行一次输入实验，`operator_repro_export` 导出测试并在缺陷版自检。图中的工具名省略了 `operator_` 前缀。 | 编译诊断、数值差异、有效性标记、性能采样、测试源码与自检记录 |
| 执行器与任务记录 · 已有 | 执行器按后端和设备运行候选，收集环境、错误与输出。任务日志跟踪调用、预算、候选与观测身份。使用共享 H20 时记录卡位和并发负载。 | 能对应到具体源码、输入、参考与运行环境的一次观测 |
| 独立评测 · 已有 | 在评测侧绑定待测版本、可信参考和容限。复现任务冻结同一份测试并对两个版本分别重复运行。持有答案的留出评测还需要验证整个会话确实看不到答案。 | 逐版本、逐用例判分及原因，测试和两份实现的摘要 |
| 交付与 CI · 仓库 CI 已有，下游 GPU CI 建议接入 | 现有 CI 覆盖 Python、DSH 插件契约和发布包形态。下游项目需要自己的设备 runner、依赖和框架集成用例，才能验收一次实际合入。 | 候选或补丁、测试与依赖、执行命令、已验证的硬件和输入范围 |

工具的权威清单在插件 manifest。当前宿主主路径由 DSH 主会话写代码并调用验证工具。`operator_run`、`operator_repair`、`operator_bench` 在**本文件所依据的那个分支基点**（`feat/kernel-repro-agent@f01c79d`）上列在兼容接口组 —— 但**主线 v0.9 已于 2026-12-08 随旧内层循环一并退役它们**（工具面里没有了，调用会得到 `unknown_tool`），见[退役记录](legacy-loop-retirement-20261208.md)。接入新流程时应按实际启用的工具面选入口。[插件 manifest](../../../operatorAgent-kernel-repro/integrations/dsh-operator/manifest.json) · [MCP 服务](../../../operatorAgent-kernel-repro/operator_agent/app/mcp_server.py) · [现有领域材料](../../../operatorAgent-kernel-repro/operator_agent/skills) · [仓库 CI](../../../operatorAgent-kernel-repro/.github/workflows/ci.yml)

## 二　从任务声明到交付

![算子开发流程。编译错误与已有稳定用例直接进入修复。模糊数值问题进入复现。正确候选按契约进入性能验收，测量无效时重测。](operator-agent-lifecycle.svg)

[打开可放大的流程图](operator-agent-lifecycle.svg)

**先确定如何验收，再写或改内核。** 例如“实现 FP16 attention”还不足以定义一次交付。要约定 causal 和非 causal 的语义、支持的长度与布局、累加精度、参考实现以及容限。若还要声称加速，需要固定对照实现、工作负载、计时边界和目标设备。用户若已经提供故障版本和可运行测试，可以直接从失败检查进入。[任务声明](../../../operatorAgent-kernel-repro/operator_agent/core/task_declaration.py) · [参考实现约定](../../../operatorAgent-kernel-repro/docs/design/reference-identity-and-v2-profile.md)

**主会话怎样生成第一份可测的内核。** 对新开发任务，先从接口与参考实现写出覆盖普通形状、边界和布局的输入，再从目标设备能力出发选择实现。以 Triton 矩阵乘为例，需要决定每个 program 计算哪块输出、如何按实际 stride 取数、尾块如何掩码、乘加与写回采用什么精度。候选源码连同其假设一起提交验证。这样，失败回执可以指向某个被破坏的接口条件；性能不佳时，也能用同一候选作为剖析起点。[Triton 开发材料](../../../operatorAgent-kernel-repro/operator_agent/skills/triton_skill.md)

**候选如何晋级。** 探索阶段允许在同一预算内尝试不同分块或实现，主会话根据证据保留候选。最终交付固定源码和计时口径，再在代表性形状上确认；有接口注册或自动微分要求的任务还需要下游集成测试。维护者应能分别检查算子代码、与参考结果的差异、相对既有实现的性能变化。[性能优化材料](../../../operatorAgent-kernel-repro/operator_agent/skills/optimization_recipes.md) · [工作负载搜索设计](../../../operatorAgent-kernel-repro/docs/design/workload-objective-search.md)

| 当前观测 | 主会话的下一步 | 可以离开这一步的条件 |
| --- | --- | --- |
| L1 编译失败 | 保留编译器诊断、候选和环境版本。据此修改源码；缺少依赖时转环境排查。 | 在声明的目标后端上通过编译检查 |
| L2 数值错误，已有稳定的小测试 | 修复者先运行原测试，再按算子语义修改内核。保留原输入和原容限。 | 失败测试转绿，新候选再次通过完整正确性套件 |
| L2 数值错误，只有现象或输入太大 | 进入复现流程，先找一组触发条件和一组通过的对照，再缩小输入。 | 缺陷版重复出现目标断言，或预算耗尽后交付已排查的条件 |
| L2 通过，L3 测量有效但性能未达标 | 比较候选和基线的耗时与瓶颈。根据 profile 选择一项改动，例如访存、分块或并行度，改动后重做 L1、L2 和性能测量。 | 在代表性形状上达成契约，且关键形状的回退满足约束 |
| 共享卡波动，或多次复跑结论不一致 | 性能测量先做基线重复和成对重测。数值结果不稳定时保留各轮输入、环境和结果，按不稳定处理。 | 有足够的有效观测再判定，否则记录证据不足 |
| 预算到期、用户取消或设备不可用 | 保存最近一次有效观测、候选和剩余工作。恢复后核对环境、契约和源码身份。 | 能解释为什么停止，以及哪些步骤需要重跑 |

这里的 L1、L2、L3 指**本项目**的编译、数值和性能验证层。复现用例修好，只覆盖它暴露的现象。完整的算子交付还要覆盖契约中的其他输入和执行路径；声明性能收益时，最终确认使用独立于探索的有效测量。[验证器](../../../operatorAgent-kernel-repro/operator_agent/decide/verifier.py) · [共享卡噪声预检](../../../operatorAgent-kernel-repro/docs/testing/v08-noise-preflight.md) · [工作负载复验实例](../../../operatorAgent-kernel-repro/docs/design/workload-search-final-protocol-acceptance.md)

## 三　复现工作流内部如何决策

以“有限输入偶尔输出 NaN”为例，建议主会话先把报障写成可检查的条件。输入有限，参考输出有限，候选输出出现非有限值。如果报障改成“卷积反向返回错误梯度”，触发条件就要检查有限值误差、dtype 和容限。单一的 NaN 规则会漏掉后一种缺陷。当前插件的自动配对提示以非有限值计数为主要条件，**按症状选择判据**应列为下一步开发。[当前配对逻辑](../../../operatorAgent-kernel-repro/operator_agent/repro/tools.py)

1. **选实验。** 主会话说明为什么选择精度、形状、布局、输入幅值或掩码中的某个变量，同时固定其他条件。插件把规格还原为实际设备输入，与可信参考比较，返回差异、错误类型与输入摘要。
2. **根据结果分支。** 只在某种布局下失败，就优先检查实际 stride 并设计同值对照。若差异与报障不符，保留观察并改查其他假设。环境错误单独处理。建议在任务日志里增加这一步的假设与选择依据，供人复核。
3. **缩减和导出。** 逐步缩小批量、序列长度或头数。每缩一次，重新检查目标仍失败、对照仍通过。若尺寸变化导致执行路径改变，应退回最近一次有效输入。导出物包括确定性输入和两个测试用例。目前缩减依赖 DSH 或人选择规格，尚无通用最小化保证。
4. **交给修复者或评测器。** 尚无补丁时，交付可重跑的失败测试并标记待复验。补丁就绪后，独立评测器在两个版本上各跑至少两轮。旧版目标在数值断言处失败、旧版对照通过、新版两者通过，才能确认这份测试覆盖了被修复的差异。两版都失败、依赖错误和重复结果不一致各自保留原因。[观测与导出工作流](../../../operatorAgent-kernel-repro/docs/kernel-repro-agent/pr2-observe.md) · [评测器判定](../../../operatorAgent-kernel-repro/operator_agent/repro/evaluator.py)

**一个已经跑通的交接点。** 在 attention 开发案例中，DSH 在 H20 上做了五次观测。保持张量相同，只切换 `causal`，把序列长度从 1024 缩到 128 后，在开启掩码时仍有 40 / 262,144 个输出元素超差，关闭时为 0。相同测试在历史缺陷版和修复版各跑两轮，通过独立复验。这证明该案例能完成“观察 → 缩减 → 导出 → 复验”。留出 GKA 案例曾出现自检成功、最终判分失败，另一次成功又因看到了修复差异而失去盲测资格。因而正式评估还需要新案例和隔离过的会话。[H20 观测](../../../operatorAgent-kernel-repro/benchmarks/repro/attention_causal_20261109/acceptance-gui/README.md) · [双版本回执](../../../operatorAgent-kernel-repro/benchmarks/repro/attention_causal_20261109/acceptance-gui/evaluator-receipt.json) · [留出实验更正](../../../operatorAgent-kernel-repro/benchmarks/repro/pr3/formal-runs/ledger.json)

## 四　工程边界与交付验收

| 边界 | 建议固定的契约 | 为什么放在这里 |
| --- | --- | --- |
| 主会话 → 工具 | 每轮绑定任务、候选、输入规格和预算，保留导出自检与最终复验所需资源。模型请求数、设备比较次数和设备耗时各自计量。 | 一次模型步骤可能发起多次观测，一次导出也会产生多次比较。分别计量才能比较方案及恢复任务。[复现会话预算](../../../operatorAgent-kernel-repro/operator_agent/repro/session.py) |
| 设备执行 → 判分 | 冻结输入种子、dtype、实际布局、参考与容限。性能任务另存基线、预热、计时方法及测量窗口。建议补充框架实际 dispatch 的证据。 | 可区分真实内核加速、后端回退和共享设备抖动。[执行器](../../../operatorAgent-kernel-repro/operator_agent/execute/remote_executor.py) · [性能证据资格](../../../operatorAgent-kernel-repro/operator_agent/decide/eligibility.py) |
| 搜索 → 留出评测 | 开发侧只使用允许的症状、接口、缺陷源码与观测。评测侧持有修复版、已有回归测试和答案。冻结提交后再评分；泄漏过答案的运行保留原始记录并排除出盲测汇总。 | 双版本判分衡量测试能否抓到修复，材料隔离衡量 Agent 能否独立发现触发条件。[留出评测](../../../operatorAgent-kernel-repro/docs/kernel-repro-agent/pr3-held-out.md) |
| 评测 → 下游维护者 | 候选源码或补丁、`test_repro.py`、参考与 `repro_gate` 绑定、依赖和复跑命令、执行回执。若以 PyTorch 自定义算子交付，另验注册、fake/meta、编译与训练所需的梯度契约。 | 维护者能重跑失败、验证修复，并在后续版本继续执行同一测试。下游接入的验收应在该项目环境完成。[测试绑定](../../../operatorAgent-kernel-repro/operator_agent/repro/binding.py) · [PyTorch 自定义算子验证](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html#required-validate-with-opcheck) |

部署时可把 DSH、案例与日志放在控制机，用 SSH 调目标 GPU，用独立账号或 CI 作业持有留出材料。CPU 可承担路由、导出及判分逻辑测试。现有真机示例以 H20 为主；接入国产卡时需要补上相应编译器、运行时、可信参考和性能采样适配，并对该后端重新验收。

## 五　近期工作的借鉴与落地顺序

- **用硬件反馈选择优化动作。** PyTorch 团队在 2026 年 3 月公开的 KernelAgent 工作把硬件剖析接入内核优化循环。本架构据此把“采样取得事实”和“据此选择改动”分给执行工具与主会话，复测时仍使用同一工作负载。[PyTorch KernelAgent 技术说明](https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/)
- **使用生产形状，并确认实际执行路径。** 2026 年 7 月的 Atrex-Bench 预印本从生产推理轨迹提取算子和形状，也报告了框架回退对通过率的影响。因此建议在任务契约记录形状分布，在交付记录实际执行的目标内核。[Atrex-Bench 原论文](https://arxiv.org/abs/2607.14541)
- **把正确性和加速比放在同一验收口径。** KernelBench 的 `fast_p` 同时要求输出正确和达到相对基线的速度门槛。本项目可借鉴这一原则，同时保留各形状的测量结果、对照身份和计时边界，方便维护者判断收益发生在哪个场景。[KernelBench 原论文](https://arxiv.org/abs/2502.10517) · [官方评测说明](https://github.com/ScalingIntelligence/KernelBench/blob/main/EVAL.md)

对当前分支，建议按交接成本安排开发。**先补复现 Skill 和按症状分流**，用有限误差、NaN、正常对照三类任务检验下一步是否选对。**再打包下游 CI 需要的绑定与依赖**，让一位维护者从干净环境复跑同一测试。**最后冻结版本做新案例盲测**，在相同设备预算下比较固定扫描、通用 DSH 和带复现工具的 DSH，分别报告双版本验收数量、正常对照误报和每例成本。三项都能复核后，才有依据评估引入专职复现子 Agent 或更多设备后端的收益。
