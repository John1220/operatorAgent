# v0.9 Host 全链路技术说明

本文对应 2026-12-09 的 v0.9 开发树。工作流为 `host`，MCP 工具契约为 **27**，清单包含
13 个 Host 工具。Python 包清单中的版本号为 `0.7.2`。接入时以 MCP 工具契约核对工具和参数。
[当前工具清单](../../integrations/dsh-operator/manifest.json)

## 1. 入口与职责

用户在 DSH 中描述算子任务。DSH 主会话结合用户要求和项目上下文，填写声明、组装模型上下文、
编写或修改候选源码，并根据验证证据选择下一步。Python 插件提供领域材料，冻结契约，执行算子和
判定规则，保存证据。主模型请求由 DSH 发起。

在已接入插件的 DSH 会话中，可以直接提出离线任务。

> 帮我实现一个 FP32 ReLU，输入形状是 `4×8`。用 `fake` 后端验证正确性，给我源码和报告。

DSH 启动 `operator-agent-mcp` 时，MCP 的 `initialize` 响应通过 `result.instructions`
下发 `HOST_INSTRUCTIONS`，DSH 将其放进模型上下文的 `mcp:operator` 提示段。工具名和参数由
`tools/list` 提供，在 DSH 中以 `mcp__operator__*` 调用。提示段指导模型选择工具，任务绑定、
预算和判据由执行代码约束。
[MCP 服务及工具说明](../../operator_agent/app/mcp_server.py) ·
[DSH 模型预算门](../../integrations/dsh-operator/host-model-budget.mjs)

## 2. 从任务声明到交付

```mermaid
flowchart TD
    Request["用户提出开发、修复或优化任务"] --> Prepare["prepare 冻结任务契约和预算"]
    Prepare --> Context["context 提供 ABI 和领域材料"]
    Context --> Explore["DSH 提交候选，verify 探索验证"]
    Explore -->|需要修改| Iterate["repair 或 optimize 上下文"]
    Iterate -->|需要缩小数值触发条件| Repro["observe 和 export 导出回归测试"]
    Repro --> Iterate
    Iterate -->|修改候选| Explore
    Explore -->|需要恢复可比证据| Explore
    Explore -->|已有合格源码并决定收尾| Final["verify final 独立终评"]
    Explore -->|时限或预算用尽，无法继续| Report["交付源码、报告和证据范围"]
    Final -->|终评完整 L2 通过且契约要求框架验收| Framework["framework_accept 实测整层前向"]
    Final -->|任务达到终态| Report
    Framework -->|证据不足，仍可重测| Framework
    Framework -->|采用候选、保留参考或到期| Report
```

### 2.1 准备任务

- `operator_capabilities` 可核对已启用的工具和后端。需求需要起草时，用 `operator_normalize`
  取得提案，请宿主核对语义字段后再提交。
- `operator_prepare` 接收 `request`、`operator`、`precision`、`shapes` 和 `run_dir`。
  `request` 保留用户原意，显式字段决定契约。准备阶段冻结工作负载、参考语义、容差、验证预算
  和适用的框架验收判据。回包提供 `host_task.task_id`、`contract_hash` 和预算视图，默认取值通过
  `assumptions` 回显。
- 优化已有实现时，可用 `seed_source` 封存原始源码。先用该源码建立完整 L2 和有效 L3 的基线，
  再验证优化候选。若声明框架验收，可用 `framework_inputs` 在准备时登记并封存输入清单。

[声明解析](../../operator_agent/core/task_declaration.py) ·
[任务准备和封存](../../operator_agent/app/hitl_tools.py#L734)

### 2.2 取上下文并验证候选

调用 `operator_context(phase="generate", backend=…)`，读取 `context.authoritative` 中的
`kernel` 调用约定、参数名、形状、dtype、布局和正确性套件。DSH 结合这些约束和领域材料生成
完整源码，提交给 `operator_verify`。宿主自己编写的候选用 `candidate_origin="outer"` 归因。
生产 GPU 路径使用 `backend="ssh"` 和授权目标。使用 `fake` 后端可在 CPU 上验证流程，
回执标记为 `test_only`。

| 级别 | 检查 | 看什么 |
| --- | --- | --- |
| L1 | 编译及执行前检查 | 候选可否进入功能验证。 |
| L2 | 参考比对和契约要求的正确性套件 | 逐用例结果、容差、非有限值与覆盖范围。完整 L2 才能为同一份源码取得终评资格。 |
| L3 | 在设备上测量候选和基线 | 结合测量有效性、可比条件和冻结目标读取延迟或加速比。 |

常规探索用 `verification_purpose="explore"`。可以用 `stop_after="L2"` 先确认正确性，再对
正确候选测性能。完成回包给出 `round`、`levels`、`verdicts`、源码哈希及报告路径。
数值比较的常规元素级判据要求绝对误差和相对误差**同时**超阈，整体结果还取决于匹配率、
非有限值及实际启用的正确性套件。
[上下文实现](../../operator_agent/generate/host_context.py) ·
[验证入口](../../operator_agent/app/hitl_tools.py#L936) ·
[容差规则](../../operator_agent/core/tolerance.py)

### 2.3 按证据迭代

| 当前证据 | 宿主动作 |
| --- | --- |
| 编译或正确性失败 | 用 `operator_context(phase="repair", verification_round=round)` 读取同一轮的源码、逐级反馈与诊断。根据证据修改源码并再次验证。 |
| 已完成 L2 数值失败，触发条件还不够清楚 | 按第 3 节缩小触发条件并导出回归测试。 |
| 正确性通过，性能观测有效 | 用 `phase="optimize"` 取得优化上下文。可以随上下文登记假设，并在验证新候选时传回 `experiment_id`，关联改动和结果。 |
| 测量受干扰或缺少可比证据 | 一起读取 `route`、`eligibility`、`validity` 和 `conflict`。遇到 `hold_for_measurement`，恢复可比条件并重测同一份源码。 |

需要定位瓶颈时，`operator_profile` 可对完整通过 L2 且记录了 `selected_gpu` 的轮次执行 NCU
采样。采样绑定原源码、契约、用例和 GPU，与设备验证按租约协调。每任务最多两次，每次上限
300 秒，使用独立的采样额度。采样用于解释瓶颈，改动的性能收益由 L3 验证。
[修复与优化上下文](../../operator_agent/app/host_workflow.py#L481) ·
[采样入口](../../operator_agent/app/hitl_tools.py#L1051)

## 3. 数值失败的复现与回归测试

复现工具适用于开发阶段仍开放、具备受支持的 FP16 或 FP32 参考实现、且已有任务账本接受的
**L1 通过 / L2 数值失败**轮次。工具从该轮读取封存候选、参考和数值判据，并将观测与导出作为
原任务下的 Job 记录。

1. 在 `operator_context(phase="repair", verification_round=round)` 的回包中读取
   `context.repro.example_spec`。输入规格描述随机种子、抽样顺序、dtype、设备、张量形状、
   布局和标量参数。
2. 用同一 `run_dir` 与 `verification_round` 调用 `operator_repro_observe(spec=…)`。
   从 `comparison` 读取坏点数、误差和非有限值等统计，保留 `mismatch` 触发样本和
   `match` 通过对照各自的 `observation_id`。对照只改变一个输入因素。
3. 把两个 ID 分别作为 `target_observation`、`control_observation` 传给
   `operator_repro_export`。观测与导出沿用同一执行环境。缺陷版连续两轮均触发目标数值断言
   且通过对照后，工具发布包含 `test_repro.py`、`evaluator.json`、绑定源码和回执的目录。

拿到修复版源码后，在具备算子依赖的环境中执行双版本复验。

```bash
python -m operator_agent.repro.evaluate \
  --case "$artifact_dir" --fix "$fixed_py" --output "$receipt_json"
```

`reproduced` 要求同一测试在缺陷版每轮都触发目标并通过对照，在修复版每轮都通过目标与对照。
评测记录绑定测试、参考和两版实现。回归测试确认这条失配是否修复，修复版仍需通过任务契约规定的
完整 L2，以及适用的性能与框架验收。
[复现工具用法](../../benchmarks/repro/README.md#为当前任务生成回归测试) ·
[Host 复现入口](../../operator_agent/app/repro_tools.py) ·
[双版本评测器](../../operator_agent/repro/evaluator.py)

训练快照可在 DSH 的新会话从 `operator_training_repro_export` 建立独立复现任务，并用同一个
双版本评测器复验导出包。训练任务有自己的 `run_dir`、单次工具时限、状态与取消回执。
训练复现是**独立的一次性任务**：不挂在正在跑的算子任务上，活跃算子任务里插件会要求沿用当前
任务目录，而训练复现要求一个全新的 `run_dir`——两者不能同时满足，要起训练复现请先 `/op new`
或另开会话。

这条路径已在**真 DSH 会话**里跑通（阶段 B · H20 技术验收）：相位守卫（未绑定时拦开发类工具、
绑定后放行；活跃任务里换新目录被拦下并指向 `/op new`）确认生效，导出的包用独立 CLI 复验得
`reproduced`，且导出与复验跑在**同一张物理卡**上。
「B 后 · 首版 Agent 验收」也过了：真模型自己选样、导出、按证据改候选并复验，独立终评在
可见包与**封着的额外输入**上都判 `reproduced`，最终交付由终评决定。
[训练复现试点和运行方式](training-repro-plan.md#6-试点骨架使用方法) ·
[阶段 B 证据](dsh-training-repro-evidence.md) ·
[「B 后」证据](dsh-training-repro-agent-evidence.md)

## 4. 独立终评与框架验收

**独立终评为最终交付的源码产生一轮重新执行的证据。** 探索可以提前停在 L2，也可以多次测量后
按成绩选择候选。单次最快的读数可能受测量波动影响。终评锁定已完整通过 L2 的源码，沿用冻结用例
与判据再跑一轮。发起 `operator_verify(verification_purpose="final")` 后，任务关闭继续开发的
验证入口。账本有合格推荐时优先确认推荐源码，显式改选另一份有完整 L2 证据的源码需要提供
`override_reason`。探索无法花掉预留的终评额度。

`host_task.phase="final_complete"` 表示终评在时限内完成且完整 L2 通过。性能交付须同时核对
终评的 L3、有效性和基线可比证据，再决定报告中的性能结论。
[终评源码选择](../../operator_agent/app/hitl_tools.py#L898) ·
[预算与终态判定](../../operator_agent/execute/host_task_budget.py)

契约声明 `framework_accept` 时，完整通过终评 L2 后，任务在框架决定入账前保持待验收。
终评回包和 `operator_resume` 提供 `next_action="run_framework_accept"` 与 `next_context`。
按计划为 `operator_framework_accept` 补齐 `missing` 中的参数，并传入终评轮次。工具核对
源码、契约、输入清单与参考臂身份，将候选接到实际前向调用点，核对调用计数，并分别报告算子和
整层测量。

| 回执决定 | 交付动作 |
| --- | --- |
| `adopt_candidate` | 采用候选，附上验收结论与证据。 |
| `keep_reference` | 保留参考实现，报告候选的测量与原因。 |
| `insufficient_evidence` | 在剩余额度和时限内，用同一份候选重新测量。 |

[框架验收计划与入口](../../operator_agent/app/framework_accept.py)

## 5. 预算、状态与恢复

默认任务墙钟预算为 600 秒，六次验证包含五次探索和一次终评。标准 DSH profile 在
`prepare` 或 `resume` 成功绑定任务后，另为每次主模型请求在发送前预留调用次数与输出 token。
预算在任务范围内持久化，失败和取消保留已发生的消耗。
[任务预算默认值](../../operator_agent/execute/host_task_budget.py#L51) ·
[DSH 预算和恢复说明](../design/dsh-host-context-workflow.md#状态预算与取消)

- `operator_status` 用于查询任务账本、预算、最近验证、最后一个完整 L2 候选及框架回执。
  `operator_resume` 用于接续已有任务。以回包中的 `next_action` 和 `next_context` 继续，
  复用原 `task_id`、契约、截止时间及已用额度。
- 验证、采样和复现支持 `wait=false`，可先拿 `invocation_id`。调用 `operator_cancel` 后，
  通过 `operator_status` 确认终态与清理状态。DSH 也提供无需模型请求的 `/op status` 和
  `/op cancel`。
- 预算耗尽、到期或终评失败时，报告已有候选、已确认的验证范围、证据链接和停止原因。
  用户明确要求另一项任务或改变冻结判据时，由宿主准备新的独立任务。

| 需要核对的事实 | 产物 |
| --- | --- |
| 任务身份和冻结条件 | `run_dir/declaration.json`、`contract.json` 和 `run.json` |
| Job 与预算的状态变化 | `run_dir/journal.jsonl` |
| 某一轮实际提交和通过的内容 | `verify-N/candidate.py`、`result.json`、`report.md` 和 `complete.json` 中的文件哈希 |
| 复现规格、统计及生成的测试 | `tool-calls/<invocation_id>/` 内的观测回执或导出目录 |
| 框架采用决定 | `operator_status` 或 `operator_resume` 返回的 `framework_decision` 和 `framework_receipt` |

[任务账本实现](../../operator_agent/core/task_journal.py) ·
[长工具监督](../../operator_agent/app/tool_calls.py) ·
[恢复入口](../../operator_agent/app/host_workflow.py#L738)

## 6. 验证证据

- **框架整链。** 2026-12-07 的 H20 FP16 Softmax（`512×1024`）验收从声明经 L2 探索、
  独立终评和整层前向走到封账。该次终评 L2 通过，L3 的证据不足以确认性能。框架回执记录候选
  进入了前向调用点，并给出 `keep_reference`。[真机验收记录 §13.2.10](../design/v09-model-integration-acceptance.md#13210-2026-12-07-收口一个-softmax--一张-h20--一条真实工具面)
- **契约 26 的复现接入。** CPU 集成测试覆盖失败验证、触发与对照、导出和双版本复验。安装版
  DSH Headless 冒烟覆盖新工具的发现。该接入的真实 GPU 和远端 SSH 复验仍待执行。
  [CPU 全链路测试](../../tests/unit/repro/test_host_repro.py) ·
  [安装冒烟入口](../../benchmarks/delivery/installed_smoke.py)
- **训练快照复现接入（契约 27）。** 训练快照 → 冻结用例 → 缺陷版自检 → 导出回归包 → 独立 CLI
  复验这条链在 CPU 上跑通了，fp32 与 fp16 各一次，结论 `reproduced`。回归包是自包含的：
  带着判定口径与容差，维护者拿到即可 `pytest test_repro.py` 复跑。
  2026-12-09 同一套流程在 `ssh h20` 的 GPU 5 上跑通受控注入的 fp16/fp32 两档，以及
  **采集适配器抓到的真实训练步**（Linear 反向带缺陷，抓下 5 个 fp16 反向样本并自动选出
  触发样本与对照），回执记录到物理卡 UUID 与 CUDA runtime，远端临时目录自动清理；
  包内测试在 H20 上直接复跑，缺陷版 1 失败 1 通过、换上修复版 2 通过。
  **尚未覆盖**的是 DSH 真会话调用。
  [训练复现计划](training-repro-plan.md) ·
  [首轮评审与问题清单](training-repro-review.md) ·
  [采集适配器](../../operator_agent/repro/capture.py) ·
  [训练复现端到端检查](../../tests/unit/repro/test_training_repro.py) ·
  [采集适配器检查](../../tests/unit/repro/test_training_capture.py)
