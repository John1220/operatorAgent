# v0.9 预训练算子回归试点计划

2026-12-09 · 试点计划与实现交接

## 1. 目标与首个用例

试点要让工程师从 DSH 提交一次训练算子修复任务，由 Agent 排查故障、固化回归用例、迭代候选，
最后交付通过独立复验的修复版。回归包随补丁交付，供其他工程师重放故障和在后续升级前复验。

首版限定一张 H20、一个 Linear 反向调用点和一类梯度数值失配。工程投入优先放在真机验证、失败反馈和
独立终评。候选改动先限定在一个 kernel，用户从提交到交付走完整流程。耗尽预算或证据不足时，Agent
交付已经确认的故障范围、可用的复现产物和停止原因。

### H20 受控用例验收执行链路

`h20-captured-dx` 选用线性层的输入梯度 `dX = dY @ W`。`W` 沿用 PyTorch `Linear` 的
`[out_features, in_features]` 布局。小训练块在 batch 行数非 4 的倍数时刻意清零最后一行 `dX`，
这样触发条件和预期对照已知，可以检查真机采集、同卡选样、DSH 导出和独立 CLI 复验有没有跑偏。
`origin: captured` 表示张量来自实际的 PyTorch 反向，故障来自受控注入。DSH 取证中的工具调用由夹具按
脚本发出。该快照是 FP16，阶段 B 另有 FP32 受控复验。阶段 B 的结论限于单调用点的链路可用。
[H20 用例与执行环境](dsh-training-repro-evidence.md#L15) · [同卡独立复验](dsh-training-repro-evidence.md#L66)

### 两次产品验收

1. **先用受控故障验收完整 Agent 流程。** 沿用 H20 的 Linear 反向用例。用户提供自然语言任务、
   待选的原始采集样本、原实现、参考和执行预算。Agent 自己决定工具调用、选样、修改和重试。预先标注的触发样本、
   通过对照与已知补丁留给验收。终评实际运行 Agent 提交的修复版，并核对其源码身份。
2. **再用历史真实故障衡量排障收益。** 选一条已关闭、能隔离到单卡的故障。以当时可取得的材料为起点，
   包括异常 step/rank、候选调用点或其快照、可重放的旧版和参考。用同一份起始材料和同一套执行工具，
   比较工程师直接用 CLI 排查与使用 DSH Agent 协助。记录从接手到修复版通过独立复验的时间、人工介入
   时间和 GPU 重跑次数，单列排队时间。

当前已有阶段 B 的运行证据。Agent 自主走完全程、真实故障修复与排障收益均待验收。国产卡适配和完整
训练步继续按阶段 C、D 验收。

## 2. 实现形态

首版沿用现有 **DSH + 插件 + Python MCP 服务**。DSH Agent 负责理解任务、选择排查方向、编写候选和
决定下一步。Python 在 H20 上重放和判定，提供可用于下一轮的失败证据。任务身份、执行预算、输入、
参考、容差与候选版本由工具绑定。Agent 用 `operator_status` 查进度，用户可以取消执行。
CLI 和 MCP 共用同一套 Python 重放逻辑，终评由独立进程执行。

```mermaid
flowchart TD
    User["用户提交任务、训练快照和预算"] --> Diagnose["DSH Agent 调用工具排查和选样"]
    Diagnose --> Repro["在 H20 上冻结并导出回归包"]
    Repro --> Repair["Agent 生成修复候选"]
    Repair --> Verify["Python 真机重放并返回验证证据"]
    Verify -->|数值仍失配且还有预算| Repair
    Verify -->|满足任务判据| Final["独立终评锁定的候选版本"]
    Final -->|通过| Deliver["交付补丁、回归包和回执"]
    Diagnose -->|证据不足或预算耗尽| Evidence["交付已取得的证据和停止原因"]
    Verify -->|证据不足或预算耗尽| Evidence
    Final -->|未通过| Evidence
```

当前 `operator_repro` 从已完成的 L2 数值失败轮次取输入。训练快照有独立的一次性导出入口
`operator_training_repro_export`，已验证缺陷版自检、回归包导出和独立复验。首版产品还需把这条入口
接入 DSH 的任务流程，让排查、候选验证与终评共享任务身份、预算和证据。当前框架验收测到层前向，
完整训练步的验收按阶段 D 推进。

**接入时的次序约束（阶段 B 实测得出）**　训练复现按设计是**独立的一次性任务**：活跃算子任务里
往新目录导出训练复现会被插件守卫挡下（"请保留当前任务目录…/op new"）。因此同一次流程里
**导出回归包要发生在算子任务绑定之前** —— Agent 先用训练快照导出冻结包，再开算子任务去
排查、改候选、终评。若要让导出发生在活跃任务**之内**，就得改守卫与预算口径，那是另一件事，
要单独定。
[Host 工作流](host-workflow.md) · [复现入口](../../operator_agent/app/repro_tools.py#L27) ·
[执行监督](../../operator_agent/app/tool_calls.py) ·
[框架前向测量](../../operator_agent/framework/model_forward.py#L713)

| 环节 | 首版 Agent 流程 |
| --- | --- |
| 接任务 | 读取用户描述、训练产物、原实现、参考和预算。记录模型或层名、调用点、step、rank 和反向阶段。 |
| 排查并导出回归包 | 在目标卡上选择稳定触发的样本和能通过的对照，冻结张量、shape、dtype、stride、摘要、参考与判据。模型读取摘要和产物引用，runner 读取张量。Agent 用 `operator_training_repro_select` 选样、`operator_training_repro_export` 导出，各用一个全新的绝对目录。**额度在这一步冻结**（`task_timeout` / `max_candidates`），导出继承选样的那一份。 |
| 生成并迭代修复 | 用冻结回归包验证候选，回传误差、失败位置、异常与实际设备。Agent 据此修改、重试或结束。用户要求提速时，在正确性通过后再进入性能优化。候选源码交给 `operator_training_repro_verify` —— 它与独立终评同一把尺子。**各步共同消耗额度**，候选数用尽即拒。 |
| 独立终评 | 锁定 Agent 实际提交的候选源码。在独立进程对两版重跑触发样本和通过对照，再用候选版测一组契约范围内的额外输入。额外输入和判据在任务开始时冻结，用于检验修复在其他输入上是否仍然成立。**这一步在会话之外**：额外输入在会话期间不在盘上（只有密文，密钥只在评测方手里），所以终评只能由评测方做。它同时决定任务终态与最终交付。 |
| 交付 | 通过时交付修复补丁、回归包与终评回执。未达到验收条件时交付已有复现材料、证据范围和停止原因。**交付以终评的 `final-receipt.json` 为准** —— Agent 在会话里写的说明只是「它打算交什么」。 |

## 3. 阶段和验收

| 阶段 | 工作 | 完成条件 |
| --- | --- | --- |
| A · CPU 开发 | 接通快照导入、任务冻结、日志和导出。以确定性小用例检查比对逻辑和缺失产物的错误回执。 | 同一份测试材料可以从独立进程读取并比对，回执关联输入、参考和实际执行版本。 |
| B · H20 技术验收 | 捕获小训练块的反向输入，在同一张共享 H20 上重放 `dX`，由夹具在 DSH 中驱动导出，再从 CLI 复验。 | 至少交付一个可复验用例。旧版连续两次触发同一数值断言，提供的修复版连续两次通过。对照在两版都通过，回执记录真实执行设备。 |
| B 后 · 首版 Agent 验收 | 从用户自然语言任务出发，Agent 自己决定排查、导出、修改、重试和提交终评。 | 独立验收确认旧版仍稳定触发，Agent 产出的修复版通过触发样本、通过对照和预先约定的额外输入。任务结束时能取回补丁、回归包和回执。 |
| C · 国产卡复验 | 选择一种目标卡和一套训练运行时。以昇腾和 MindSpeed 为试点假设，接入目标卡 runner，导入真实训练快照。卡型按可取得的试点环境确定。 | 在目标卡上完成捕获、重放、比对和独立复验。回执记录卡型、驱动、CANN、框架版本与对应产物。 |
| D · 训练步验收 | 选择 profiler 确认的热点，把已通过单算子验证的候选接回训练。核对前向、梯度和一次参数更新，再对照训练步表现。 | 固定输入、起始 checkpoint 和并行配置，确认框架命中候选，产出梯度、step 耗时、显存峰值和吞吐的对照回执。 |

重放失败需要区分数值失配、执行失败和证据不足。缺少输入、参考身份或独立回执时，将结果记为证据不足。
若异常依赖跨 rank 通信或并行切分，保留原 step 和 rank 的证据，转入与实际通信组匹配的多卡复现。

### 当前证据状态

| 阶段 | 状态 | 依据 |
| --- | --- | --- |
| A · CPU 开发 | **已闭环** | fp32 与 fp16 各跑通一次完整链路：缺陷版连续两轮 `gate_failure`、对照通过、修复版全过；缺陷不触发与输入非法两条路径都有回执留存。 |
| B · H20 技术验收 | **已通过** | 2026-12-09 在 `ssh h20` 的 GPU 5（`GPU-0c16a8be…`，H20 96GB）跑通两类用例：受控注入的 fp16/fp32，以及**采集适配器抓到的真实训练步**（Linear 反向带缺陷，抓下 5 个 fp16 反向样本，自动选出 3 个触发样本与 2 个对照样本）。两类的导出自检均通过，独立 CLI 复验均为 `reproduced`，缺陷版连续两轮 `gate_failure`、对照通过、修复版全过，回执记录到物理卡 UUID 与 CUDA runtime 13.0。自包含回归包传到 `/data3` 后可直接 `pytest test_repro.py`（缺陷版 1 失败 1 通过，换上修复版 `impl.py` 后 2 通过）。**2026-12-10 补齐 DSH 接线验收**。在装好的 DSH Headless 中，由交付夹具按脚本调起 `operator_training_repro_export`。会话内导出自检和相位守卫验证通过，导出的包用独立 CLI 复验得 `reproduced`（4 轮），且导出与复验跑在**同一张物理卡**上（UUID 逐轮核对）。这份证据用的是真机采集的快照（`origin: captured`），并核对了采集、选样与冻结的样本摘要。[阶段 B 证据](dsh-training-repro-evidence.md) |
| B 后 · 首版 Agent 验收 | **已通过** | 2026-12-10 在装好的 DSH Desktop（`--profile headless`）里用**真模型** `Qwen3.8-27B` 从一句自然语言任务起步，**特意先给它一份写错的候选**，好把「按证据迭代」跑到：Agent 自己调 `operator_training_repro_select`（`ssh h20` 的 GPU 5 上选样，选中的触发/对照与事先标注逐项一致）、`operator_training_repro_export`（自检 `passed`）、`operator_training_repro_verify`（**先失败**：`patch_fails`，回执给出 `n_bad=4 / max_abs=0.0389 / first_bad=31`）、再 `operator_training_repro_verify`（**后通过**：`reproduced`）。复现链路上**没有一步是用 shell 绕开工具面做的**。会话结束后在**独立进程**里终评两次：可见的回归包 `reproduced`（4 轮），**封着的额外输入**也 `reproduced`（4 轮），两次输入摘要不同（`target 5c260e0d…` vs `2ec6f4f7…`）—— 修复在 Agent 没见过的输入上同样成立。**留出答案是盲的**：留出明文（案例 + 采集原件）在开会前被消费掉、密钥只进内存（经环境变量交给终评子进程），盘上按内容摘要扫不出留出答案（会话前后各测一次）。**任务封账与最终交付由终评决定**，不由 Agent 自己决定：可见复验通过只记「候选已提交」，账由 `operator_agent.repro.finalize` 封成 `training_repro_verified`。**额度是任务级的**：验收方定的 `task_timeout=1800` / `max_candidates=3` 在选样那步冻结，导出继承同一份。验收的 20 条必要观察全部成立（`missing: []`），且五段产物被核对为**同一条链**。[「B 后」证据](dsh-training-repro-agent-evidence.md) |
| 历史真实故障试点 | 待验证 | 取得一条真实故障的原始材料后，验证 Agent 产出的修复版，并记录与人工排查的对照结果。 |
| C · 国产卡复验 | 未开始 | 整条链路尚未接入。 |
| D · 训练步验收 | 未开始 | 明确不在当前范围。 |

复核时实测的测试规模：Python `pytest tests/unit tests/hygiene` 为 **4820 passed / 2 skipped / 594 subtests**；
DSH 插件 `node --test test/*.test.mjs` 为 **211 项，204 pass / 7 skip / 0 fail**；
安装版 DSH Headless 冒烟通过，但它覆盖的是**工具发现**，不等于阶段 B 的"从 DSH 导出并走 CLI 复验"
—— 后者由 [`benchmarks/delivery/dsh_training_repro.py`](../../benchmarks/delivery/dsh_training_repro.py)
单独驱动，证据见[阶段 B 证据](dsh-training-repro-evidence.md)；
「B 后」那一条由 [`benchmarks/delivery/dsh_training_repro_agent.py`](../../benchmarks/delivery/dsh_training_repro_agent.py)
驱动（真模型 + 真会话 + 独立终评），证据见[「B 后」证据](dsh-training-repro-agent-evidence.md)。
[首轮评审与问题清单](training-repro-review.md)

## 4. GPU 资源与预约方式

| 用途 | 首轮资源安排 | 使用方式 |
| --- | --- | --- |
| 开发与契约测试 | CPU | 跑导入、错误路径、判据、文件身份和回执测试。 |
| 首个真机复现 | 1 张共享 H20，2–4 个各 30 分钟的低负载窗口 | 约 1–2 卡时，仅为首例计划估算。首个窗口检查运行环境和可用显存，完成捕获及首次重放。剩余窗口用于双版本复验和必要重测。开发和排队时间另计。 |
| 国产卡单卡验证 | 1 张与试点匹配的目标卡，短时访问 | 优先使用相同卡型和训练运行时，先做捕获、重放和正确性复验。 |
| 多卡验收 | 按问题涉及的实际通信组安排 | 选中依赖跨卡通信、并行切分或慢 rank 的故障时，再申请对应卡数和拓扑。 |

首例采用小 batch 和单层输入，记录实际显存峰值，按共享卡当时的可用显存调整用例规模。首版 Agent
沿用单卡，在启动前冻结时限及验证次数，并预留独立终评额度。机时预算优先满足正确性复现和修复验证。
如果做性能测量，在同卡同窗交错运行候选与基线，记录计时、离散度和有效性。测量受共享占用或启动
开销影响时，报告只给可确认的结论，并保留重测所需证据。

机时估算参考仓库已有的 H20 Softmax 实测。探索轮约 105 秒，独立终评约 114 秒，框架验收约 8 秒。
当时 L2 通过，算子级 L3 读数受启动开销影响，性能证据不足。这组耗时用于安排试点窗口，反向用例的
实际时间以首次运行回执为准。[H20 实测记录](../design/v09-model-integration-acceptance.md#L638)

## 5. 第一阶段交付物

- 一条可在 DSH 里演示的 H20 任务流程，从用户提交任务，到 Agent 排查、固化回归、按证据迭代和交付。
- 一份修复补丁及其独立终评回执，绑定 Agent 实际产出的源码、输入、参考和目标卡，附 CLI 独立复验命令。
- 一份可交接的回归包，包含触发样本、通过对照、梯度参考、输入与版本清单，以及缺陷版的复现证据。
- 一份试点报告，记录从接手到修复版通过独立终评的时间、人工介入、H20 实际占用和重试次数。未完成修复时，
  报告可用产物、证据范围和停止原因。应用到历史真实故障时，用可比的人工基线衡量排障收益。

H20 报告给出 CUDA 上的单卡回归结论。国产卡上的复现结论由阶段 C 提供，训练步收益和集群吞吐由阶段 D
在对应训练环境中验证。

## 6. 试点骨架使用方法

已接通阶段 A 的 CPU 验证与阶段 B 的 H20 技术验收。DSH 和 CLI 均可从训练快照创建单次任务，
缺陷版自检通过后可拿到回归包。代码中已接入 CUDA 和 SSH 的执行路径，H20 真卡已跑通，
国产卡验收待跑。训练专用入口沿用 Python 工具时限、任务账本及状态与取消接口，
模型预算绑定仍由常规算子开发任务负责。

在仓库根目录，用能导入 `operator_agent` 和 NumPy 的 Python 运行以下命令
（本仓是 `.venv` 时用 `.venv/bin/python`；系统 `python3` 通常没有 NumPy）。

```bash
work=$(mktemp -d)
python -m benchmarks.demos.demo_training_repro "$work/demo"
python -m operator_agent training-repro \
  --snapshot "$work/demo/snapshot.json" --defect-file "$work/demo/defect.py" \
  --run-dir "$work/run" --json-out "$work/export.json"
case_dir=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["artifact_dir"])' "$work/export.json")
python -m operator_agent.repro.evaluate --case "$case_dir" --fix "$work/demo/fixed.py" \
  --output "$work/evaluation.json" --quiet
```

预期独立复验返回 `reproduced`，报告记录缺陷版目标每轮触发、对照通过、修复版全部通过。导出结果的
`artifact_dir` 指向回归包，包里有输入 `.npz`、测试、参考、快照元数据、缺陷版源码和自检回执。
用同一 `run_dir` 和返回的 `invocation_id` 可以通过 `operator_status` 查询已完成的调用。

回归包是**自包含**的：除上述文件外还带 `conftest.py`、`repro_gate.py`、`repro_tolerance.py`
和 `gate_config.json`，所以拿到包的人可以直接 `pytest test_repro.py` 复跑（随包的是缺陷版，
表现为目标用例失败、对照通过），不必先装本仓。CLI 复验仍走
`python -m operator_agent.repro.evaluate --case <artifact_dir> --fix <fixed.py>`，
它会重新绑定判定口径，并把每轮的 `impl`/`reference` 哈希与绑定清单核对一遍。

`training-repro` 退出码 2 表示"本次没有产出可复验的包"，用 JSON 里的 `error` 与 `self_check`
区分原因：`training_repro_input_invalid` 是快照本身不合法，`self_check: matched` 是缺陷版
没触发差异，`training_repro_reference_overflow` 是采集到的量级装不下所选精度
（同一 step 改用 fp32 采集，或缩放张量）。

DSH 使用工具契约 27 配对的开发版插件和 MCP。在新会话中提供 `snapshot`、`defect_file` 和一个新的
绝对 `run_dir`，调用 `mcp__operator__operator_training_repro_export`。训练复现是**独立的一次性任务**，
不挂在正在跑的算子任务上：活跃算子任务里插件会要求沿用当前任务目录，而训练复现要求一个全新的
`run_dir`，两者不能同时满足——要起训练复现请先 `/op new` 或另开会话。
在 H20 上复验时，导出与独立复验使用同一个获授权的 SSH 目标和 GPU。
导出入口加 `--device cuda --backend ssh --host <别名> --gpu <卡号或 UUID>`，
独立评测入口传 `--backend ssh --host <别名> --gpu <卡号或 UUID>`。两条命令都可用 `--remote-python`
指定已装 NumPy 和 CUDA 版 PyTorch 的远端解释器。直接在 H20 上运行时使用本地后端，并通过
`CUDA_VISIBLE_DEVICES` 选卡。CPU 包保留 CPU 的运行条件，目标设备发生变化时从同一快照重新导出。

H20 上已经实测过的命令（`--gpu` 写卡号，`--remote-root` 指定远端工作目录，
`--timeout` 要给够两轮自检的时间，300 秒是够的）：

```bash
python -m operator_agent training-repro \
  --snapshot "$work/demo/snapshot.json" --defect-file "$work/demo/defect.py" \
  --run-dir "$work/run" --json-out "$work/export.json" \
  --device cuda --backend ssh --host h20 --gpu 5 --remote-root /data3 --timeout 300

case_dir=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["artifact_dir"])' "$work/export.json")
python -m operator_agent.repro.evaluate --case "$case_dir" --fix "$work/demo/fixed.py" \
  --output "$work/evaluation.json" --quiet \
  --backend ssh --host h20 --gpu 5 --remote-root /data3 --remote-python /usr/bin/python3
```

回执里的 `runs[].env.cuda_device` 记的是**物理卡**（`name` / `uuid` / `runtime`），
`runs[].identity` 记远端临时目录与 `scratch_removed` —— 跑完不会在远端留下目录。

### Agent 侧那三步：选样、导出、复验

训练复现现在是一条**多步**的链，三步各有工具，CLI 与 DSH 共用同一套 Python：

```bash
# 1) 在目标卡上选样：挑出触发样本与通过对照，产出可导入的快照
python -m operator_agent training-repro-select \
  --capture-dir "$work/case-a/capture" --defect-file "$work/case-a/defect.py" \
  --run-dir "$work/select" --device cuda --backend ssh --host h20 --gpu 5 \
  --remote-root /data3 --timeout 300

# 2) 导出回归包（一次有界的冻结 + 自检）
python -m operator_agent training-repro \
  --snapshot "$work/select/snapshot.json" --defect-file "$work/case-a/defect.py" \
  --run-dir "$work/export" --device cuda --backend ssh --host h20 --gpu 5 \
  --remote-root /data3 --timeout 300

# 3) 按证据复验候选：回传逐用例的坏点数、最大偏差与首个坏点
python -m operator_agent training-repro-verify \
  --run-dir "$work/export" --code-file "$work/fixed.py" \
  --device cuda --backend ssh --host h20 --gpu 5 --remote-root /data3 --timeout 300
```

DSH 侧的工具名分别是 `operator_training_repro_select`、
`operator_training_repro_export` 与 `operator_training_repro_verify`。三步共用执行监督
与任务账本：**导出之后账不封** —— Agent 还要改候选、按证据迭代；一次**通过**的复验
才把账封上。

选样的判据只有一份（`operator_agent/repro/shipped/repro_select.py`），连同那把尺子与
那份参考**按字节**下发到目标卡，进程内与远端跑同一段代码 —— 两处各写一遍就会漂。

### 「B 后」的验收怎么跑

验收由 [`benchmarks/delivery/dsh_training_repro_agent.py`](../../benchmarks/delivery/dsh_training_repro_agent.py)
驱动：装好的 DSH + **真模型**，一句自然语言任务起步；会话结束后在**独立进程**里复验
Agent 交上来的修复版，一份是可见的回归包，一份是**封着的额外输入**（密钥只在验收方
的环境里，Agent 读不到）。命令形状：

```bash
work=$(mktemp -d)
.venv/bin/python benchmarks/delivery/build.py --output "$work/dist" --python .venv/bin/python
/opt/homebrew/bin/python3.12 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install -q "$work/dist/artifacts/"*.whl numpy
"$work/venv/bin/python" benchmarks/delivery/dsh_training_repro_agent.py \
  --python "$work/venv/bin/python" --plugin "$work/dist/plugin/package" \
  --output "$work/acceptance" \
  --capture-dir "$work/material/visible/capture" --defect-file "$work/material/visible/defect.py" \
  --held-out-case "$work/material/heldout-case" --held-out-origin "$work/material/heldout" \
  --labelled-target sample-002.npz --labelled-control sample-000.npz \
  --host h20 --gpu 5 --remote-root /data3 \
  --task-timeout 1800 --max-candidates 3 \
  --base-url "$AGENT_ACCEPTANCE_BASE_URL"
```

验收端点**不在仓里**：驱动没有默认地址，`--base-url` 或 `AGENT_ACCEPTANCE_BASE_URL`
两者都没有就直接报错退出。真实地址与端口属于本机/供应商配置，写进被版本控制的源码
就等于把它带进公开仓（`tests/hygiene/test_repo_hygiene.py` 明令禁止，仓库里也留了
扫描器）。跑之前先 `export AGENT_ACCEPTANCE_BASE_URL=...`。

两组采集样本要**不相交**：Agent 可见的一组用来选样，事先留出的那一组封起来，
用来检验「修复在别的输入上还成立吗」。两组的采集见
[`benchmarks/demos/demo_capture_on_device.py`](../../benchmarks/demos/demo_capture_on_device.py)
的 `--batches` 与 `--seed`。

**盲测靠的是「盘上什么都没有」，不是「密钥在别处」。** 同一个账号下，DSH 的 `bash`
能读到盘上任何路径 —— 所以驱动在开会**之前**把留出明文**消费**掉（冻结出来的案例与
它的采集原件：样本字节与案例里的 `target.npz` 是同一批），密钥只在内存里，经环境变量
交给终评子进程。跑完盘上**没有**留出答案 —— 这一条由 `held_out.blindness()` 按**内容
摘要**扫盘实测，写进证据。

**目标只解析一次。** 提示词、选样、导出、复验、两次终评用的是同一个 `--host`/`--gpu`；
回执里的**物理 GPU UUID** 逐份核对，必须是同一张。

**额度由验收方定，写进提示词。** `--task-timeout` 与 `--max-candidates` 是**任务级**的：
在选样那一步冻结（写进任务目录的 `training-repro-budget.json`），导出继承同一份，
各步共同消耗。额度不写进提示词的话，模型会自己挑 —— 那就没有边界可言。

驱动产出一份证据 JSON（schema `dsh-training-repro-agent-evidence-v1`）：会话轮次与退出码、
模型实际调了哪些工具、选样回执、导出与复验回执、**每一次**候选（含失败的那些）、
Agent 自己写的交付说明、两次独立终评的回执、终评的最终回执，以及一组**必要观察**。
必要观察少任何一条，驱动就以非零码退出 —— 证据不成立就不算通过。
`refusal_was_loud` / `recovered_after_refusal` 只记不判：Agent 走哪条路是它自己的决定，
把它写进必要条件，验收就变成对模型行为的断言，而不是对系统的断言。

要验「失败 → 按回执改 → 重试通过」这条链，给驱动一份**故意写错的**起始候选：

```bash
"$work/venv/bin/python" benchmarks/delivery/dsh_training_repro_agent.py \
  ... --seed-candidate "$work/seed-candidate.py"
```

驱动会把它放进提示词，Agent 先拿它复验一次（拿到数值证据），再改、再复验。

**终评决定终态。** 可见复验通过只记「候选已提交」，任务**不封账**；封账由
`operator_agent.repro.finalize`（会话之外）决定，产出 `final-receipt.json` ——
那是**最终交付**。人要走同一条链时用
`python -m operator_agent training-repro-finalize --run-dir <dir> --visible-receipt <json> --held-out-receipt <json>`。

### 在真 DSH 会话里跑一次

上面的命令是 CLI。阶段 B 要求的"从 DSH 导出并走 CLI 复验"由
[`benchmarks/delivery/dsh_training_repro.py`](../../benchmarks/delivery/dsh_training_repro.py)
驱动：它装好本仓打出的插件与 wheel，在**装好的 DSH** 里开一场真会话，用交付夹具模型
按脚本发工具调用，把相位、`run_dir` 规则与独立复验的结论记成一份证据。

```bash
work=$(mktemp -d)
.venv/bin/python benchmarks/delivery/build.py --output "$work/dist" --python .venv/bin/python
/opt/homebrew/bin/python3.12 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install -q "$work/dist/artifacts/"*.whl numpy
"$work/venv/bin/python" benchmarks/delivery/dsh_training_repro.py \
  --python "$work/venv/bin/python" --plugin "$work/dist/plugin/package" --output "$work/evidence" \
  --snapshot "$work/demo/snapshot.json" --defect-file "$work/demo/defect.py" \
  --fix-file "$work/demo/fixed.py" --host h20 --gpu 5 --remote-root /data3
```

两处容易踩的坑：SSH 要用真实的 `HOME`，否则找不到 `~/.ssh/config`；
快照的 `target` / `control` 是**相对快照目录**的路径，驱动按快照**实际引用**拷样本 ——
采集格式的 `sample-*.npz` 也能导进去（早先硬编码拷 `target.npz` / `control.npz` 会导不进去）。
证据的含义与逐项结论见[阶段 B 证据](dsh-training-repro-evidence.md)。

### 从真实训练里抓一份快照

采集适配器在目标 `nn.Linear` 上挂反向钩子，把每次反向的 `dY`（输出侧梯度）与 `W`（权重）
记下来。抓到的就是训练里真正参与 matmul 的那两个量，布局不做翻译。

```python
from operator_agent.repro.capture import LinearBackwardCapture

with LinearBackwardCapture(target_layer, layer='layers.1.down_proj') as capture:
    for step in range(steps):
        capture.set_context(step=step, rank=rank)   # 标记接下来这条样本
        train_step()                                # 训练照常跑，反向时自动记一笔
    capture.write('/data3/case-a', case_id='llama-dx-1200',
                  call_site='model.layers.1.down_proj.backward', model='llama-7b',
                  framework_version='torch-2.13.0+cu130', param_name='layers.1.down_proj.weight')
```

写出来的是一份**采集目录**（`capture.json` + 若干 `sample-*.npz`），还不是快照 ——
「哪个样本触发差异」要拿缺陷版跑过才知道。于是选样：

```python
from operator_agent.repro.capture import select_samples

select_samples('/data3/case-a', 'defect.py')   # 写出 snapshot.json / target.npz / control.npz
```

选样用的是**与判定层同一把尺子**（`|a-e| > atol` 且 `|a-e|/(|e|+eps) > rtol`），
挑不出触发样本或挑不出通过对照时如实报错，不硬凑。之后这份目录就能直接喂给
`python -m operator_agent training-repro --snapshot /data3/case-a/snapshot.json --defect-file defect.py`。

**在目标设备上选样**：要求 CUDA 输入的候选在 CPU 上根本进不了算子，而 CPU 与 GPU 的
数值并不相同 ——「在 CPU 上触发」不等于「在目标卡上触发」。所以选样接受一个设备参数：

```python
select_samples('/data3/case-a', 'defect.py', device='cuda')   # 候选与参考都放到那张卡上比
```

指定了设备就**不给退回 CPU 的机会**：候选在目标设备上跑不起来就报错，而不是悄悄
换一条路径。判定口径与 CPU 路径完全一致（float32 化后同一条 ruler）。

**样本的来路可查**：采集时逐样本记了 `sha256`，选样读档时核对；选中样本的摘要随快照
的可选字段 `sample_sha256` 流到冻结阶段，冻结时再复核一次。样本在采集之后被换掉，
就在选样或冻结那一步报错 —— 快照不会顶着原来那次训练的 step / rank 去说别人的数据。

快照字段（`model` / `layer` / `stage` / `framework_version` / `param_name` / `batch_size` /
`sample_sha256`）都是可选的，但仍要求落在闭集内 —— 不在表里的字段一律拒绝，报错会列出缺哪些、多了哪些。

| 可继续细化的入口 | 当前约定 |
| --- | --- |
| 训练快照导入 | `training-repro-snapshot-v1` 必填 `case_id`、`origin`、`call_site`、`step`、`rank`，以及同目录下 `target` 和 `control` 的 `.npz` 相对路径；可选 `model`、`layer`、`stage`（`stage` 目前只接受 `backward`）、`framework_version`、`param_name`、`batch_size`、`sample_sha256`（选中样本在采集时记下的摘要，冻结阶段据此复核）。两个样本都存 `dY[M,O]` 和 `W[O,I]` 两个等精度、C 连续的 FP16 或 FP32 矩阵。字段集合是闭集：不在表里的字段一律拒绝，报错会列出缺哪些、多了哪些。接实际训练时，先在采集端转换成这个输入约定。 |
| 复现任务调度 | `operator_training_repro_export` 和 `operator-agent training-repro` 共用同一个 worker。添加操作或设备时，从冻结输入、绑定参考和运行回执三个位置扩展。 |
| 训练步验收 | 当前只对比显式输入梯度 `dX`。把候选接回 autograd、检查其他梯度和参数更新时，在训练适配器中固化相应输入和判据。 |
| 采集适配器 | **已实现**（`operator_agent/repro/capture.py`）。在目标 `nn.Linear` 上挂反向钩子记下每次反向的 `dY` 与 `W`，落成采集目录；再用 `select_samples` 拿缺陷版逐个试样本，挑出**触发**的与**通过**的，写成可导入的快照。选样可在指定设备上做（`device='cuda'`），并核对采集时记下的样本摘要。 |

[快照与回归包实现](../../operator_agent/repro/training.py) ·
[采集适配器](../../operator_agent/repro/capture.py) ·
[参考实现（冻结与选样共用同一份字节）](../../operator_agent/repro/shipped/reference.py) ·
[MCP 训练任务适配](../../operator_agent/app/training_repro_tools.py) ·
[受控用例生成器](../../benchmarks/demos/demo_training_repro.py) ·
[真机采集示例](../../benchmarks/demos/demo_capture_on_device.py) ·
[训练复现端到端检查](../../tests/unit/repro/test_training_repro.py) ·
[采集适配器检查](../../tests/unit/repro/test_training_capture.py) ·
[首轮评审与问题清单](training-repro-review.md)
