# v0.18 · Operator 专用 Harness 初版

目标是在 DSH 的新会话中直接选择 **Operator Agent**，让模型专注于算子实现。第一版把工具选择和一类确定性的证据读取交给宿主。模型仍负责设计、写代码、修复、提出假设和发起终评。

当前组合为插件 `0.2.14`、同一工作树构建的 Python 包 `0.7.2`、工具契约 `37`，共 15 个工具。P1–P5 原始对照使用契约 `33`。[终评、固定清单与恢复](improvements.md) 使用契约 `34`。

**[最终报告与契约 37 验收](final.md)** 汇总完整版本范围、七项工程目标、实测开销和剩余限制。新版准备阶段拒绝融合 LayerNorm 中不受支持或互相冲突的 eps 公式。新 FP16 Attention 任务始终包含 `s1537-nocausal`，旧任务仍按各自冻结的套件复核。以下各阶段数字保留原实验口径。

[契约 36 阶段盘点](review36.md)按最初七项目标复核。专用模式相对标准 DSH 达到三项开销目标，相对精简插件的收益集中在 Softmax 和融合任务。[P7 实测](p7.md)固定 Tokens Anywhere DeepSeek Flash，比较 low 和 high。专用 low 与精简 high 都交付 6/6，前者少用 38.82% Token。下文 P2–P5 表格保留早期结果。

[P7.1 自动修复证据消融](p71.md)固定 DeepSeek Flash low、15 个工具和相同角色提示，完成 12 对 H20 实验。自动组首修 12/12，手动组 9/12。排除一对设备回执异常的会话后，两组各交付 11/11，自动组少用 19.95% Token、少发 7 次请求、少修 3 轮。

[P7.2 未见故障泛化](p72.md)在 H20 上用 Tokens Anywhere DeepSeek Flash low 测试 LogSoftmax、MatMul 和 LayerNorm。手动组、自动组均 12/12 首修通过并独立交付。自动组少用 14.09% Token、少发 5 次请求，修复轮数相同。72 轮验证均有设备记录，LayerNorm 的 792 份参考回执均通过校验。

[P7.3 高难度故障](p73.md)完成 24 个会话。切换模型入口后，同走 MiniMax DeepSeek-Flash 的 9 对均首修通过并独立交付，自动组少用 2.03% Token、少发 2 次请求。LayerNorm 节省 29.99%，两个编译开局任务的自动组均补读 repair，合计多用 10.52%。首轮 3 对跨入口单列。

[P7.4 编译证据与重复读取](p74.md)在 H20 上用 MiniMax DeepSeek-Flash low 完成 12 对。手动与自动组均独立交付 12/12，自动组少用 3.45% Token、少发 3 次请求、多修 1 轮。MatMul 节省 21.81%，FlashAttention 增加 8.13%，LayerNorm 总用量基本持平。建议冻结这三题的优化。

[契约 35 的任务准备与本地回归](prepare.md)回放上轮 40 条 MCP 请求。12 条融合声明直接通过，2 条起点错误均可在原目录重试。原来意外执行 L3 的 10 个会话现在都冻结为 L2。

[契约 35 三组自然任务回归](natural35.md)使用 Tokens Anywhere DeepSeek low 与真实 H20。24 个会话全部独立交付，175 次请求共 5,389,523 Token。专用组比标准组少用 44.33% Token，比精简组少用 6.52%。三组各重试 prepare 两次，均未进入 L3。报告另列融合公式解析和编译失败分类两个待处理问题。

[契约 36 错误分类与修复证据](repair36.md)将两条真实 JIT 误分类纠正为编译失败。[H20 三组回归](natural36.md)中三组各交付 7/8，Attention 第二轮都缺少设备回执。其余 7 个配对题次中专用组比精简组少用 13.25% Token。单独补跑完整题次后，按 8 个题次比较少用 10.43%。统一 9 例复核发现精简组一份非因果尾块失败。

[契约 34 真实对照](incremental.md)使用精简插件与专用预设，在同一张 H20 上分别完成十候选固定清单，核对每轮模型看到的回执、历史重放量、SCNet 用量与独立终评。

[生成上下文对照](generate.md)在两组都启用专用预设和增量验证回执的条件下，单独检查固定清单首次读取 generate 的输入成本和历史重放。

[恢复上下文对照](resume-context.md)在两组都精简 generate 和探索回执的条件下，单独比较 operator_resume 的完整和精简回包，并用跨会话测试核对恢复后的任务身份、预算与文件顺序。

[终评与状态对照](terminal.md)在同一张 H20 上交换两组的运行顺序，核对终评后的调用、报告和全程用量。另用同一份终态账本单独测量 operator_status 的展示成本。

[契约 34 三组自然任务回归](natural34.md)按 P2 顺序启动 24 个会话，其中 3 次 SCNet 配额拒绝。保留三组均有完整用量的 6 个题次，专用组 6/6，精简组 4/6，标准组 5/6。专用组每成功任务比精简组少用 42.19% Token。三组均成功的 4 个题次仅差 0.15%，尚无修复轮数下降的证据。

本地验收使用 DSH Desktop `0.2.1-rc.2`、Node `24.14.1` 和 Python `3.12`。这是开发版，旧的同版本 Python wheel 可能有不同的契约。

## 怎么用

已装配两条插件记录且启用 `hostModelBudget: {}` 时，在提供预设注册表的 DSH Web 中新建会话，发送第一条消息前点开“标准模式”，选择 **Operator Agent**（ID 为 `operator`）。标准模式仍可选，预设不会修改默认模型、思考强度或个人配置。可先用 `/op doctor` 检查配对。

例如，在已有可用模型的会话中发送以下任务，将目录换成新的本地绝对路径。

> 在 /tmp/operator-relu-001 开发 FP32 ReLU，形状 [4, 8]，用 Python 和 fake 后端验证到 L2。先冻结契约、读取生成上下文，验证通过后对同一源码独立终评。报告终评轮次和源码哈希，注明仅为流程测试。

### 本地隔离查看预设

在仓库根目录执行。以下命令使用独立临时目录和本地 DSH 安装，不读取个人 DSH 凭据。启动后在浏览器打开终端输出的本地地址，检查新会话选择器。这里仅验证界面，脚本模型闭环见下节。

```bash
export DSH_INSTALL_DIR='/Applications/DSH Desktop.app/Contents/Resources/app'
export DSH_TEST_ELECTRON="$(command -v node)"
export DSHTEST_HOME="$(mktemp -d)"
dshtest=integrations/dsh-operator/bin/dshtest.mjs
node "$dshtest" pack --python "$PWD/.venv/bin/python3.12"
node "$dshtest" up --port 3181 --no-credentials
# 验证后在同一终端停止
node "$dshtest" down
```

### Headless 单次任务

仅用于已加载当前插件、配套 MCP 和所需模型的 headless profile。此次验收的 headless 默认没有预设注册表。随包的 [补丁](../../integrations/dsh-operator/examples/v018/headless.patch.json) 增加注册表并指定默认 ID。插件在新主会话创建时显式选中该预设。已提供注册表的 profile 不要重复插入。

```bash
dsh --profile headless \
  --patch "$PWD/integrations/dsh-operator/examples/v018/headless.patch.json" \
  --json '在 /tmp/operator-relu-002 用 Python 开发 FP32 ReLU，[4, 8]，fake 后端到 L2，独立终评并报告源码哈希。'
```

补丁本身不安装插件。此入口限新主会话，不与 `--session-id` 合用。已有任务可在新会话中指定原始 `run_dir`，请求调用 `operator_resume` 核对账本。常规 headless 沿用原有入口。

## 实现边界

| 组件 | 职责 |
|---|---|
| [DSH 插件入口](../../integrations/dsh-operator/index.mjs) | 安装既有主模型预算后，向可用的原生注册表注册预设。预设未选中时不注入领域角色或工作流提示。 |
| [Operator 预设](../../integrations/dsh-operator/operator-preset.mjs) | 在会话作用域装载 persona 和工作流。按 [manifest](../../integrations/dsh-operator/manifest.json) 的 15 个 host 工具限制模型可见范围。工具发现完成前保持关闭，发请求前再核对完整名称集合。 |
| [主模型预算](../../integrations/dsh-operator/host-model-budget.mjs) | 成功 prepare 或 resume 绑定任务后，在发往模型前预留调用和输出额度。绑定前首轮与辅助模型不计入该任务账本。 |
| [Python 工作流](../../operator_agent/app/host_workflow.py) | 沿用原有契约、验证资格、预算、证据、候选选择和独立终评。预设无权改写验证结果、自动审批候选或开启第二个模型循环。 |

### 验证参数被拒绝时

`operator_verify` 在启动验证进程前检查提交字段、类型、枚举和源码来源，`wait=false` 同样生效。例如误传模型参数 `max_output_tokens` 时，工具返回 `invalid_verify_arguments`、`unexpected_fields` 和 `verification_reserved=false`。移除多余字段后，在原任务上重试即可。探索次数和独立终评预留均保持不变。已发出的模型请求仍计入模型预算，进入验证后的运行失败也照常计数。

### 一次失败后发生什么

1. DSH 正常接收 `operator_verify` 回执。只对已接受、未被替换、未取消的结果追加有来源标记的上下文。异步提交只提示查询 `operator_status`，初版不跟踪异步回执自动取材。
2. 同步探索遇到可修复的 L1/L2 失败且仍有探索额度时，通过同一 Agent 的工具执行链读取一次 `operator_context(phase=repair, verification_round=本轮)`，沿用运行目录、后端和取消信号，附加 15 秒超时。该操作会落盘一份 repair 上下文，不触发额外模型请求或验证。若上一份自动摘要已成功交付，同一 Agent 连续收到同一任务、契约、后端、源码、轮次、调用 ID 和判定的回执时，只提示沿用摘要。显式取材始终执行。
3. 对齐任务、目录、契约、源码、后端及失败层级后，只追加证据路径、判定和诊断摘要，最多 4096 字符，不复制整份源码或日志。原 MCP 上下文上限仍为 48000 字符。取材超时、绑定不符或摘要过大时保留原始回执，提示模型按本轮信息自行查证。
4. 基础设施问题和测量无资格时提示暂停修改。若 L2 已通过、账本的性能目标仍缺读数且有探索额度，提示核对条件后补测 L3。有资格的性能失败才提示读取优化上下文、登记假设。账本建议终评时提示选取合格源码，框架验收待办和已结束任务分别提示验收或报告。此版本只自动读取修复证据，后续动作仍由模型发起。

## 本地复验

以下测试使用真实 DSH 进程、回环 HTTP 脚本模型和 Python MCP 的 fake 后端。无需模型账号或 GPU。使用已装好项目依赖的 Python 3.12 环境，在仓库根目录执行。

```bash
node --test integrations/dsh-operator/test/operator-preset.test.mjs
export DSH_APP_ROOT='/Applications/DSH Desktop.app/Contents/Resources/app'
OPERATOR_AGENT_PYTHON="$PWD/.venv/bin/python3.12" \
OPERATOR_AGENT_TEST_DSH_HOST_BUDGET=1 \
node --test --test-name-pattern='Operator preset|Operator retries' \
  integrations/dsh-operator/test/host-lifecycle-host.test.mjs
```

[宿主对照测试](../../integrations/dsh-operator/test/host-lifecycle-host.test.mjs) 在两组中都先把 ReLU 写成 `minimum`，触发数值失败，再提交 `maximum`，最后对修复后的同一源码独立终评。对照组是继承宿主工具的空预设，两组均停用了无关工具，未模拟完整的 Web 标准模式。

| 宿主配置 | 读取修复证据 | 脚本模型请求 | 绑定后账本记录 | 验证结果 |
|---|---|---:|---:|---|
| 通用对照 | 模型显式调用 | 7 | 6 | L2 失败 → 修复通过 → 同源码终评通过 |
| Operator Agent | 宿主自动调用 | 6 | 5 | L2 失败 → 修复通过 → 同源码终评通过 |

两组各落盘一次 generate 和一次 repair，终评轮次独立且未命中缓存。另两条宿主测试核对关闭预算时显式选择失败且零派发，以及绑定后只剩一次额度时不会发出第二次请求。[单元测试](../../integrations/dsh-operator/test/operator-preset.test.mjs) 另覆盖工具缺失、证据错配、取消、测量资格和摘要上限。

这里少了一次脚本指定的取材决策。模型输出由测试固定，无法据此推断真实 Token 节省、修复成功率或 GPU 加速。

## P1 · 真实模型对照

[三任务 H20 实验报告](p1.md) · [逐步用量与验证结果](p1.json)

SCNet DeepSeek-V4.1-Flash-1017-Event，low，每题每组 1 个新会话。通用与专用独立终评均 3/3。通用组使用 423,793 Token、16 次调用、2 轮修复，专用组使用 470,738 Token、17 次调用、3 轮修复。专用组的额外修复发生在从零生成的 Softmax 上。另用同一正确源码补测 Softmax，两组均无需修复，专用组少用 0.73% Token。

通用组在两个固定故障上都直接利用了验证回执，未单独请求修复上下文。专用组成功自动取材，未减少修复轮数。P3 进一步比较了原始回执、当前摘要和带失败样例的增强摘要。

## P2–P5 真实模型扩展对照

**v0.18 已经验证的优势是收窄工具选择和减少额外取材请求。** 原有契约、GPU 资格、独立终评和预算仍由之前的工作流提供。实验未证明再加一层角色和自动提示能稳定超过精简插件，或能提高最终内核性能。

| 实验 | 主要观察 |
|---|---|
| [P2 自然任务](p2.md) | 4 题 × 3 组 × 2 次。专用与标准均 7/8，精简插件 8/8。每个成功任务分别用 259,739、396,932、178,872 Token。 |
| [P3 故障证据消融](p3.md) | 手动与当前自动摘要都 8/8，均 9 轮修复。当前少用 17.03% Token。增强摘要在融合层上少用一轮，主实验受两次设备异常影响。 |
| [P4 性能优化](p4.md) | 三对主实验的独立 L2 为标准 2/3、专用 1/3。两组均未交付达到正式增益要求的版本。另列大尺寸 RMSNorm 和输出截断后的原账本恢复。 |
| [P5 长程与恢复](p5.md) | 自主调优均提前或因预算不足未测满。定序实验中恢复时能复述账本，却会把轮号当文件号。另列连续执行和覆盖检查。 |

### 工程目标核对

这些目标用于判断方向，样本不足以推断总体成功率或因果效应。[复跑与度量](protocol.md)提供逐请求记录、硬件与版本、预算和重建命令。

| 目标 | 观察 | 本轮判断 |
|---|---|---|
| 独立终评成功率不降 | P2 专用与标准持平，较精简低 12.5 个百分点。P4 主实验专用少完成一题 | 仅 P2 对标准持平 |
| 每成功任务 Token 至少少 15% | P2 对标准少 34.56%，对精简多 45.21% | 仅对标准达到 |
| 无效调用至少少 50% | P2 对标准 18 → 5，减少 72.22%。精简有 4 次 | 仅对标准达到 |
| 平均模型调用至少少 20% | P2 对标准 10.75 → 7.25。精简为 6.875 | 仅对标准达到 |
| 复杂修复成功率提高 15 个百分点 | P3 手动与当前终评持平，完整配对敏感性分析中增强首修多 1/8 | 未达到 |
| 终评遗漏为零 | P2 专用组有 1 次无合格候选而未终评。P4 另有合格候选却未完成终评 | 未达到 |
| 退化版本误交为零 | P4 主实验未误交退化版，但专用组遇到两次退化只完成一次有效回退交付 | 已交付样本中为零 |

### 初次实验后的开发优先级

1. 让宿主把推荐候选的精确路径和可提交参数一并返回，给独立终评预留足够模型调用。先回归 P2 的 4 个源码参数错误和 P4 FlashAttention 的最后一次请求。
2. 让恢复信息同时提供文件名、源码哈希、验证轮号和未完成清单。在用户明确要求测满时，区分性能收敛建议和覆盖目标。
3. 仅在数值错误确实有多类失败用例时验证增强摘要。优先扩大融合层和更难的 Attention 变体重复数，保留精简插件对照。暂不把增强摘要设为默认。

### 全部运行的审计范围

P1–P5 主实验、追加对照和恢复共 84 个 DSH 会话、745 次实发请求，累计已知 **35,113,475 Token**。其中 P3 一次请求超时未返回用量，所以总量是下界。恢复按合并后用量计一次。无模型的预检、起点和统一套件复核另记硬件结果。用 [离线检查入口](../../benchmarks/experiments/v018/check.py) 根据本机原始目录重建并比对 11 份 JSON。P5 实验性覆盖检查下两组都完成 10/10，专用组被拦下 4 次提前终评，用量为标准的 3.28 倍。该批对照中的覆盖检查和增强摘要均只用于实验。后续版本已将固定清单作为独立的可选功能实现，见[契约 34](improvements.md)。
