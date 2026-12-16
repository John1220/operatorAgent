# Changelog
## 0.2.14

- v0.18 收尾使用工具契约 37。融合 LayerNorm 核对公式常量和显式 eps。新 FP16 Attention 任务统一冻结九例，原八例账本按原哈希恢复。
- 账本确认独立终评完成时，Operator Agent 提示直接按完整回执报告。首次查询符合条件的终态任务时，`operator_status` 保留交付源码、选版、测量、预算及证据，省略调用历史。逐实例查询、重复查询、未结算与框架验收沿用原回包。
- 工具契约 36 的修复证据继续保留。L2 启动时的编译错误使用核验过的源码坐标。修复上下文与专用预设按布局呈现数值失败、匹配对照和相邻轮次的用例变化。
- 工具契约 35 的准备阶段改动继续保留。`operator_prepare` 支持融合残差 LayerNorm 的显式默认参数，在冻结前拒绝占位起点和路径，可用 `stop_after=L2` 限制探索与独立终评。
- 工具契约 34 引入的改动继续保留。支持通过封存源码独立终评、可选的固定候选清单和精简恢复回执。
- 固定清单每完成一项，Operator Agent 只向模型传递本轮判定、有效读数、选版、预算与下一项。独立终评和异常回执保留完整细节。同一修复回执连续送达时可复用已读提示。
- 可执行的固定清单首次显式读取 generate 时精简生成材料，保留完整契约、执行限制和下一项。再次读取可见完整材料。开放式生成沿用完整回包。
- 固定清单首次恢复时合并重复的性能和历史信息，保留 DSH 任务绑定、截止时间、选版、最近读数和下一项。再次读取或指定历史轮次可取完整恢复回包。
- 在提供预设注册表并启用宿主预算的 DSH 上新增可选 Operator Agent 模式。保留默认会话与原有插件入口。
- 预设按清单限制可见工具。编译或数值失败时自动读取同一轮修复证据，独立终评仍由宿主验证。
- 新增用于全新 Headless 会话的可选补丁 `examples/v018/headless.patch.json`。

## 0.2.13

**工具契约 29：可见复验通过不再等于任务完成；额度改成任务级。** 2026-12-10 的产品
评审指出两处：一次**通过**的可见复验就把账封上，于是会话之外跑的独立终评（其中包括
**预留的额外输入**）根本没有机会决定交付；而每次复验都按本次参数重新算超时，失败的
候选可以无限次地试。

于是：

* 复验通过只记「**候选已提交**」（`job_finished` 上带 `candidate`），**不封账**。
  封账与最终交付由 `operator_agent.repro.finalize` 决定 —— 它在会话之外核对两份终评
  回执（可见包 + 封着的额外输入）与账本里提交的那份候选，判过才封成
  `training_repro_verified`，判不过封成 `training_repro_rejected`。
* 额度（`task_timeout` / `max_candidates`）在**选样那一步**冻结，写进任务目录的
  `training-repro-budget.json`；导出**继承**同一份（快照就住在选样任务目录里），
  各步共同消耗，候选数用尽即拒。

开发树工具契约 **29** 在 `operator_training_repro_select` / `operator_training_repro_export`
/ `operator_training_repro_verify` 三个工具上增加 `task_timeout` 与 `max_candidates`
两个参数（可选，带默认值）。清单（`manifest.json`）随之重生成；
插件侧的 `TASK_TOOLS` / `READ_ONLY` / `BIND_TOOLS` 仍从清单读，不另抄一份。

**工具契约 28：训练复现链补上选样与复验两步。** 2026-12-10 的真模型会话暴露了缺口：
Agent 能导出回归包，却**不能自己选样**（选样只在 Python API 里），也**没有一条工具面
上的路**去按证据复验自己改的候选 —— 于是它绕过工具面，用 shell 跑 CLI 评测器。
那不算错，但工具面该有的两步得补上，否则「Agent 按证据迭代」这件事只能靠约定。

新增 `operator_training_repro_select`（在目标卡上从采集目录挑出触发样本与通过对照，
产出可导入的快照）与 `operator_training_repro_verify`（用导出的回归包复验一份候选，
回传逐用例的坏点数、最大偏差与首个坏点）。两步与导出共用执行监督与任务账本；
复验的判定走**评测器核心**，与独立终评同一把尺子。

选样的判据只有一份：`shipped/repro_select.py` 与那把尺子、那份参考**按字节**下发到
目标卡，进程内与远端跑同一段代码 —— 两处各写一遍就会漂，漂了就会出现
「选样说触发、导出说不触发」。

**训练复现任务不再在导出后封账。** 导出只是这条链的一步：Agent 还要改候选、按证据
迭代复验 —— 封早了，迭代就无处发生。（**封账**本身挪到了独立终评，见上面的契约 29。）

开发树工具契约 **28** 增加 `operator_training_repro_select` 与
`operator_training_repro_verify`。清单（`manifest.json`）随之重生成；
插件侧的 `TASK_TOOLS` / `READ_ONLY` / `BIND_TOOLS` 仍从清单读，不另抄一份。

开发树工具契约 **27** 增加训练快照复现入口 `operator_training_repro_export`。
DSH 和 CLI 共用执行监督及任务账本，导出的 Linear dX 回归包沿用双版本评测器。

**目录身份按「同一个目录」比，不再按字符串比。** 2026-12-10 的真 DSH 会话取证暴露出来：
Python 侧用 `Path(run_dir).resolve()` 写回 `run_dir`，它**解析符号链接**；JS 侧用
`path.resolve()`，只做**词法归一**。macOS 上 `/var` 是 `/private/var` 的软链，于是模型给的
`/var/folders/…` 与回执里的 `/private/var/folders/…` 不是同一个字符串 —— **同一个目录**被判成
两个，绑定被拒，会话直接以 `host_session_binding` 封掉。守卫卡在路径字面量上，而不是卡在
真正该卡的地方。任何路径里有软链（`/home` 挂到别处、工作区是软链）都会撞上同一条。

新增 `canonicalDir` / `sameDirectory`：按「解析最深的已存在祖先的符号链接，再接回剩余段」
归一，与 Python 的 `Path.resolve()` 同义，路径不存在时也不抛（prepare 的目标目录本来就是在
被解析**之前**才创建的）。判定规则是**同源比字符串、异源比目录**：两个路径都来自同一次
请求（或都来自同一条回执）时按字符串比；一个来自请求、一个来自回执时按 `sameDirectory` 比。
归一**只用于跨语言比较**，插件自己的记账（`runDirs` / `oldRunDirs`）仍用词法路径 ——
那是插件自己的口径，不该被宿主文件系统的软链布局改写。

这条规则顺带把一处**漏网的松口**收紧：旧任务目录若换个写法（软链）再来一次，
按字符串比会把它当成新目录而放行额度，按目录比则仍然是旧目录 —— 不给新额度。

受影响的比较点：相位机的绑定校验与目录授权、预算侧的 pending 目录校验、
活跃相位的「沿用当前任务目录」守卫、新任务入口的目录复用检查。

**已知限制（P17）**：恢复历史会话时，目录身份在**重放当下**重新解析，结果依赖当下的
文件系统状态 —— 同一份事件最初重放成 `active`，把那个别名删掉之后（真实任务目录仍在）
会变成 `blocked` / `host_session_binding`。触发条件窄（两个路径写法不同**且**其中一个
消失），且当前行为是**失败关闭**：身份无法确认就封会话，而不是放行额度 —— 对预算守卫
来说这是安全的那一侧。要根治得把解析出的身份持久化下来再喂回重放，那会动到
「重放是纯函数、只吃 DSH 事件」这条设计，本轮不做。

开发树工具契约 **27** 增加训练快照复现入口 `operator_training_repro_export`。
DSH 和 CLI 共用执行监督及任务账本，导出的 Linear dX 回归包沿用双版本评测器。

开发树工具契约 **26** 新增按需数值复现。DSH 可在原任务中调用
`operator_repro_observe` 和 `operator_repro_export`，把失败验证轮次的观测导出为回归测试。
两项工具共用验证 worker 的监督、取消和任务账本，独立双版本复验由 Python 评测入口执行。

配套 Python `0.7.2` / 工具契约 **23**（清单未变）。一条来自 2026-12-07 的实况：一次算子任务
跑完封账后，会话在讨论态**连自己的仓库都碰不到** —— `read` / `grep` / `bash` / `edit` /
`write` 与算子工具一起被同一条守卫拦下，于是「把回执写进设计文档、读一眼证据目录、跑一遍
测试」这些不收算子预算的事全做不了，只能另开一个会话或者干脆放弃。

守卫原本写的是「除只读工具外全拦」。现在讨论态只拦**会花预算**的两类：

- **算子工具**（`mcp__operator__*`，只读那几条除外）—— 它们会开验证轮、动任务账本；
- **派发工具**（`subagent` / `subagent_fork` / `workflow`）—— 子代理带着自己的额度开工，
  主会话的账本管不住它。

原生的工作区工具放行。代价如实记在这里：`bash` 在讨论态可用，意味着可以绕过工具面直接调
CLI；算子侧的验证额度仍由 Python 账本约束，但**模型预算不再由本插件的账本计**。这是有意
的取舍：封账之后仍然要能读证据、写报告、跑测试，而把整个工作区锁死并没有真的守住预算
（预算在算子工具与子代理身上）。

绑定期（`active`）的守卫一行没改 —— 任务执行中仍然只允许算子工具，测试里两半都钉住了。

## 0.2.12

配套 Python `0.7.2` / 工具契约 **23**（清单未变）。两件事都来自 2026-12-06 的实况：
进程内的预算插件还停在 v0.8.2 那棵树，而 MCP 子进程已经升到 23 —— 于是每次事件提交都在
`lstat '<run>/host-task.json'` 上以 `ENOENT` 收场。

**① 绑定期握手。** `operator_prepare` / `operator_resume` 成功回执在绑定前先核两件事：
`run.json` 记录的 `tool_version` 必须等于清单里的 `tool_version`，预算状态必须真的在任务
账本里（`budget_opened`）。四种拒绝各自一个稳定 code，取代原来那个指向文件的 `ENOENT`：
`host_task_version`（另一代写的任务）/ `host_task_ledger`（账本里没有预算事件）/
`host_task_legacy`（只有 `host-task.json` 的老目录）/ `host_task_layout`（缺 `run.json`）。
另把 `taskState` 的通用拒绝换成 `host_task_identity`。拒绝发生在建账之前，不会留下半个
`host-model-budget.json`。

**② `bin/dshtest.mjs`：与开发 GUI 隔离的验收实例。** 插件代码走内容哈希快照
（`package.json` 的 `files` 清单，与 npm 发布会装出来的同一份），实例用随发行版的 `web`
profile + `--patch` overlay 插入两条记录，`DSH_HOME` 指向 `$DSHTEST_HOME` —— 不写任何
profile 的 `cordis.patch.yml`，不碰 `~/.dsh`。`pack` 会核对清单与 Python 判定层是否同代，
`doctor` 复核「快照不在仓库树里」与两边的契约号。设计说明与限制见
`docs/testing/dshtest.md`。

`up --provider` 必须与 `--providers <file>` 成对出现：随发行版的 `web` 模板只声明
`deepseek-official`，别的 provider（本机 desktop 用的 `aliyun`）要连 `baseURL` /
`apiKeyEnv` / `models` 一起写进 patch，否则 `agent-default-model` 指向一个不存在的
provider，直到第一次模型调用才失败。样例：`docs/testing/dshtest-providers.example.json`
（provider 定义先于引用写入 patch，`apiKeyEnv` 由 DSH 凭据系统解析，key 不落 patch）。

## 0.2.11

配套 Python `0.7.2` / 工具契约 **23**。新增 host 工具 `operator_framework_accept`：
从**冻结证据**（`run_dir` + `verification_round`）取候选，做整层框架验收，给出
「采用候选 / 保留参考 / 证据不足待重测」与下一步。加载时三条必核（证据完整性、
`candidate.py` 哈希、契约与 L2），不通过就以稳定 code 拒绝
（`evidence_drift` / `contract_drift` / `l2_not_passed` / `candidate_runtime_mismatch`）。
它是**只读**工具（不消耗模型预算）。

`operator_prepare` 新增可选 `framework_accept` 判据块（`adapter` / `min_forward_gain_pct` /
`warmup` / `repeat` / `inputs_sha256` / `baseline`，闭合子键）。**声明了 ⇒ 进契约 hash**：
框架验收的尺子被钉死，`operator_framework_accept` 的运行时判据与它逐子键不符 ⇒
`framework_contract_drift` 拒判（与容差相反 —— 容差是「声明 × 判据实现版本」的函数，
刻意不进 hash）。其中 `inputs_sha256`（输入清单文件哈希，覆盖 batches/model/atol/rtol/p95
上限）在**测量前**核对；`baseline`（参考臂实现身份）只有跑完才观测得到，在**测量后**
核对参考回执。未声明 ⇒ 沿用运行时参数，老契约 hash 一字不变（向后兼容）。

契约号为什么从 21 起而不是 18/19/20：那三个号属于已经发出去的 0.2.8/0.2.9/0.2.10 工件，
它们的源码改动不在当前树里（见下方重建说明）。本树把 21 作为自己的新基线 ——
它多了一个那三版都没有的工具（`operator_framework_accept`）；22 把框架验收判据冻结进
契约，23 再补上输入清单哈希与参考臂基线身份。

⚠️ 本版**未打包**：`dsh-operator-agent-0.2.11.tgz` 尚未生成，发版时补。


> **0.2.8 / 0.2.9 / 0.2.10 三节是 2026-12-05 重建的。** 它们的原文在一次工作区事故
> （`git reset --hard`）中随未提交改动一起丢失。重建依据是仓内留存的三个 tarball
> 与当时的记录；下面每条陈述都能对着工件核对。
>
> | 工件 | npm 版本 | 配套 Python | 工具契约 | host 工具数 |
> | --- | --- | --- | --- | --- |
> | `dsh-operator-agent-0.2.8.tgz` | 0.2.8 | 0.7.2 | 18 | 9 |
> | `dsh-operator-agent-0.2.9.tgz` | 0.2.9 | 0.7.2 | 19 | 9 |
> | `dsh-operator-agent-0.2.10.tgz` | 0.2.10 | 0.7.2 | 20 | 9 |
>
> ⚠️ **源码侧落后于工件侧**：当前树 `hitl_tools.TOOL_VERSION = 17`，`manifest.json`
> 也写 17，而三个工件是 18/19/20。契约 18→20 的源码改动同样在事故中丢失，只
> 重写回了一部分（`final_recommended` / `ptx_duplicates` 已回到预算账）。所以本仓
> 目前**不能复现 0.2.10 的工具面身份**，插件侧按清单比对契约号时会不一致。这是已知
> 缺口，不是新的回归；补齐 18→20 的源码是独立的一项工作。

## 0.2.10

配套 Python `0.7.2` / 工具契约 **20**。恢复普通 `primary_case` 任务排名；八轮完整 L3
上下文与恢复保持有界；实验父基线按精确轮次、最佳基线取入账前状态。A/B 成本查看与收益
比较分离，收益判定要求独立 run、相同起点/模型/硬件/预算和明确单双策略。旧 `0.2.9`
tarball 保留为历史工件。

## 0.2.9

配套 Python `0.7.2` / 工具契约 **19**。修复默认 eps 掩盖融合语义；多轮上下文改为有限
历史与证据引用，计划写入前预检。NCU 前后比较绑定 case/GPU/采集条件，排序、终评与恢复
共用 workload 判决；兄弟计划复用父核采集，PTX 同目标重复候选进入去重证据。旧 `0.2.8`
tarball 保留为历史工件。

## 0.2.8

配套 Python `0.7.2` / 工具契约 **18**。跨轮实验改为父子源码、采样 shape、具体改动、
子验证、改后 NCU 与独立 L3 的不可变前后对照；纯查看上下文不再创建实验。恢复时区分
终评资格与推荐，性能目标未建立先继续 L3。旧 `0.2.7` tarball 保留为历史工件。


## 0.2.7

配套 Python `0.7.2` / 工具契约 **17**。GPU 主机通配租约在取得实测 UUID 后原子升级；
`operator_context(phase=optimize)` 固化瓶颈假设、预期指标、NCU 观察与后续实验历史。
旧 `0.2.6` tarball 保留为历史工件。

## 0.2.6

配套 Python `0.7.2` / 工具契约 **16**。安装助手在写 profile 前核对 Python 版本与每个 host
工具的 schema hash；`/op status` 展示性能推荐、实际送评、正式交付结论和在飞清理状态。
随包包含 journal、profile 与 final-selection 接线；旧 `0.2.5` tarball 保留为历史工件。

## 0.2.5

新增 **uvx 安装形态**（配合 `operator-agent` 上架 PyPI）：`dsh-operator-agent-setup --runtime uvx`
不再建 venv，直接把 profile 的两条记录写成 `uvx --from dsh-operator-agent==0.7.2 …`，版本钉死避免
插件与判定层错配。要求本机有 `uv`；没有时助手会明确报错并提示改用 `--python/--wheel` 形态。
默认仍是路径形态，不影响已有安装。新增 uvx 相关用例 2 项。

## 0.2.4

修 `0.2.3` 的入口 bug：`bin/setup.mjs` 用路径字符串判断"是否被当作脚本执行"，而 npm 安装后的
`.bin/dsh-operator-agent-setup` 是**符号链接**，`npx dsh-operator-agent-setup` 会静默退出（exit 0
但什么都不做）。改用 `realpath` 比较，并补一条通过符号链接调用的回归测试。功能与 `0.2.3` 相同，
`0.2.3` 已 deprecated。

## 0.2.3

配套 Python `0.7.2`（工具契约 12）的**安装体验版**，不改判定语义、不改工件身份。新增：

- `dsh-operator-agent-setup`（npm `bin`）：校验或创建 Python 环境、写入 DSH profile 的两条覆盖记录、写前备份、留回执；一条命令替代「手工建 venv + 跑配置助手」。它起一次真实 MCP 握手核对七个 host 工具，重复执行幂等，`--dry-run` 可预览。
- `/op doctor`：无模型的安装自检。报告 CLI / MCP 可执行文件、工具契约与版本配对、Python 运行时、已接线后端；每条失败都带一条可复制的修复命令。

插件回归 148 passed / 0 failed / 7 skipped（跳过项需要本机 DSH Desktop 安装布局）。

## 0.2.2

配套 Python `0.7.2` 的本地有限支持版，工具契约 **12**。DSH 外层组装上下文、生成与修复源码；插件提供冻结领域事实、执行验证和持久预算。支持自然语言新任务、结束后普通讨论、同会话顺序执行、恢复与无模型查询/取消；旧任务截止和消耗保留。默认回复优先源码、验证结果与报告，内部细节按需展示；容差解释以具体回执为准。

正式工件的安装、回归、源码复评及本地封版身份见 v0.7.2 交付回执。历史候选实测保留原包身份，FakeBackend 恒为 test_only，H20 性能收益未建立。未公开发布到包仓库。

## 0.2.2-rc.6

配套 Python `0.7.2rc3`。支持用户新一轮自然语言提出下一项独立任务，由 DSH 判断意图并直接 prepare 新目录，无需 `/op new`。一次成功 prepare 消费本轮入口；旧任务截止、模型/验证账本和结果保留。普通讨论保持只读；意图不明先澄清，不能自动重开耗尽任务。运行时上下文、辅助消息、子会话不能授予自动入口；未知 prepare、在飞调用和未清理 worker 仍拒绝切换。`/op new` 保留手动兼容入口。

## 0.2.2-rc.5

配套 Python `0.7.2rc2`，修正任务结束后整条会话被旧截止阻塞的体验。原轮独立终评及总结结算后，进入只读结果讨论；预算停止后的下一轮也可讨论，旧任务预算不增加。新增无需模型的 `/op new [run_dir]` 与 `/op status`：用户原生命令显式授权下一项独立任务，同一会话可顺序执行多项任务。绑定、讨论状态和一次授权从原生会话事件恢复，模型文字或工具不能自行授予新额度。未知在飞模型/验证或未回收 worker 时拒绝切换。普通讨论在任务额度之外按 DSH 正常计费。

## 0.2.2-rc.4

配套 Python `0.7.2rc1`，工具契约 **12**，尚未正式封版。默认 host 组合包启用 `hostModelBudget: {}`：成功 prepare/resume 绑定任务后，在 DSH 主模型请求发送前预留调用数和输出 token，失败、取消与重启不补额度；绑定前准备、辅助模型和 legacy 转发不在该任务限额内，费用未知。新增只读 `operator_resume`、同 session 原生绑定恢复，以及无需模型的预算/候选路径/取消状态呈现。

本候选先支持单主会话单任务；绑定后的工具限定为七个 host 算子工具，项目背景须预先取材，用户后续消息仍由 DSH 接收。final 后的汇总仍计入原任务。legacy 模式需同时设置 MCP 的 `OPERATOR_AGENT_WORKFLOW: legacy` 和 `operator-tools.config.hostModelBudget: false`。本地真实 DSH + 测试 provider 已覆盖发送前超限、进程恢复和在飞取消；真实服务商与最终工件验收以本轮记录为准，不沿用旧 dev2 工件身份。

## 0.2.2-rc.3

配套 Python `0.7.2.dev2`，host prepare 在运行时拒绝 null 等非对象预算；host 验证和上下文继续拒绝没有任务账本的 legacy 目录。生成、上下文与取消协议保持 rc.2 行为。

## 0.2.2-rc.2

配套 Python `0.7.2.dev1`，补齐取消与截止竞争时的任务预留结算。监督进程确认回收 worker 后，只结算该 invocation 的验证记录；保留完成证据但不接受取消竞争中被拒收的结果作为最终候选。额度不退还，其他并发调用不受影响。rc.1 的真实外层验收保留原工件身份。

## 0.2.2-rc.1

配套 Python `0.7.2.dev0`，开发中的 DSH 外层工作流。组合包默认设置 `OPERATOR_AGENT_WORKFLOW=host`，提供领域上下文工具，由 DSH 组装消息、生成代码并决定修复；插件只执行验证。跨调用的验证任务账本保留独立终评额度，旧内层 run/repair/bench 不在 host 模式工具面中。独立 CLI 和显式 legacy MCP 保留。尚未正式封版，支持与实测结果以开发记录为准。

## 0.2.1

配套 Python `0.7.1` 的本地有限支持版，DSH 宿主兼容要求保持 `^0.2.1-rc.2`。模型转发需显式启用，使用 profile 中固定的宿主路由；Python 保留角色消息、生成/修复循环和任务预算。Coder 获得声明形状，FakeBackend 的执行限制进入生成及修复提示。真实模型生成、修复、在飞取消和 H20 Softmax 正确性已有验收记录；性能提升未确立，服务商停止与费用保持未知。会话自动选路、主会话归因不在本版支持范围。公开包仓库未发布。

## 0.2.1-rc.2

配套 Python `0.7.1.dev1` 的真实模型验收。FakeBackend 的 NumPy/math 执行限制加入生成和修复提示，避免 Python 候选使用执行侧不支持的 Torch。

## 0.2.1-rc.1

v0.7.1 开发候选提供可选的 DSH 宿主模型转发。启用后，Python 保留生成消息和预算账本，模型请求由 DSH 的 `ctx.llm` 发送。插件配置需要指定一条宿主模型路由和本地转发凭据。

## 0.2.0

配套 Python `0.7.0`，工具契约 `10`。本地有限支持版修正随包 DSH profile 覆盖示例，保留完整的 MCP 连接配置。真机工作流验收范围为 H20 FP16 Softmax `4096×4096`，性能与两臂收益按交付记录披露。

## 0.2.0-rc.2

配套 Python `0.7.0rc2`，工具契约 `10`，仍未正式发布。本版把 2026-11-04 真机跑出来的
缺陷逐条修掉，并首次跑完一整轮八格（记录见 `docs/status/phase1-eight-cell-20261104.md`）。

**修掉的缺陷（每一条都有回归用例）**

- **长响应被自己的网关掐断**：SSE 每片段都带封套，32K 输出在远未到 token 上限时就撞上
  1 MiB / 4096 块的老界，DSH 侧只看到 `Stream ended without finish_reason`。
  实测：同一请求重复 6 次，5 次卡在 1,048,xxx 字节。现在按输出上限缩放
  （32K ⇒ 32 MiB / 65536 块，4K 档保持原值）。本轮八格 178 条流记录 0 失败。
- **远端编译错误被记成基础设施故障**：`_INFRA_MARKERS` 含裸词 `ssh`，而编译错误消息形如
  `Remote compile error via SSH: ...`，于是被判 `infra_retry`（一次白烧 1148 s / 20 次调用）。
  现在编译错误优先，且裸词 `ssh` 换成具体形态。
- **预算耗尽被记成宿主故障**：改读账本 `remaining_calls`，记 `budget_calls_exhausted`。
- **宿主退出会丢掉已通过的候选**：验证服务的判定与宿主生死无关，现在取「最后一次
  各关全过的提交」；只在工作进程显式声明预算停止/通过后结束时才允许触发独立终评。
- **A 臂没有停滞规则**：连续 2 次 **valid** 的「跑对但没更快」即关闭验证服务
  （`no_gain_2_rounds`）；无效测量与编译失败不计入。
- **单个 case 传输未知会废掉整格**：已确认未知后补发一次新请求（不重试在飞请求）。
- **验证每次重连**：常驻会话默认开启。实测 L1+L2 384.9 s → 60.0 s，全量 405 s → 31.9 s。
- **PDL 配方教了一个编译不过的写法**：`@triton.jit(launch_pdl=True)` 在 Triton 3.7.1 上必失败，
  已改为只在启动点开。

**已知不合格**

- `sampling_comparability` 仍为 `not_established`（DSH 外层 usage 对账缺失，费用 unknown）。
- 八格的 Softmax B 测量均为 `degraded`，达标差值未知，详见更正后的八格记录。
- 主机满载（load 188/192）时 valid 带宽涨到 10–14%，此时任何 speedup 比较都不可判。

## 0.2.0-rc.1

v0.7 本地交付候选，配套 Python `0.7.0rc1`，工具契约 `10`，尚未正式发布。

- 新增显式 FakeBackend：CPU Python 验证、脚本模型、修复场景与预算/取消检查；输出始终标记 test_only，不能取得 GPU 性能验收资格。
- 修正 calibrated FP16 LayerNorm v2 的 X-only 输入契约，以及声明覆盖精度后的 profile 重算。
- 提供随包离线示例和 Python 3.12 安装验证；从 wheel/tgz 的干净环境验收与源码树检查分开记录。
- 本候选不包含正式同卡八格收益结论；已知限制和回退步骤见 v0.7 交付说明。

## 0.1.16

升号原因在 wheel 内，而且改的是**被读得最多的两个文件**：`core/hardware_caps.py`（新增
`TRITON_MIN_CC_MAJOR` / `triton_cc_verdict()` / `require_triton_support()` / `TritonUnsupported`）
与 `app/conductor.py`（紧跟硬件探测之后做一次 CC 下限预检）。

**行为变更**：目标设备申报出 `compute_capability < 7.0`（TITAN X 5.2 / P4、P40、P100 6.x）时，
运行在**第一次 LLM 调用之前**抛 `TritonUnsupported` 并停住，理由里带读到的 cc、设备名、下限与后果。
以前这类卡会一路跑到编译期，而失败路由的 `_INFRA_MARKERS` 只认 oom 那一族 ⇒
架构不支持被记成**候选失败**，跑完交出的是一张假的能力表（钱也照烧）。

- 7.x（Volta / Turing）只打一行 ⚠️ 提示：无 cp.async、bf16/tf32 视代次缺失、工具链正在移出 sm_70。
- **不拦「问不到 cc」的那些**：MockGPU、CPU 回退、`gfx90a` 一律判 unknown 后放行——那是探测诚实性
  的活（`smem_budget()` 与迁移门采集器管），混进来会把无 GPU 的开发路径整条打死。
- Python 侧同步 `0.6.7`；工具契约仍为 **9**，MCP 工具面一条命令都没动。
- **协议摘要本期第二次换号**：`b937fd8e…` → `5b9b0c8f…`（明细见 `docs/phase1/delivery-identity-rebind-20261031.md` §5.5）。
- 已知未覆盖：`verify` / `repair` **不经 Conductor**，那条路上架构不支持仍会被记成候选失败。
  不动 `_INFRA_MARKERS` 是有意的——加个 marker 会把它变成**无限重试**（这类卡永远不会成功），
  正确的形状是一个「环境不可用」终态，那需要单独设计，不在本次顺手改。

## 0.1.15

升号原因在 wheel 内，且**这次连随包 runner 一起改了**（`remote_scripts/run_kernel.py` 在
交付身份的 73 个文件里，改它必然换身份）：

- runner 的 `gpu_info` 现在自描述硬件：每 SM 共享内存、块可 opt-in 的字节数、L2 大小、
  每 SM 线程数、寄存器数、warp 宽度，并带 `probed_by`。**读不到就省键**，另给一条
  `hardware_report_missing` 说明——不许改用兜底常量。
- Designer 的 tile 预算（`generate/agents.py` 的 `smem_budget()`）改成
  **实测 > 按 cc 的常量表 > 被显式申报的 legacy 字段 > 抛**。原来最后一级是 `128` KB，
  它对 Ada（100 KB/SM）偏大 28%，而且让「没探测过硬件」在产物里长得像探测过。

**使用者可见的行为变更**：降级梯子的终点（CPU 回退 `LocalExecutor`，它的
`memory.local.size` 是 `"N/A"`）从此**不是一台可生成的 GPU**——Designer 在烧掉 LLM 调用之前
抛 `HardwareProbeFailed`，而不是借给它一个不存在的共享内存池子。

- Python 侧同步 `0.6.6`；工具契约仍为 **9**，MCP 工具面一条命令都没动。
- 两个共享内存上限（每 SM 与每块 opt-in）**只要有一个就够排 tile 预算**：`shared_memory_per_multiprocessor`
  不是每个 torch build 都暴露，要求两个都有等于按 torch 版本判卡。只有 opt-in 时按它取值
  （Hopper 227/228、Ada 99/100，取到的是偏小的那个，方向保守）。
- 同批（都不随包发布）：迁移门采集器 `benchmarks/probes/collect_unknown_card_probe.py` 接上
  `--from-probe`，`measure_launch_floor.py` 与 `calibrate_achievable_peak.py` 尾巴各打一行
  `PROBE_JSON {...}`（带本卡 uuid，取不到就省键）；门与采集器、runner 与 Designer 之间的字段契约
  共 59 条用例（`test_unknown_card_gates` 21 / `test_unknown_card_probe` 19 / `test_smem_budget` 19），
  变异表 `benchmarks/mut_specs/unknown_card_gates.py` 扩到 21 行（行为 18 / 结构 3，全 KILLED）。

## 0.1.14

一行没改插件壳本身，升号原因还是 wheel 内的 Python 代码：`app/cli.py` 新增三条子命令
`operator-agent ledger-new | ledger-fill | ledger-report`（一期 T3.7 人时表的填写入口），
`core/human_ledger.py` 的边界说明随之更新（**入口是 CLI，仍然不接 MCP 工具回包**，那会改工具契约）。

- Python 侧同步 `0.6.5`；工具契约仍为 **9**，MCP 工具面一条命令都没动。
- 同批新增未知卡迁移门探针 `benchmarks/probes/unknown_card_gates.py`（不随包发布），
  阶段 B runbook 的第 0 步与第 6 步现在直接调这两个入口。

## 0.1.13

换号原因仍然只是文档：一期清单、身份重绑记录与阶段 A 台账迁入 `docs/phase1/` 后，随包文字里的
文档路径又变了一次（本 `CHANGELOG.md` 与 `README.md`），且 Python 包根的模块清单 docstring 改成
了分层写法（`operator_agent/__init__.py`，在 wheel 内）。Python 侧同步 `0.6.4`。

- 工具行为、schema、宿主契约未变（工具契约仍为 **9**）。
- 一期文档索引现在在 `docs/phase1/README.md`；阶段 B 的执行前冻结计划在 `docs/phase1/stage-b-runbook-20261101.md`。

## 0.1.12

换号原因只有一件：一期文档搬进 `docs/phase1/` 后，随包的 `README.md` 与本 `CHANGELOG.md` 里引用的
文档路径变了，Python 侧 `human_ledger.py` 的模块说明也变了 —— 这些字节都在发布物里，按 `0.1.10`
立下的「版本号 ↔ 内容一一对应」规矩必须换号，不能沿用 `0.1.11` 的哈希。

- Python 侧同步升到 `0.6.3`；`0.6.2`/`0.1.11` 两个工件与其 SHA256 原样保留，不覆盖、不复用其验收。
- 工具行为、schema、宿主契约均未变（工具契约仍为 **9**，`npm test` 仍 58 条）。
- 文档位置：一期清单与两份记录现在在 `docs/phase1/`，索引见 `docs/phase1/README.md`。

## 0.1.11

换号只因 Python 侧身份变了：`operator_agent/` 从包根平铺分为五层，`protocol_identity()` 的 73 条清单里 70 条路径键
带层、59 个文件内容随 import 重写而变，聚合摘要从 `78993c98…` 变为 `e8c7f2c6…`。npm 壳自身的行为、schema 与宿主契约
均未变更（工具契约仍为 **9**，`npm test` 仍 58 条）。

- 与 `0.6.1` 的关系必须说清：在盘的 `0.6.1` wheel 是平铺布局，仓库 HEAD 的 `0.6.1` 源码是分层布局，
  同号两物正是 `0.1.10` 修掉过的缺陷，因此 Python 侧升 `0.6.2`、壳侧同步升 `0.1.11`。
- 分层前的冻结记录（S5/S6、GPU 中断恢复、发布形态）从此只读、不可当新身份引用，见
  `docs/phase1/delivery-identity-rebind-20261031.md`。

## 0.1.10

首个按公开发布形态打包的版本；工具契约仍为 **9**，工具行为、schema 与指令均未变更。

- 包内随附 `LICENSE` 与 `NOTICE`（Apache-2.0 §4 要求分发时随附许可副本）。此前 `.tgz`
  只声明 `license` 字段、不带许可正文，安装方拿不到条文。
- `private` 由 `true` 改为 `false`，可 `npm publish`；版本号从 `0.1.9` 前进到 `0.1.10`，
  避免「同版本号、不同内容」——0.1.9 那两份本地构建继续用各自 SHA256 区分。
- 两份许可文件是仓库根目录的**逐字节副本**，由 `tests/hygiene/test_packaging.py` 守卫，防止改一处忘另一处。

## 0.1.9

- 工具契约 9：修复入口支持任务墙钟、模型调用和验证额度，并在派发前记录预算；失败调用不退款。
- 逐级保存完成时间、源码/契约身份与已知 API usage 水位；缺失 usage 保持未知。
- S4 专用受控 SSH 模式可校验指定设备及现有 runner，持有的持久会话支持有界清理；无回执或强杀后远端状态仍为未知。

## 0.1.8

- 工具契约 8：资源预检不再把 dtype 字符串、逻辑 tile、累加器或流水参数提升为物理 shared 存储；不明确时记录 unknown 并继续原生检查。
- L1 保存 `resource_precheck` 的状态、证据来源和逐组配置；实际编译仍按原有结果判定。
- 源码与模板剪枝、结构升级门共用有证据的资源边界；混合缓冲区各自计算 dtype/copies，保留既有上限与宽松系数。
- autotune 多配置不拼轴；单 binary 回执不能代表多配置或多 launch。完整边界见仓库 S3 记录。

## 0.1.7

- 工具契约 7：新增 `operator_cancel`、CLI cancel 与 `/op cancel <run_dir> <invocation_id>`。
- 同步 verify/repair/bench 通过受监督工作进程执行，MCP 可在调用期间响应取消通知；CLI Ctrl-C/SIGTERM 清理后返回取消 JSON。
- status 展示实例身份、cancelled 终态、本机清理和远端/服务商未知状态；重复取消和已结束调用保留原结果。
- 取消不退还已有模型/验证预留，不补造成功结果。生产任务跨进程时间统一系统单调时钟，兼容 macOS Python 3.9。

## 0.1.6

命令执行完**有回执**了：首行以 `✓` / `✗` 开头，收起状态下一眼能看出跑成没有。

- **为什么要回执**：宿主折叠摘要只有首行可见（`nowrap` + `ellipsis`），而
  `GenericCommandCard` 对成功和失败只改一个 `data-state` 属性 —— 收起时两者的
  文字外观几乎一样。没有回执的话，「执行了」这件事仍然要用户点开才知道，
  这正是上一版没解决干净的部分。
- **成功**：`✓ 已执行 · 算子判定层 0.6.0 · 后端 local/mock/ssh · 10 个算子有输入布局`
  （53 字符）；`/op status` 是 `✓ 查询完成 · 相位 done（进程已结束）`（23 字符）。
- **失败四类都有 `✗` 且说清类型**：判定层拒绝 → `✗ 判定层拒绝`；命令没装 →
  `✗ 未执行 · not_installed`；回包不是 JSON → `✗ 读数不可用`；缺参数/未知子命令 →
  `✗ 缺参数` / `✗ 未知子命令`。**取消不挂 `✗`**（那是人的正常操作，写 `已取消`）。
- **给首行腾预算**：`tool` 号从首行挪到明细的 `工具版本：tool 1` 行 —— 它是回包契约
  版本，和判定层版本不是一回事，不能合并，但也不该占折叠态的位置。
- **`/op status` 相位不再重复**：首行已经写了相位，展开态不再回声一遍。
- **`/op help` 也带 `✓`**，并说明折叠时只看首行、点它展开。
- **测试从 42 条加到 50 条**：首行 ✓ 开头、长度上限（capabilities ≤ 60、status ≤ 40）、
  长路径不进首行、tool 号不进首行但留在明细、四类失败各自的 `✗`、帮助也带回执。
- **顺带修了三条旧测试的断言落点**：它们用假 CLI 把路径塞进 `phase` 字段，再去断言
  `相位：<路径>`；相位改成只出现在首行后这些断言失去依托，改为断言权威落点
  `目录：<路径>`（含 `host-contract` 那条真宿主测试）。

## 0.1.5

`/op capabilities` 换个首行，修掉「命令看起来没执行」这个误读。

- **根因不在插件，在宿主的折叠摘要**：`/op` 的结果是 `GenericCommandCard` 节点，
  **默认折叠**，折叠时把 `command/done` 的整段文本塞进单行摘要（换行被压平、溢出折行）。
  多行的 capabilities 输出因此在折叠态长得像页眉，用户会以为命令没响应 —— 实际上
  每次 `command/done` 都是 `success`，约 200 ms 返回。
- **首行改为自带摘要**：`算子判定层 0.6.0（tool 1）· 后端 local/mock/ssh ·
  10 个算子有输入布局`（52 字符）。折叠态一行就能读完，明细仍在后面，点开展开。
  没砍任何字段，只调整了首行的信息密度。
- **`/op help` 明说输出形态**：结果显示在对话里、是可折叠节点、不进模型上下文、
  不产生轮次。原来这层语义只在 README 里，用的人看不到。
- **测试从 39 条加到 42 条**：钉住首行含后端与覆盖数、首行 ≤ 60 字符（不铺算子名）、
  明细十个算子一个不少、后端为空时首行不崩也不编造。README §5.5 补了
  「为什么首行必须是摘要」，免得下次改格式化时把这条重新踩掉。

## 0.1.4

**文档更正**：上一版写错的两处事实，用隔离 `DSH_HOME` + 本机 CLI 实测推翻。

- **`engines.dsh` 失配 ≠「装不上」**。`dsh plugin --profile <p> add …` 是 pnpm 透传，
  **不做版本门禁**：用 CLI `0.1.1-rc.2` 装 `engines.dsh: ^0.2.1-rc.2` 的包，装得上。
  真正的把关在 **boot** —— `dsh-app-boot` 解析 profile 的 bundle 列表时
  `evaluatePluginCompatibility` 不过就抛错、被捕获进 `skippedBundles`，在 stderr 留一行
  `dsh: skipping profile bundle "<name>": <reason>`，然后照常启动。
  所以失配的表现是「**装好了但没生效**」，比报错更难查；`host-contract` 里那条
  `engines.dsh` 守卫正是为这个留的。
- **`dsh plugin … remove` 会同步 `dsh.profile.bundles`**。原来说「只摘 `dependencies`、
  得手工删 bundles、否则启动报 `skipping profile bundle`」是错的：实测 `add` 与 `remove`
  都会把 profile 的 `dsh.profile.bundles` 改成 `[base, web-app]` / `[base, web-app, 本包]`。
  README §2.3 已按实测改写（并留了「你的 CLI 版本不同就 `grep` 一眼确认」的话）。
- 顺手把「`ctx.get` 对未 inject 的服务也读得到 + `dsh-base` 装了 `dsh-working-directory`」
  这两条实测结论写进 README §5.5：`/op status` 的相对路径解析在真 profile 里是生效的，
  不是死代码。

## 0.1.3

给模型的说明**只剩一处来源**（判定层的回包契约没动，`/op` 行为没动）。

- **提示段搬进 server 的 `initialize.instructions`**：原来同一段规则有三份副本（插件的
  `tool:operator` 系统提示段、MCP 工具描述、设计文档），改一处就得记得同步另两处。
  现在它是 `operator_agent/mcp_server.py` 的 `INSTRUCTIONS`，由宿主
  `dsh-mcp-client` 的 `registerServerContext` 渲染成 `mcp:operator` 段（order 取
  `MCP_SERVERS`、`interpolate:false`、懒取），**任何 MCP 客户端**都吃得到，不限于 DSH。
  插件随之只剩 `/op` 一件事，`inject` 从 `["commands", "systemPrompt"]` 收成
  `["commands"]`（少一个启动依赖）。
- **端到端守住了「说明真的过线」**：新增一条测试，用宿主自己依赖的那个
  `@modelcontextprotocol/client` 起真 stdio 连接，断言 `getInstructions()` 里含
  `eligibility` / `hold_for_measurement` 且小于宿主 `maxInstructionBytes`（32 KiB，
  超了是**拒绝连接**而不是截断）。找不到 python 就跳过并说明原因。
- 指令文本顺带对非 DSH 客户端友好：说明里点明「DSH 里这些工具显示为
  `mcp__operator__*`」，其它客户端看到的是 `operator_*`。

## 0.1.2

`/op` 的可用性与安全性收口 + 两条防失配守卫（判定层的回包契约没动）。

- **相对路径按会话工作区解析**（`ctx.workingDirectory.get(agent.session)`）。原来相对
  `run_dir` 是按**宿主进程的 cwd** 解析的（GUI 进程多半在 `/`），于是「run 在但路径不对」
  被报成「run-status.json 不存在」，看着像 run 丢了。命令的 invocation 里本来就有
  `agent`（`{commandId, agent, rawInput, attachments, signal}`），我们只接了后两个。
  `~/x` 展开到 home；拿不到 `workingDirectory` 时原样传下去（不因为一个可选依赖把命令
  变成不可用）；输出回显**实际读取的目录**。
- **含空格的路径不再被切碎**：`parseInput` 原来按空白切开再拼，`/op status /a/my runs/x`
  直接散架。现在 `rest` 是原样剩余整段，成对引号会被去掉。
- **`/op` 的子进程环境按宿主同一套规则清洗**（`scrubEnv`：名字含
  `KEY`/`PASSWORD`/`SECRET`/`TOKEN` 或带 `DSH_` 前缀的一律不给）。`command` 是可配置的，
  原来等于把宿主密钥交给一个可替换的二进制；显式 `config.env` 在清洗**之后**合并，
  所以真要传仍传得进去。
- **配置校验**（`normalizeConfig`）：`comand:` 拼错原来会让 `/op` **静默**换成默认二进制，
  `timeoutMs: "30s"` 会静默变回 60000。现在未知键/类型不对都在宿主日志里 warn 一次
  （`timeoutMS` 这种大小写错误会给「正确写法是 timeoutMs」的提示）。
- 两条防失配守卫：真宿主测试里用**宿主自己的** `evaluatePluginCompatibility` + 装在机器上的
  版本核 `engines.dsh`（失配**不会**被 `dsh plugin` 拦住，而是在 boot 时把这个 bundle 跳过并
  在 stderr 打 `dsh: skipping profile bundle …`，见 0.1.4 的更正）；Python 侧钉住 patch 行里非官方
  的 `name:` 必须等于包名（写错是「装上了但 boot 不起来」）。两条都用变异验证过会红。
- 日志去重机制合并成一处（`said`），同类只记一次；配置告警与运行时失败各自成组。

## 0.1.1

对着 DSH `0.2.1-rc.2` 的源码逐条核对后的修补（判定层的回包契约没动）。

- **`toolCallTimeoutMs` 600 s → 3600 s**：真机一次完整判定实测 866.8 s
  （评估文档 §9.8），600 s 会在判定完之前先被 MCP 层掐掉；`repair` 默认 2 轮约 30 min。
  超时不是优雅退出（server 同步逐行读，会算完再写一个没人认领的响应），所以宁可给足。
- **`/op status` 不再把终态显示成「在跑」**：Python 侧终态给的 `process_alive` 是 `null`
  （不是 `false`），按死活判会把一个 `done` 的 run 显示成「进程 在跑」。现在按相位判，
  四态各有各的文案，未知相位不猜（`进程状态未知`）。
- **`ok:false` 的回包不再伪装成成功**：`/op capabilities|status` 现在回 `kind:"error"`
  并只打一行原因，不再让 `capabilities` 打出一排「?」。
- **`engines.dsh` 由精确钉死改为 `^0.2.1-rc.2`**：原来的写法只有 `0.2.1-rc.2` 判通过，
  升一个 rc（或 0.2.1/0.2.2）都要人工 `allow-version --accept-risk`。
- 测试 8 条 → 15 条：新增真 CLI 输出 fixture（`test/fixtures/`）、四态文案、`ok:false`、
  超时分支（`err.killed`）、`config.env` 合并。Python 侧同步加两条跨边界守卫
  （壳读的字段仍然存在、真机耗时是超时的下界）。
- 修 fixture 暴露的一处测试断言错误：真 CLI 的 JSON 是 `sort_keys=True`，
  `backends` 顺序是 `local / mock / ssh`。

### 0.1.1（续）：代码卫生与事实修正

- **`/op` 的取消真的生效**：`handle` 收到了 `signal` 却丢掉，`execFile` 支持它。
  现在接上（`runCli(..., signal)`），并把取消排在超时**前面**——abort 也会让 `err.killed`
  为 true，先判 `AbortError` 才不会把「人取消了」读成「超时」。测试：18 条，含
  「真的把子进程收掉」（50 ms 内返回，实测 51 ms）。
- 命令补 `definitionId: "dsh-operator-agent"`（UI 侧跨重启配对的稳定身份）。
- **新增真宿主契约测试**（`test/host-contract.test.mjs`，4 条）：用机器上装着的 DSH 自己的
  `@deepseek-ai/cordis` + `@deepseek-ai/dsh-commands` 起真服务，把插件注册进去、真执行一次
  命令，验「服务侧看到的 name/definitionId/hint/段顺序」「handler 的返回值过宿主的
  `normalizeResult`」「取消由宿主挡下（真 `AbortError`）」「error 文案非空」。
  找不到 DSH 安装就跳过（`DSH_APP_ROOT` 可指定），所以不依赖 Python、也不假装通过。
  替身 ctx 只会照单全收，这一层才验得出契约漂移。合计 22 条。
- 删掉两处**死码/误导**：`ctx.get("systemPrompt")` 兜底分支（`inject` 是必需语义，
  缺了 fiber 根本不启动，那段永远不会执行）、以及 `apply` 返回的 `registrations` 数组
  （cordis 不看 apply 返回值；生命周期本来就归它，注册的 effect 挂在调用方 ctx 上）。
- **文档事实修正**（对着 DSH `0.2.1-rc.2` 源码核过）：
  - 「工具清单在 server 启动时固定…这是宿主的行为」**是错的**。宿主收
    `notifications/tools/list_changed` 就重新同步（`listChanged.tools.onChanged`）；
    真正的原因是这个 server 的工具表在进程里是静态的 ⇒ 改它要重启**进程**。
    同时写明重连**有上限**（500 ms→30 s 退避、10 次，耗尽后工具整体注销）。
  - 环境清洗的准确边界：`/KEY|PASSWORD|SECRET|TOKEN/i` **外加所有 `DSH_*`**；并点明
    `/op` 那条路用的是宿主完整环境，两条子进程路径的 env 策略本就不同。
  - 补 `desktop` profile 的安装前置条件（DSH Desktop 拥有它，CLI 要求先完全退出；
    更顺的是 GUI 插件页 / `plugin_manager` 工具）。
  - 设计文档 §9.1 的两处过期描述（「只有 YAML 与文档，没有 JS」「License 未定 /
    `UNLICENSED`」）、`mcp_server.py` docstring 的「三个动作/三个工具」（实际六个）。

### 0.1.1（续）：宿主里的「脸」、日志、卸载路径

对着 DSH `0.2.1-rc.2` 的 `readPluginMeta` / `iconOf` / `dictionariesOf` 源码补的：

- **`exports` 补 `"./package.json"` 与 `"./locale/*.json"`**。这是真缺口：宿主拿裸包名走
  **真模块解析器**读 `<包名>/package.json`，我们原来只导出 `"."` ⇒ 抛
  `ERR_PACKAGE_PATH_NOT_EXPORTED`、被吞成 `undefined` ⇒ 插件页标题**静默退化**成裸包名
  `dsh-operator-agent`，而且 `manifest.icon` 这条图标路径也一起断了。
  （bundle/patch 的解析走磁盘路径，不受影响——所以这只是「脸」，不是装不上。）
- 新增 `icon.svg`（36×36，与官方同规格）、`locale/en.json`、`locale/zh.json`
  （`meta.title` / `meta.description`；`en.json` 是宿主枚举语言的入口），`files` 与
  `repository` 一并补齐。
- **失败在宿主日志里留痕**：`/op` 的失败原来只在命令输出里可见，`ctx.logger` 一次没用。
  现在「命令不存在」记 error、超时/非 JSON 记 warn，且**同类只记一次**（`reported` 随插件
  实例生灭）——取消不记，那是人的正常操作。
- README 补「2.3 卸载 / 禁用」：GUI 插件页 / CLI / 纯手工三条路，并点明 CLI 那条是**透传
  给 pnpm** 的（`add` / `remove` 都会顺带同步 `dsh.profile.bundles` —— 见 0.1.4 的更正）。
- 守卫：`test/host-contract.test.mjs` 用**真 `readPluginMeta`** 经 `node_modules` 符号链接
  读一遍元数据（去掉任一条 exports 都会红，已用变异验证）；`tests/hygiene/test_packaging.py`
  新增 `TestTheDshPluginFace` 把宿主的 locale/icon 规则镜像一份（不需要装 DSH）。
  合计 JS 26 条 / Python 侧 64 条通过。

## 0.1.0

首个可安装版本。

- 六个工具：`operator_capabilities` / `operator_prepare` / `operator_verify` /
  `operator_repair` / `operator_run` / `operator_status`。
- 输入按 seed 物化（`numpy-seed-v1`）+ 双向 digest 核对，不一致自动退回传字节
  （`input_seed_fallback` 留痕）。实测真机一次判定从 572 s 降到 16.5 s。
- `operator_repair`：判 → 处方 → 内层模型修 → 再判。6 类真实缺陷里 5 类一轮改对。
- `operator_run`：独立进程跑本仓 `Conductor`，四态查询（含 `lost`），语料/日志/产物
  全部收在 run 目录内。
- 资源预检：注释与 docstring 里的 `BLOCK_*` 不再被当成配置（真机上曾把正确的修复再拒一次）。
- Python 侧首次提供 `pyproject.toml`；`protocol_identity()` 改为包相对路径，
  源码树与 site-packages 两种布局都成立。
- 宿主插件（`index.mjs`）：斜杠命令 `/op capabilities|status|help` + 一段
  `tool:operator` 系统提示段（说明 `mcp__operator__*` 何时用、`route` 与 `eligibility`
  必须一起读）。命令走 `operator-agent` CLI，**不复制判定逻辑**；8 条 Node 测试。
