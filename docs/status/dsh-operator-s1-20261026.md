# 算子开发插件 S1：每轮候选与判定独立留存（2026-10-26）

> **2026-12-08 提示**：本文按**当时**的形态写，文中引用的 `operator_agent/app/conductor.py`、`operator_agent/generate/` 下的模块等
> 路径已随旧内层循环退役**物理删除**（这是第二批的事，见[退役记录](../architecture/legacy-loop-retirement-20261208.md)）。
> 本文作为**历史记录**保留，不按新形态改写。

> 状态：**已完成**。冻结后的完整回归、Golden、DSH 宿主契约及独立留存复现均通过。
> 范围：对应[封版计划 S1](../design/dsh-operator-completion-plan-20261026.md#4-s1每轮候选与判定独立留存)。未启动 S2–S6，未调用真实模型、SSH 或 GPU。

## 1. 已实现的行为

工具契约由 **5 升为 6**。编译、数值与性能的判据、预算和默认生成策略保持；新增的是证据留存与引用。

### verify

- 每次调用先独占预留 `verify-N/`。按现存最大编号递增，旧 JSON/log、缺号及中断目录都计入编号，不再以文件数量推算下一个编号。
- 保存实际提交给验证器的 `candidate.py`，包含 Unicode、UTF-8 和 CRLF；CLI/MCP 的 `code_file` 读取不再先做换行归一化。
- `result.json` 保存完整逐级 message、error_log 和未投影 metrics；模型回包继续使用小摘要，并提供 `evidence`、`source` 和完整 `source_hash`。
- 每轮独立保存 `report.md` 与 `execution.log`；已有顶层 `report.md` 保持原样，不改写旧回执指向的内容。
- 保留顶层 `verify-N.json` / `verify-N.log` 兼容入口，新增轮次不覆盖旧文件。

### repair

- 保存调用时的原始源码、最终源码、未裁剪处方、完整诊断与候选记录。
- 每次实际验证通过回调保存到独立 `step-N/`，绑定该步源码、完整结果、报告和日志。
- 对话回包继续压缩大段上下文，完整事实从 `evidence` 读取；旧 `repair-N.json/log/py` 继续生成。
- 没有新验证的原样/同 AST 修复，不补造新一轮验证证据。

### bench

- 保存全部请求候选的源码及完整哈希，包括因 deadline 未测到的候选。
- 已测臂保存原始 L3 事实与日志；未测臂不补造结果，保留 `requested/measured/partial`。
- 名称只作为标签，落盘按内部序号命名，不能通过候选名形成路径穿越。
- 仍为 `grade=exploration`；公共回包不增加通过、资格或裁决字段。

### 自主运行

- 保留既有当前候选工作文件和最终 ArtifactStore。
- 每轮另生成唯一事件 ID，经 `RunLayout` 的 candidate/oracle/report_writer 各自写入源码、完整判定、报告与文件哈希回执；相同轮号在重开/续跑后也不覆盖旧事件。
- 执行门拒绝的源码仍然只留哈希，不把拒绝源码落进历史目录。没有 `run_root` 的调用不隐式建立布局。
- 自主运行继续使用既有整段日志；本次没有新增逐轮 stdout 捕获或改变日志轮转策略。

## 2. 留存与兼容性边界

`complete.json` 只表示文件留存完成，不能作为正确性、性能、独立确认或入库凭据。各文件以独占创建方式写入并 fsync，文件默认 `0400`；完整回执最后写入。后端异常、写盘失败或进程中断留下的预留目录不复用，也不生成完整回执。

唯一创建入口仍位于 `run_layout.py`，没有在其他模块打开 chmod 写窗。自主运行按既有角色入口写入受保护目录；HITL 在自己预留的普通证据目录创建文件，不取得受保护目录的写权限。文件模式与哈希不构成同 UID 敌意代码隔离。

`result.json` 绑定完整源码 SHA256、冻结契约、请求的停止级别、可得的完整环境/测量事实及实现清单。HITL 留存执行前/后的磁盘实现身份，并显式标注是否稳定；这不伪称证明了 Python 已加载模块的字节。非有限诊断值使用显式 JSON 标记保存，不改写为 0。

既有协议清单由 **57 增为 61 个文件**，增加证据模块、HITL 入口、报告和布局写入口。旧实验会按原有漂移规则被识别为历史版本；没有修改 S0 快照、历史报告或解除旧执行计划的限制。

## 3. 代码与守卫

| 部分 | 实现 | 验证重点 |
|---|---|---|
| 目录预留、完整事实与回执 | [tool_evidence.py](../../operator_agent/decide/tool_evidence.py) | 缺号、中断、并发预留、写盘失败、完整指标与文件哈希 |
| HITL 三条入口 | [hitl_tools.py](../../operator_agent/app/hitl_tools.py) | 独立源码/报告、兼容文件、摘要与完整证据分离 |
| 修复中的逐次验证 | [repair_loop.py](../../operator_agent/generate/repair_loop.py) | 初始/修后源码与各轮真实判定相互对应 |
| 受控写入与自主运行 | [run_layout.py](../../operator_agent/core/run_layout.py)、[conductor.py](../../operator_agent/app/conductor.py) | 角色权限、唯一事件、被拒源码不落盘 |
| 文件入口与协议 | [cli.py](../../operator_agent/app/cli.py)、[mcp_server.py](../../operator_agent/app/mcp_server.py)、[run_contract.py](../../operator_agent/core/run_contract.py) | CRLF 原样读取、协议清单及旧数据漂移检查 |

新增 [test_tool_evidence.py](../../tests/unit/test_tool_evidence.py) 的 **17 项**用例覆盖上述核心边界，其中包括：两个生产子进程退出后由独立消费者恢复两轮源码和报告；错误候选、仅 L1 和无效测量不被留存过程提升；磁盘错误不损坏历史；并发预留不冲突；未测臂不补造结果；被执行门拒绝的源码仍只留哈希。

已更新既有 RunLayout 生产接线测试，明确允许 S1 的候选、测量和报告历史，同时继续禁止其他角色目录产生未声明写入。协议清单测试检查新增文件及 61 文件总数，不放宽漂移验证。

## 4. 验证记录

- 专项回归：**210 项通过**；补充并修正协议清单后，协议/跨进程/工作负载/新证据专项 **115 项通过**。
- DSH 插件及真实宿主契约：**53 项通过**。
- Golden：**4 PASS / 0 REVIEW / 0 FAIL / 0 SKIP**，未更新 registry、基线或容忍范围；这仍是本地 CPU/mock 回归，不是 GPU 性能成绩。
- 第一轮全量在实现收尾期间运行，结果为 5358 通过、3 失败、1 跳过：一项旧文件数断言，两项跨进程源码漂移。文件数断言已按新增协议更新，跨进程检查在代码冻结后重跑通过；该轮不含后来补充的两项测试，不作为最终验收。
- **最终全量回归：5363 通过、1 跳过、2 项非有限值测试 RuntimeWarning，299.22 秒**。359 个被冻结的实现、插件和测试文件在验证结束后哈希一致；没有修改基线、阈值或跳过失败用例。
- S0 原始包：11 个归档、2085 个文件的历史完整性核验通过；没有要求 S1 运行时伪装成 S0。
- 文档本地链接、代码块及 `git diff --check` 检查通过。

## 5. 本地复现与持久材料

材料保存在 [output/plugin_completion/20261026-s1/](../../output/plugin_completion/20261026-s1/)，该目录被 Git 忽略，应随交付另行备份。

- `implementation-and-tests.tar.gz` / `source-manifest.json`：最终全量开始前固定的 **359 个实现、插件、打包及测试文件**，用于检查验证期间漂移。
- `pytest-full.log`：冻结后的完整回归日志。
- `validation-summary.json`：最终检查结果、源码身份与产物哈希。
- `reproduction.json` / `independent-rounds/`：两个本地 CPU 正确性回合。第一轮 L1/L2 通过，第二轮 L1 通过、L2 失败；第一轮全部文件哈希保持不变，两份源码和报告可分别恢复。

复现仅使用 MockGPU 的本地 CPU 路径、停在 L2，没有模型请求、SSH、GPU 或原生性能测量。回执和源码哈希已逐项核对；不能将其作为 H20 效果或 S4 真实入口验收。

## 6. 后续

S1 计划的留存实现、兼容性与四项验收均已完成，下一工作包为 S2 任务取消与中断。其授权和执行范围仍由后续指令决定。

本次不增加取消、预检修订、Pipeline 默认切换、三组效果对照或新宿主适配。S2–S6 与 Q1 暂停决定保持原状态。S0 可继续使用其只读验证器核验历史包，但当前运行时已进入 S1，不能要求它仍匹配 S0 的运行时身份。
