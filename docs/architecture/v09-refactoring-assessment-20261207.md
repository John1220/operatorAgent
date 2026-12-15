# v0.9 代码结构评估与重构交接单

> **2026-12-08 提示**：本文按**当时**的形态写，文中引用的 `operator_agent/app/conductor.py`、`operator_agent/generate/` 下的模块等
> 路径已随旧内层循环退役**物理删除**（这是第二批的事，见[退役记录](legacy-loop-retirement-20261208.md)）。
> 本文作为**历史记录**保留，不按新形态改写。

核对日期 2026-12-07。代码基线 `codex/v0.9-task-declaration@6bdf1b8`（工作树干净）。本文只做评估与交接，**没有改动任何代码**。

**一句话结论**：分层本身是刻意设计并有守卫的，问题不在“层放错了”，而在两代编排逻辑并存——`conductor.py`（4,066 行）加 `generate/`（约 9,700 行）的旧版自主循环，与 `hitl_tools.py` / `host_workflow.py` / `framework/`（约 2,100 行）的 DSH 宿主路径同时活着，默认仍是旧版，两者共用 `verifier` / `budget` / `kernel_db`。因此最大的重构问题不是某个类太大，而是**旧循环的去留**与**S5 supervised 模式是否仍是产品模式**这两个决策还没做。在这两个决策之前，只应做第 1–3 步。

## 〇　这份文档怎么用

- 按第 1 → 5 步执行。第 4 步是**产品决策**，执行者不要自行决定；做完前三步就停下来等结论。
- 每一步给了「验收」。守卫当前是红的（见 §二.1），所以每一步的验收都从“`tests/hygiene` 不比基线更红”开始。
- 证据等级：**【实测】** 跑过命令或读过对应行；**【深读】** 来自分模块深读报告，只复核了其中与死代码、依赖方向相关的结论，执行前请自行复核。
- §七 的硬约束对每一步都适用，尤其是 `protocol_identity()` 的 78 文件清单。

## 一　现状数据（为什么要动）

| 事实 | 数值 | 证据 |
|---|---|---|
| `operator_agent/` 规模 | 144 个模块、58,026 行 | 【实测】 |
| 超过 1000 行的文件 | 9 个，共 18,828 行（占 32%） | 【实测】 |
| 最大类 | `Conductor` 3,677 行 / 53 方法；`Verifier` 2,846 行 / 约 40 方法；`SSHExecutor` 1,351 行 / 46 方法 | 【实测】 |
| 最长函数 | `Conductor._run_round` 824 行；`Verifier._verify_single_set` 434 行；`Verifier._verify_performance` 427 行 | 【实测】 |
| 导入任一子模块即加载 | 70 / 144 个包内模块，约 100–200 ms | 【实测】 |
| 测试重心 | 单元 + 验收 316 个测试文件：91 个导入 `conductor` / `generate`，57 个构造 `Conductor(`，直接导入宿主路径模块的 14 个 | 【实测】 |
| 默认工作流 | `host_workflow.DEFAULT_WORKFLOW = 'legacy'` | 【读码】 |
| 产品里 `Conductor` 的唯一构造点 | `autonomous.py:111`，`use_coder_pipeline=False`，`operator_run` 的 `max_rounds` 默认 1 | 【实测】 |

## 二　第 1 步：先修守卫与缺陷

这些缺陷让守卫不可信或让现网行为出错，且都便宜。

### 1. 目录预算红：`operator_agent/framework` 5 > 4

- 位置：[test_repo_layout.py:69](../../tests/hygiene/test_repo_layout.py#L69)
- 现状【实测】：`tests/hygiene` 结果 1 failed / 100 passed。`6bdf1b8` 新增了 `operator_agent/framework/remote.py`，预算没跟。
- 改法：守卫的提示是“分组，而不是把预算调大”。`framework/adapters` 也是 4/4 满；`remote.py`（197 行，SSH 侧框架测量入口）要么并入现有模块，要么另开子包，要么按守卫注释里 `decide` 那次的先例抬预算并写明理由。抬预算前先看 `remote.py` 能不能并进 `model_forward.py`。
- 验收：`tests/hygiene` 全绿。

### 2. 向上依赖棘轮的两个盲区

- 位置：[test_repo_layout.py:195-204](../../tests/hygiene/test_repo_layout.py#L195)（下标）、[:188](../../tests/hygiene/test_repo_layout.py#L188)（扫描范围）
- 现状【实测】：
  - 绝对形式 `from operator_agent.app.X import y` 取了 `parts[2]`（模块名），应取 `parts[1]`（层名）。`ast.Import` 分支同样错。后果：`framework/from_run.py:565-566` 指向 `app` 的两条依赖守卫看不见（实测 `_upward_imports()` 恰好返回表内 23 行）。
  - 扫描用 `(ROOT/'operator_agent'/layer).glob('*.py')`，四个子包对它不可见：`execute/fake_backend`、`execute/profiling`、`execute/sandbox`、`framework/adapters`。
- **顺序陷阱**：下标一改对，`framework/from_run.py -> app` 就会变成“新增向上依赖”，`test_upward_imports_do_not_grow` 立刻红。所以这一项要么与 §四.3（把 `main()` 搬出 `from_run.py`）同一个提交做，要么先在 `UPWARD_IMPORTS` 里登记这一行并写明理由。推荐前者。
- 验收：修好后 `_upward_imports()` 的结果与 `UPWARD_IMPORTS` 表一致（`test_the_ratchet_table_has_no_stale_rows` 也绿）；在 `framework/adapters/` 里临时放一条向上导入能变红。

### 3. 插件侧账本词表缺 `framework_accept`

- 位置：[journal.mjs:26](../../integrations/dsh-operator/journal.mjs#L26)（`OPERATIONS` 只有 verify / bench / profile / repair）；Python 侧 [task_journal.py:104](../../operator_agent/core/task_journal.py#L104) 有五个。
- 现状【读码】：[framework_accept.py:292-312](../../operator_agent/app/framework_accept.py#L292) 会往任务账本写 `operation='framework_accept'` 的 `job_queued` / `job_started` / `job_finished`；`journal.mjs:71-72` 遇到不在词表里的 operation 抛 `journal_bad_job`，`host-model-budget.mjs:82-85` 把它包成“任务账本不可用”。按代码路径，一次框架验收入账后，插件就读不了该 run 的账本。**没有在真实 DSH 宿主上复现。**
- 改法：`journal.mjs` 补 `'framework_accept'`；在 `tests/hygiene/test_manifest.py` 加一条守卫，解析 `journal.mjs` 里的 `OPERATIONS` 字面量并与 `core.task_journal.OPERATIONS` 比对（照 `test_manifest.py:164-211` 那条“不允许手抄第二份清单”的写法）。
- 验收：新守卫绿；`cd integrations/dsh-operator && node --test test/*.test.mjs` 绿。

### 4. `operator_run` 的 schema 里 `"precision"` 键重复

- 位置：[mcp_server.py:431](../../operator_agent/app/mcp_server.py#L431) 与 [:435](../../operator_agent/app/mcp_server.py#L435)
- 现状【读码】：后者覆盖前者，丢掉 description，并把枚举从 `SUPPORTED_PRECISIONS` 收窄成 `["fp32", "fp16"]`。
- 改法：删掉重复的那一行。注意这会改 `schema_hash`：需要重新生成 `manifest.json`（`--emit-manifest`，见 `mcp_server.py:1031-1046`）并按 `hitl_tools.py:71-72` 的规则升 `TOOL_VERSION`。
- 验收：`tests/hygiene/test_manifest.py` 绿。

### 5.（可选）给 `TOOL_VERSION` 加守卫

- 现状【深读】：`manifest.json` 由 `--emit-manifest` 生成并被测试钉住，但 `TOOL_VERSION`（`hitl_tools.py:100`）是手工改的，`tools_hash` 没有任何消费方；测试只把它钉在字面量 23。
- 改法：记录 `tools_hash` 与 `TOOL_VERSION` 的配对，schema 变了而版本号没升即红。具体形态需要设计，不阻塞前四项。

## 三　第 2 步：封存与死代码

这些代码没有产品调用方，却随包分发或留在主路径上。

| 项 | 位置 | 依据 | 建议 |
|---|---|---|---|
| 逐候选容器沙箱 + 一次性 H20 研究 | `operator_agent/execute/sandbox/`（1,235 行）、`remote_scripts/sandbox_launch.py`（859）、`sandbox_entry.py`（436）、`remote_scripts/matmul4096/`（1,105） | 【实测】零导入方；`OPERATOR_AGENT_SANDBOX` 只在沙箱自己内部读；`pyproject.toml` 的 `include = ["operator_agent*", "remote_scripts*"]` 会把它们打进 wheel。路线图 `operator-development-product-roadmap.md:358` 写明已封存【深读】 | 四者是一个整体，一起从发行包移出（放 `benchmarks/` 下或删除）。先确认 `docs/archive/2026-12-05-lost-work/tests-unit-sandbox/` 的停放测试是否还要复跑 |
| 沙箱文档漂移 | `docs/design/candidate-sandbox.md:13` | 【深读】仍说部署会调启动器 | 与上一项一起改 |
| `HTTPExecutor` | `execute/remote_executor.py:1950-2059` | 【深读】只在 mode 为 http / auto 时构造（`:2295`），没有产品调用方传这两个值 | 退役；同步 `tests/unit/test_backend_caps.py:93`、`test_backend_resolution.py`、`test_hardware_probe_honesty.py:203-226` |
| `placement.py` 无调用方那一半 | `PartitionKey` `BuildKey` `can_measure_parallel` `plan_leases` `lease_waves` `partition_of` `same_partition` `build_key` | 【深读】`lease_waves` 的 docstring（`placement.py:328`）自己说明 | 保留 `observed_pairing` / `pairing_conflict`（框架层在用）。`placement.py` 不在协议身份清单里，改它零代价 |
| `ENVELOPE_STATUSES` / `ACTION_SOURCES` | `generate/agent_runtime.py:432`、`:438` | 【实测】零引用 | 删 |
| `verified_parent_from` | `app/conductor.py:181-197` | 【实测】只有 `tests/unit/test_verified_parent_retreat.py` 引用；`_execute_inner` 把 `verified_parent` 置 None【深读】 | **需确认**：是删（连测试一起），还是接回 resume 路径（文档声称 resume 会重建已验证父候选） |
| `verifier._ruler` | `decide/verifier.py:315-324` | 【实测】只有 `tests/unit/test_contract_tolerance_freeze.py:88,91` 调用。判定侧读现查表（`verifier.py:1424`、`:1462`）、冻结值只在工具入口做漂移拒判（`hitl_tools.py:1348-1359`）为【深读】 | **需确认**：接进 L2 判定（兑现“判定用冻结值”），或删掉并改测试与 `docs/archive/2026-12-05-lost-work/README.md:18-19` 的“已恢复”记录 |

- 验收：`tests/hygiene` 不比基线更红；`tests/unit` 不比基线更红；`python -m pip wheel . --no-deps -w dist/` 后 wheel 里不再有 `operator_agent/execute/sandbox/`、`remote_scripts/sandbox_*.py`、`remote_scripts/matmul4096/`。

## 四　第 3 步：低风险结构改动

| # | 改动 | 位置 | 影响 | 验收 |
|---|---|---|---|---|
| 1 | `ToolError` `_write_json` `_read_optional_json` `_pid_alive` 抽到叶子模块 | `app/hitl_tools.py:196-233`、`:570-574`、`:2139-2148` | 消掉 3 处向上延迟导入：`execute/task_cancellation.py:106`、`decide/quality_evaluation.py:254`、`framework/from_run.py:566`。`hitl_tools` 被 7 个包内模块当公共工具库导入（`ToolError` 包内外共 18 处）【深读】 | 同步删 `UPWARD_IMPORTS` 里 `execute/task_cancellation.py -> app`、`decide/quality_evaluation.py -> app` 两行（`test_the_ratchet_table_has_no_stale_rows` 要求） |
| 2 | worker 监督从 `exec_guard.py` 抽出 | `execute/exec_guard.py:164-301`（监督）对 `:303-1294`（候选守卫） | 监督只被 `tool_calls.py`、`autonomous.py`、`hitl_tools.py:2230`、`task_cancellation.py:105` 用【深读】。抽出去并让 `_pid_alive` 落在 execute 侧，就消掉唯一的 execute→app 导入 | 同上删棘轮行 |
| 3 | `framework/from_run.py` 的 `main()` 搬到 `app/framework_accept.py` | `framework/from_run.py:547-596`（导入在 `:565-566`） | `framework/` 不再依赖 `app/`。调用方：`tests/unit/v09/test_from_run.py:272`、`tests/unit/v09/test_framework_measurement_fixes.py:102`、`benchmarks/drivers/framework/v09_from_run.py:18`【深读】 | `grep -rn "operator_agent.app" operator_agent/framework` 无结果。与 §二.2 同一个提交 |
| 4 | 包根改懒加载再导出（PEP 562 `__getattr__` + `__all__`） | `operator_agent/__init__.py:20-43` | 任何子模块导入都不再加载 70 个模块；宿主模式进程不再为了 `__version__` 拖进 `conductor` 与 13 个 `generate` 模块（`mcp_server.py:42`、`hitl_tools.py:1804`） | 全部再导出名字照旧可用；`import operator_agent.core.schemas` 只加载个位数包内模块；`tests/hygiene` 绿 |
| 5 | `_harness_controls.py` 挪出 `app/` | `app/_harness_controls.py`（21 行，测试专用开关） | 消掉 `core/kernel_db.py:18` 与 `generate/agent_logger.py:32` 两处指向 `app` 的顶层导入 | 同步删棘轮里 `core/kernel_db.py -> app`、`generate/agent_logger.py -> app` 两行 |
| 6 | `_remote_path` / `_preflight_ssh` 搬到 execute 侧 | `decide/quality_preflight.py:142`、`:214`；`execute/remote_executor.py` 在 `:724`、`:971`、`:1198`、`:1244`、`:1510` 导入 | 让 `quality_*` 真正成为无产品依赖的实验台 | `grep -rn "quality_preflight" operator_agent/execute` 无结果 |
| 7 | 矩阵乘 Triton 模板合一 | `core/kernel_templates.py:39-70` 与 `core/kernel_db.py:104-143` 各一份；`generate/triton_matmul_template.py` 第三份且无产品导入方 | 先读 `tests/unit/test_template_single_source.py` 确认它钉的是什么 | `triton_matmul_template.py` 在协议身份清单里（`run_contract.py:95`），删它必须同批改清单，否则写证据时 `FileNotFoundError` |
| 8 | 合并逐字重复的小助手 | `_locked`（`execute/gpu_lease.py:51-59` 与 `execute/profile_budget.py:35-42` 相同）；`_read` 四处；ssh/scp argv 四处；远端哈希脚本两处【深读】 | 纯清理，收益小 | 放在最后 |

- 目录名额：`app` 12/12、`execute` 20/20、`decide` 36/36 已满，`core` 28/30、`generate` 24/26 还剩两个。新叶子模块只能放 `core`，或先腾位置。§四.5 把 `_harness_controls.py` 挪出 `app` 会给 `app` 腾出一个名额。

## 五　第 4 步：两个产品决策（不要自行决定）

> **2026-12-08：A 已答（退役 S5 supervised 模式，并入旧内层循环退役），B 也已答。**
> 决策记录见 [旧内层循环退役记录](legacy-loop-retirement-20261208.md)：旧内层循环与
> `operator_run` / `operator_repair` / `operator_bench` 一并退役，`legacy` 工作流模式
> 随之退役，**写核回到外层模型（裸写）**。下面 §五.A、§五.B 的内容因此已被执行,
> 保留作决策依据。

### A. S5 supervised 模式是否仍是产品模式

事实：

- `mcp_server._host_mode()` 是“host 启用 **且** S5 未启用”（`mcp_server.py:257-260`）。【读码】
- `_tool_definitions` 里有一整段 supervised 分支，会把工具面收窄成 prepare / verify / capabilities 并改写 verify 的 schema（`mcp_server.py:669-697`）。【读码】
- `_verify_candidate` 在 `OPERATOR_AGENT_S5_DEV_*` 任一环境变量存在时，把整次验证委托给 S5 实验客户端（`hitl_tools.py:1361-1369`）。【读码】
- `autonomous.py:88` 用 `s5_inner_budget`；三个 `s5_*` 模块都在协议身份清单里（`run_contract.py:117-118`）。【实测】
- S5 是 2026-10 的一批对比实验，其完整对比没有做完（`docs/design/s5-gpu-limited-closeout-20261030.md:3`）。【深读】

选项：

1. **仍是产品模式**：把 supervised 分支从 `_tool_definitions` 拆成独立模块，并让 `quality_*` 与 `s5_*` 的依赖登记进棘轮。
2. **退役**：删 `s5_verify_client.py`（113）、`s5_inner_budget.py`（213）、`s5_shared_budget.py`（320），从 `mcp_server.py`、`hitl_tools.py`、`autonomous.py` 和协议身份清单里摘掉。需先确认 `benchmarks/experiments/s5/`（62 个文件）与 `tests/legacy/` 是否还依赖。

### B. 旧版自主循环是否退役

事实：

- 宿主模式下旧工具被拒（`mcp_server.py:263-265`）【深读】；但进程仍导入 `conductor` 与 13 个 `generate` 模块（`mcp_server.py:42` → `__init__.py:42` → `conductor.py:21-82`；前两跳【实测】，13 个模块【深读】）。
- 产品里 `Conductor` 的唯一构造点是 `autonomous.py:111`，写死 `use_coder_pipeline=False`，`operator_run` 的 `max_rounds` 默认 1（`mcp_server.py:440`）。默认产品配置下 `_run_round` 的多轮搜索 / 修复那一半、`coder_pipeline.py`、`planner.py` 都不执行。【实测】
- 测试重心：91 / 316 个测试文件导入 `conductor` / `generate`，57 个构造 `Conductor(`。【实测】
- 默认工作流是 `legacy`；实测翻成 `host` 会挂约 30 个用例 / 9 个文件（`host_workflow.py:17-27`），那次改动在 `git reset --hard` 事故里丢了（`docs/archive/2026-12-05-lost-work/README.md:12`）。【读码】
- 路线图写明 `operator_run`、`operator_repair` 继续按既有契约使用，没有任何地方安排退役（`docs/design/operator-development-product-roadmap.md:135`）。【深读】

选项：

1. **维持现状**：不拆 `Conductor` 内部，只做 §六 里最低风险的抽取。
2. **恢复 `host` 默认**：按 `docs/design/dsh-host-context-workflow.md:70` 做约 30 个用例的迁移。
3. **退役旧循环**：按模块切（`generate/host_context.py`、`generation_spec.py`、`generation_context.py` 是宿主路径在用的，不能整目录删），并规划 91 个测试文件的去向。

## 六　第 5 步：大拆分（决策之后）

以下抽取点全部为【深读】，执行前请逐条复核。

| 模块 | 可先抽出的部分 | 风险 |
|---|---|---|
| `app/hitl_tools.py`（2,484 行，55 个顶层定义） | 声明规范化（236-419）、后端工厂（428-475）、封存与 prepare（577-858）、verify / profile / bench / repair、自主运行管理（2121-2484，与 `autonomous.py` 的文件常量重复） | `hitl_tools.py` 在协议身份清单里，整次拆分要作为一次刻意的改动并同批更新清单 |
| `app/conductor.py`（4,066 行） | 6 个预算方法（610-664，测试零引用）；纯快照函数（3448-3626）；§21 静态方法（767、789、892、1065） | 语料入库簇风险最高：`_save_to_db` 被 16 个测试文件直接调用。另有 `_flush_snapshot` 的 15 参数调用块约 4 处逐字重复（1982、2961、3022、3208）、131 处 `print()`、约 38 处函数内导入（后两项【实测】） |
| `decide/verifier.py`（3,205 行） | 参考实现与基线缓存（3005-3197）、roofline 与峰值（2593-3003）、oracle 读数（1572-1686）；约 40 个方法里 13 个不用实例状态 | L2（733-1570）与 L3（1852-2278）各与 4–5 个实例属性纠缠；L3 收尾写了两遍（2163-2186、2224-2250） |
| `execute/remote_executor.py`（2,478 行，`SSHExecutor` 1,351 行） | NCU 采集（100-137、918-996、998-1159）、部署与环境（1292-1503、1505-1570、1609-1657） | `profile()` 设的 `_profile_deadline` 被传输方法读（754、946）；两行懒部署写法重复 9 次；测试最常打桩的私有属性是 `_deployed`（26 处）、`_ssh_exec_json`（21 处） |

## 七　硬约束（每一步都适用）

1. **`protocol_identity()` 按路径哈希 78 个文件的原始字节**（`core/run_contract.py:71-125`）。它写进每条证据（`decide/tool_evidence.py:57`），并参与探索轮 L1/L2 缓存比对（`decide/verdict_cache.py:121`）。后果：
   - 改动其中任一文件，已有 run 目录里的缓存判定不可回放（只是缓存未命中，不是错误）。
   - 移动或改名必须同批改清单，否则写证据时 `FileNotFoundError`（`run_contract.py:123-126`）。
   - **清单里的**：`conductor.py` `autonomous.py` `hitl_tools.py` `tool_calls.py` `run_layout.py` `verifier.py` `measurement.py` `remote_executor.py` `exec_guard.py` `kernel_db.py` `tolerance.py` `tool_evidence.py` `verdict_cache.py` `triton_matmul_template.py` 三个 `s5_*` 等 78 个。
   - **清单外的**（改位置不改身份）：`framework/*` 全部、`app/host_workflow.py`、`app/framework_accept.py`、`app/mcp_server.py`、`app/_harness_controls.py`、`core/task_journal.py`、`core/task_declaration.py`、`execute/placement.py`、`execute/host_task_budget.py`、`execute/gpu_lease.py`、`execute/profile_budget.py`、`execute/sandbox/*`、`decide/noise_preflight.py`、`decide/quality_*.py`。
2. **`quality_evaluation.evaluator_identity()` 按文件名哈希 10 个文件**（`decide/quality_evaluation.py:54-64`）。移动 `quality_*` 会改已冻结实验记录的评测器身份。【深读】
3. **目录预算**（`tests/hygiene/test_repo_layout.py:46-72`）：`framework` 5/4（红）、`decide` 36/36、`execute` 20/20、`app` 12/12、`benchmarks/drivers` 25/25、`framework/adapters` 4/4、`docs/status` 51/51 已满；`core` 28/30、`generate` 24/26、`tests/unit` 213/220、`docs/design` 55/62。
4. **棘轮**：新增一处向上依赖即红，拆掉一处也要来删 `UPWARD_IMPORTS` 里的行。
5. **包根再导出是公开 API**（`operator_agent/__init__.py:20-43`）；插件宿主契约测试探的是 `import operator_agent`。
6. **远端部署按裸模块名**：`SSHExecutor._remote_files()`（`remote_executor.py:1419-1467`）本地路径带层、远端部署名保持裸名。

## 八　已排除的怀疑（不要重复调查）

- **没有重复判据**：`Verifier` 委托给 `measurement.assess` 与 `eligibility.performance_verdict`，不重新推导；`hitl_tools._judgement_notes` 与 `_conflict` 的规则只存在于那里。【深读】
- **同名不等于重复**：两份 `_serialize_inputs` 不是复制（SSH 发种子规格，HTTP 发内联数据）；`verifier._ruler` 与 `measurement._ruler_reading` 是无关概念；`conductor._validity_of`（`:152`）与 `hitl_tools._validity_of`（`:540`）签名和语义都不同。【实测】
- **真实的模块级导入环只有 1 个**：`core.backend_caps ↔ core.candidates`。`hitl_tools ↔ host_workflow ↔ tool_calls ↔ mcp_server`、`framework_accept ↔ from_run`、`correctness ↔ correctness_boundaries`、`cuda_calibration ↔ cuda_ruler_profile` 都是函数内延迟导入，任意顺序导入都成功。【实测】
- **真实逐字重复很少**：见 §四.8。

## 九　没有验证的部分

- 没有跑 `tests/unit` 全量（约 6 分钟，且会写日志目录）。路线图记录本机有两条沙箱用例红（`ps` 被禁）：`test_task_cancellation`、`test_task_budget_runtime`。
- §二.3 的插件读账本失败是按代码路径推的，没有在真实 DSH 宿主上复现。
- 三个巨型文件（§六）的抽取点来自深读报告，只复核了与死代码、依赖方向相关的结论。
- 【深读】推断未复核：`tests/unit/test_backend_caps.py:48` 仍期望 `MockGPU` 在 CUDA 宿主上声明 `REAL_DEVICE`，而 `execute/mock_gpu.py:143-145` 已不再声明；在有卡的机器上该用例可能红。

## 十　复核命令与基线

```bash
# 守卫（基线：1 failed / 100 passed，红的是 framework 预算）
.venv/bin/python -m pytest tests/hygiene -q

# 日常（约 80 s，需 pytest-xdist）
.venv/bin/python -m pytest -q -m "not slow and not serial" -n 4 --dist loadfile

# 封版前（约 12 min）
.venv/bin/python -m pytest tests/unit tests/acceptance tests/hygiene -q -rfE

# 插件宿主契约
cd integrations/dsh-operator && node --test test/*.test.mjs
```

## 相关文档

- [v0.9 八个模块的实现核对与分阶段开发路线](v09-module-coverage-and-roadmap.md)
- [仓库瘦身：已完成与未完成](../design/repo-slimming-20261031.md)（前一轮分包的四条硬约束）
- [2026-12-05 事故停放 README](../archive/2026-12-05-lost-work/README.md)
- [DSH 宿主上下文工作流](../design/dsh-host-context-workflow.md)
