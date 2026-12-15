# 旧内层循环退役记录（2026-12-08）

决定日期：2026-12-08。执行分支：`codex/v0.9-task-declaration`。
工具契约：`TOOL_VERSION` 24 → **25**。

## 一　决定

**旧内层循环退役,写核回到外层模型(裸写)。**

具体是三件事:

| 对象 | 处置 |
| --- | --- |
| `operator_run`（内层 Conductor 无人值守整段运行） | 从工具面与 CLI 删除 |
| `operator_repair`（内层 Fixer 按处方修） | 从工具面与 CLI 删除 |
| `operator_bench`（探索级批量测量） | 从工具面与 CLI 删除 |
| `legacy` 工作流模式 | 退役:环境变量指着它会**明确报错**,不静默降级 |
| `host_workflow.DEFAULT_WORKFLOW` | `legacy` → **`host`** |

**写核只有一条路**:DSH 外层模型自己写,插件冻结契约、给材料、判定、执行。
`candidate_origin` 的 `inner_fixer` / `inner_coder` 两项**留在词表里但不再由产品产出** ——
收窄词表会让历史回执读不出来。

## 二　为什么

### 2.1 决定的前提:那条无人值守流程没有真实用户

`operator_run` / `operator_repair` / `operator_bench` 三个工具在 MCP 侧只存在于 legacy 工作流模式;
host 模式下它们既不在 `tools/list` 里,实际调用也被 `host_workflow_only` 拒。
它们的唯一生产入口是**独立 CLI 的无人值守流程**(`operator-agent run` / `operator-agent repair`),
而这条流程**没有真实用户**。

这条依据原本写死在代码注释里(`host_workflow.DEFAULT_WORKFLOW` 与
`docs/design/dsh-host-context-workflow.md`):「独立 CLI 与裸跑保留原行为」。
**依据失效,注释必须一起改** —— 否则下一个读者会照着一句已经不成立的理由把旧循环复活。

### 2.2 内层/外层边界早就有人决过

`docs/design/hitl-generation-boundary.md` 开篇:**2026-11-05 用户明确选择由 DSH 外层组装最终上下文
并驱动生成/修复**。该文 §7 另记:2026-10-25 的决定是**停在 (B) 归因格,不搭 Q1 对照实验**,
因此「外层裸写 vs 内层生成」的通过率对照**一条数据都没有**。

于是「要不要保留内层生成器」这个问题的判据存在(§5)、数据不存在。
在没数据时删掉 4047 行的编排器不可逆,而它恰好是**唯一带领域知识注入的生成器**
(§3-1:`GENERATION_SPEC` + `triton_skill`;外层写核是「裸写」)。
本次决定是**先退役这条没有用户的路**,不是替 §5 的 Q1 下结论。

### 2.3 正式路径本来就在 host 上

`integrations/dsh-operator/cordis.patch.yml` 设 `OPERATOR_AGENT_WORKFLOW: host`,
并由 `tests/hygiene/test_manifest.py` 钉住「捆包必须选 host」。
翻源码默认值**不改变产品行为**,只让仓库树与发行版一致。

## 三　这一批做了什么(产品面退役)

1. `operator_agent/app/mcp_server.py`:删三个工具定义与三个分发分支;删 legacy 版 `INSTRUCTIONS`
   (只剩 `HOST_INSTRUCTIONS` 一份说明);`_guard_host_tool` 现在区分「**不存在**」与「这个面不开」——
   退役的工具报 `unknown_tool`,不再报 `host_workflow_only`(那会让宿主以为换个面就有)。
2. `operator_agent/app/hitl_tools.py`:删 `bench` / `repair` / `run_autonomous` 三个实现与
   `_llm_problem` / `_legacy_task_only`(**2536 → 1993 行**)。
3. `operator_agent/app/cli.py`:删 `run` / `repair` 子命令。
4. `operator_agent/app/host_workflow.py`:`DEFAULT_WORKFLOW='host'`;`WORKFLOWS=('host',)`;
   新增 `refuse_retired_workflow()` —— 环境变量还指着 `legacy` 时明确报错
   (照 `refuse_retired_s5()` 的模式:静默降级会让旧启动器把普通验证读成整段运行的结果)。
5. **CLI 的 `prepare` 现在建有界任务**:`legacy` 模式提供过「无界 verify」,退役后
   `operator_verify` 要求目录是一个带预算的 host 任务 —— 否则 CLI 的 `prepare → verify`
   会一律被 `host_task_required` 拒掉。所以 CLI 的 `prepare` 与 MCP 的
   `operator_prepare` 对齐:默认建有界任务,额度可用 `--max-verifications` /
   `--wall-clock-s` 改。**这是退役的直接后果,不是新功能**。
6. `integrations/dsh-operator/manifest.json` 重生成(`legacy_tools` 现为空);`TOOL_VERSION` → 25;
   `tests/hygiene/test_manifest.py` 登记新 `tools_hash` 配对。
7. 守卫改写为退役守卫:工具面无 legacy 三支 / `legacy` 模式报错 / CLI 无 `run`·`repair` /
   清单里没有退役工具名。
8. 测试迁移:直接测已退役能力的用例随能力一起删(不是「跳过」—— `tests/legacy/` 的规矩是
   只减不增);仍有效的用例改为**有界 host 任务**下运行。
9. `operator_agent/app/tool_calls.py`:删掉 `operator_repair` / `operator_bench` 留下的死分支
   (`LONG_TOOLS`、`JOB_OPERATION`、`_REPAIR_CONTEXT` / `repair_context`、修复预算、
   bench 的候选路径)。留着名字会让这一层以为还有两条路可走。
10. **`operator_verify` 的回包只带「预算视图」,不再带整本账本快照。**
    `host_task` 改用 `host_workflow._context_budget()` 投影(与 `operator_context` /
    `operator_resume` 同一个口径):去掉 `records` / `candidates`,补 `records_count` 与
    `records_evidence`(指向 `journal.jsonl`)。
    **为什么**:外层模型是**直接读**这个 JSON 的,而账本每轮长一条 —— 整本塞进回包,
    回包就随轮次线性长大(第一轮就 13.6 KB),越过仓库里已有的「回包要小到模型能读完」
    那条守卫。逐条回执在 `verify-N/`,账本在 `journal.jsonl`,都可按需查。
    工具调用那条路(`tool_calls._finish`)也用同一个投影。
    实验记录需要逐条回执,所以 `_record_experiment_verification` 改成**显式收记录**,
    不再从对外回包里掏。
11. 交付面随包示例与交付冒烟脚本改成 host 路径:
    `integrations/dsh-operator/examples/v07/offline_smoke.py` 与
    `benchmarks/delivery/installed_smoke.py` 现在是 **prepare → verify → status**,
    旧的 `--scenario success|correctness-repair|cancel` 三个变体(测的是内层循环自己
    生成/修复/取消)随内层循环一起退役。
12. host 路径的**契约漂移形态**与旧路径不同:host 任务在 verify 之前会按当前判据重新冻结
    契约并逐项比对,对不上就是 `contract_drift`(旧路径给的是 `judge_tolerance_drift` 回包)。
    两边都拒绝,区别只在错误码与诊断粒度。
    这不是新引入的差异,而是「只剩 host 一条路」之后必须按 host 的口径写用例。

## 四　这一批**没有**做什么(留给第二批)

退役的是**产品面**;旧循环的**代码**还在树上,尚未物理删除:

- `operator_agent/app/conductor.py`(4047 行)、`operator_agent/app/autonomous.py`
- `operator_agent/generate/`:`agent_logger` / `agent_runtime` / `agents` / `bandit` /
  `coder_pipeline` / `fixer` / `optimization_planner` / `planner` / `repair_loop` /
  `selection` / `triton_opt_rules`(11 个)
- `operator_agent/__init__.py` 的包根再导出(`Conductor` / `Router` / `DesignerAgent` /
  `CoderAgent` / `SearchAgent` / `capture_execution` 等)与模块结构说明
- 协议身份清单(`core/run_contract.py`,80 条里 19 条要动)与棘轮表
  (`tests/hygiene/test_repo_layout.py`)
- `core/execution_audit.py` 借用的 `repair_loop._full_l2_passed` 的去处
- `decide/quality_evaluation.py` 对 `fixer` / `repair_loop` 的依赖(研究面;
  `evaluator_identity()` 按**文件名**哈希 10 个文件,动它会改冻结实验身份 —— 要单独决定)
- `benchmarks/` 下 38 个 import `Conductor` 的真机驱动
- 约 60 个引用待删 `generate` 模块的测试文件
- `docs/design/dsh-plugin-implementation.md` 的全面刷新(2026-12-08 已在文首标注哪些段落退役,
  并改写了架构图、工具表、目录布局与入库边界;其余细节仍按退役前形态描述)
- `benchmarks/delivery/installed_smoke.py` 与随包示例已经改成 host 路径,但**还没有对着
  真安装产物跑过一遍**(本机没有干净的 3.12 venv + 解包后的插件包 + DSH Desktop)。
  跑通前它们只能算「按实测回包形状写的」,不算「已验证」。

**必须保留的**(`generate/` 里 host 路径真在用的):`host_context` / `generation_spec` /
`generation_context` / `prompt_manager` / `repair_diagnoser`(含 `repair_scalar_diagnoser`、
`repair_stride_diagnoser`)/ `optimize_diagnoser` / `bounded_repair` / `search_objective` /
`single_candidate_coder`。

**`single_candidate_coder` 不归这次退役管**:它是 `operator_generate_candidate` 那个中间格
(`hitl-generation-boundary.md` §5)的实现,而那个中间格**尚未接线**(host 路径没调用它),
其判据要 Q1 数据。所以它留在树上,等 Q1。

## 五　这次决定承认的代价

### 5.1 外层裸写是唯一的写核路径

**外层裸写是唯一的写核路径。** 外层模型拿不到 `GENERATION_SPEC` 与 `triton_skill` 注入
(`hitl-generation-boundary.md` §3-1),也没有「只生成一个候选」的便宜工具可指
(§4.3 的第二条论据)。这是本次决定的已知代价,不是疏漏。

要补上这个缺口,判据与前置清单见 `hitl-generation-boundary.md` §5 与 §5.1 —— 那一节明确写着
「不是待办承诺」,所以**它没有被自动排上日程**;要收这个数据,得有人认领。

### 5.2 生产语料入库没有产品入口了

`oracle.admit_to_corpus` 与 `core/corpus_admission.publish`(入库的那两道确认门)全仓**只被
`app/conductor.py` 调用** —— 也就是说,只有旧内层循环会往生产语料(`kernel_db`)里写。
那条路退役后,**入库判据还在树上,但没有产品路径会走它**。

这不是判据被改了(容差、反作弊、资格、入库门一个字没动),而是**没有入口**。
host 路径此前就没有这条路径(它从不起 `Conductor`),退役只是让它变成全局事实。

**要不要给 host 路径补一条入库路径,是一个独立的决定** —— 本记录不替它下结论。
在此之前,「本仓的语料库不会因为跑任务而长大」这句话是真的。

### 5.3 随包示例与交付冒烟脚本换了口径

`integrations/dsh-operator/examples/v07/offline_smoke.py` 与
`benchmarks/delivery/installed_smoke.py` 原来测的是「内层循环自己生成、自己修复、自己取消」,
那三个能力都没了,所以它们改成 **prepare → verify → status**。
旧的 `--scenario success|correctness-repair|cancel` 变体随之消失,
`docs/testing/v07-delivery.md` §2 与随包示例的用法说明已同步改写。

## 六　相关文档

- [v0.9 代码结构评估与重构交接单](v09-refactoring-assessment-20261207.md)(§五.B 是本决定所答的那一条)
- [内层 / 外层模型的分工边界](../design/hitl-generation-boundary.md)(§3-1 / §4.3 / §5 / §7)
- [DSH 外层上下文与迭代工作流](../design/dsh-host-context-workflow.md)(用户入口与分工)
- [行业参考架构总图](industry-architecture.md)(搜索与实验调度 → 候选实现生成 这一格的职责划分)

## 七　这一批的验证记录(2026-12-08)

| 验证 | 结果 |
|---|---|
| `python -m pytest tests/unit tests/acceptance tests/hygiene -q -n 4 --dist loadfile` | **6165 passed、3 skipped、0 failed**(退役前同一命令是 6100 passed / **2 failed** —— 那两条是并行负载下才红的顺序相关用例,单独跑两边都绿) |
| `node --test test/*.test.mjs`(插件契约) | **198 pass / 0 fail / 7 skipped**。**必须带 `OPERATOR_AGENT_PYTHON=<带 numpy 的 python>`**:测试挑的 `python3` 能 `import operator_agent`(源码树在路径上)但**装不了 numpy**,server 起不来 → `Connection closed`。这是**环境问题**,不是本次改动带来的 —— 干净的 HEAD 树上同样失败 |
| `python -m operator_agent prepare → verify --backend fake → status` | `verify` 回包 `levels={L1:True,L2:True,L3:False}`、`execution_context.test_only=true`、`gpu_acceptance=false`,回包 **8968 B**;`status` 的 `phase=awaiting_host`、`latest_verification.full_l2_passed=true` |
| `python -m operator_agent.app.mcp_server --emit-manifest` | 重生成后与已提交的 `manifest.json` **逐字节相同**(`tools_hash` 不变 —— 回包形状变了,工具 schema 没变) |

JS 契约测试里原先有一条钉着 **legacy 工具面**(含 `operator_run` / `operator_repair` /
`operator_bench`)的用例 —— 那条契约已经不存在了,已改写成:instructions 在 **host** 模式下
真的过线、退役工具不再出现在工具面里;并**新增**一条:环境还指着 `legacy` 时,
server 拒绝服务那条工具面(明确报错,不静默降级)。

---

## 八　第二批：物理删除旧内层循环（2026-12-08）

第一批退役的是**产品面**（工具面退役、`legacy` 模式报错、外层裸写），代码还在树上。
第二批把那段代码**从树上拿走**，并把协议清单、棘轮表、包导出、基准与测试同步到新的树。

### 8.1　删了什么

**旧内层循环本体（14 个模块）**

| 位置 | 文件 |
|---|---|
| `operator_agent/app/` | `conductor.py`（4047 行）、`autonomous.py` |
| `operator_agent/generate/` | `agent_logger.py`、`agent_runtime.py`、`agents.py`、`bandit.py`、`coder_pipeline.py`、`fixer.py`、`optimization_planner.py`、`planner.py`、`repair_loop.py`、`selection.py`、`triton_opt_rules.py`（11 个） |
| `operator_agent/decide/` | `quality_pairing.py` |

**随它们一起走的还有**：4 个 prompt 模板（`coder_from_plan.md`、`coder_repair.md`、
`fixer_reflexion.md`、`planner_plan.md`）、6 个纯死的基准模块（`demos/demo_agent_runtime.py`、
`demos/demo_spine_local.py`、`demos/smoke_spine_h20.py`、`measurement/measure_candidate_duplicates.py`、
`measurement/measure_prompt_layers.py`、`verify/verify_prescriptive_feedback.py`）、
2 个随实验对象退役的基准（`drivers/evidence_ablation_h20.py`、
`verify/verify_resume_equivalence.py`）、2 张变异表（`mut_specs/agent_action_gate.py`、
`mut_specs/evidence_ablation.py`）、以及 40 个测试文件（其中 `tests/legacy/test_p1.py`
按该目录「只减不增」的规矩随被测批次一起删）。

另有仓库根目录的三个真机脚本（`test_nvidia_matmul.py`、`test_nvidia_layernorm.py`、
`test_nvidia_attention.py`）—— 它们的整条流程是「自然语言 → 意图解析 → Conductor 调度」，
Conductor 没了，脚本也就没有可运行路径，于是随之退役（真机驱动现在都在
`benchmarks/drivers/` 下）。守着它们的「不许凭空造一台假 H20」那一族守卫随被测文件一起删 ——
**那条纪律本身还在**，由同一文件里其余那几族（`mode="ssh"` 是承诺、降级必须是数据、
锁键跟着解析后的后端）继续守着。

合计 **71 个文件**从树上消失。

**判据搬家（不是删除）**

- `core/execution_audit.py` 承接了原 `repair_loop._full_l2_passed` 的三态语义
  （判据住在判据层；core 层不能 import generate 层）。
- `decide/quality_evaluation.py` 去掉了修复臂：`_repair_candidate` → `_verify_candidate`
  （只判不修），`make_plan` / `validate_plan` 的 strategy 收窄为 `'baseline'`。

### 8.2　身份变了（两条哈希口径不同，后果也不同）

| 身份 | 按什么哈希 | 变化 | 后果 |
|---|---|---|---|
| `core/run_contract.protocol_identity()` | **路径** | 80 → **72** 条 | 按路径登记的清单少 8 条。`tests/unit/test_input_seed_spec.py` 改成钉 `len==72`，并新增一条「退役那批不许再出现在身份清单里」 |
| `decide/quality_evaluation.evaluator_identity()` | **文件名** | 少了 3 个文件名（`decide/quality_pairing.py`、`generate/fixer.py`、`generate/repair_loop.py`） | ⚠️ **冻结实验身份已变**：引用旧身份的那些冻结记录**不能**与新记录互换。代码注释里已写明这一点 |

### 8.3　覆盖缺口（点名）

旧内层循环是若干条事实的**唯一生产落点**。它走了，那些格就没人写了 —— 这是本批
最需要写在案上的部分，因为**每一格原来都有守卫**，而守卫现在要么改了形状、要么整族删除。

**产品面（`operator_agent/`）不再有落点的格**

| 格 | 原生产落点 | 现在的状态 |
|---|---|---|
| `artifact.benchmark_data["case_key"]` | `app/conductor.py` | 没有人再发布这一格（`decide/bench_cases.py` 的 `case_key()` 还在，评测侧照用） |
| `metrics["implementation_decision"]` | `app/conductor.py` | 没有人再写。报告按「缺键 ⇒ 不印」处理（`core/report.py` 的 `_implementation_decision_lines`） |
| `metrics["llm_cost"]` | `app/conductor.py` | 没有人再写。读侧（`core/artifact_store.py`）还在，所以它现在只可能读到旧产物里的那一格 |
| `metrics["correctness_verified"]` | `app/conductor.py` 调 `Verifier.verify_l3_only(...)` | 只有 `False` 那一档还会被写（参考未知的路径）；**`True` 那一档没有产品落点** —— `verify_l3_only` 全仓只有两个真机驱动在调 |
| `UnifiedSketch.hot_hints()` | `generate/agents.py` / `generate/coder_pipeline.py` | 方法还在（`core/schemas.py`），**没有生产读者**了 |
| `environment.compare_fingerprints()` | `app/conductor.py` | 没有生产读者（比较「本次 vs 上一次」需要产物库，宿主路径不读产物库） |
| `ArtifactStore.previous_environment()` | `app/conductor.py` | 同上，没有生产读者 |
| `run_contract.load_checkpoint()` | `app/conductor.py` | 产品面没有读者；两个真机驱动还在读它（断点续跑的**判据**没删，**机制**退役了） |
| `provenance.snapshot_via_subprocess()` | `benchmarks/verify/verify_resume_equivalence.py` | 那个驱动退役后没有生产读者了 |
| `decide/eligibility.implementation_decision()` | `app/conductor.py` | 产品面没有调用点；`benchmarks/drivers/workload_decision_h20.py` 还在读它 |
| `OPERATOR_AGENT_LOG_DIR` / `OPERATOR_AGENT_LOG_KEEP` | `generate/agent_logger.py` | **包内已无任何模块读这两个变量** —— 它们原来负责落 `logs/` 目录并只保留最新 N 份。现在留痕落在运行目录（`verify-N.log` / `verify-N/`），保留由宿主决定 |
| `capture_execution` / `get_latest_logs` / `read_log` / `cleanup_old_logs` | `generate/agent_logger.py` | 随该模块删除，包根**不再导出**（`from operator_agent import capture_execution` 抛 `ImportError`） |

**这十二格不是「顺手记一下」**：其中「环境漂移比对」「晋级层的正确性凭据」「产物里的账单」
三格各自对应一条**曾经写在设计里的承诺**。它们现在不成立，且本记录不替它们补 ——
补是独立的一轮工作（见 §5.1 那条「外层裸写是唯一的写核路径」的同类判断）。

> **日志那一格为什么算「缺口」而不是「清理」**：环境变量本身还在、文档里还写着它们、
> 测试 harness 也还在设它们 —— 但**产品面没有消费者了**。留着会让读者以为「日志落点可配」
> 是现行能力。这正是「文档与实现不一致」的那类债，所以要单独点名。

### 8.4　基准缺口

有些基准的**实验对象**就是旧内层循环。对象没了，基准本身就没有意义了 ——
这类基准连同它的守卫与变异表一起删除，而不是留一份测不出东西的读数装置：

| 基准 | 它的对象 | 处置 |
|---|---|---|
| `drivers/evidence_ablation_h20.py`（§21.3 两臂对照） | 「筛过的证据」vs「全量错误日志」注入**修复** prompt 的效果 | 驱动 + `tests/unit/test_evidence_ablation.py` + `mut_specs/evidence_ablation.py` 一起删 |
| `verify/verify_resume_equivalence.py` | `Conductor.execute(resume_from=...)` 的续跑等价性 | 驱动删（`run_contract.load_checkpoint` 留在树上） |
| `demos/demo_agent_runtime.py`、`demos/demo_spine_local.py`、`demos/smoke_spine_h20.py` | 旧内层循环的运行演示 / 冒烟 | 删 |
| `measurement/measure_candidate_duplicates.py` | 旧循环多轮产出的候选重复基率 | 删 |
| `measurement/measure_prompt_layers.py` | 旧循环的两层 prompt 注入 | 删 |
| `verify/verify_prescriptive_feedback.py` | 旧循环的处方反馈 | 删 |
| `mut_specs/agent_action_gate.py` | 靶子 `generate/agent_runtime.py` 与 `app/conductor.py` | 删（靶子已不存在，标定不出行为差异） |
| 仓库根的 `test_nvidia_{matmul,layernorm,attention}.py` | 「自然语言 → 意图解析 → Conductor 调度」 | 删（脚本没有可运行路径了；真机驱动都在 `benchmarks/drivers/` 下） |

另外，**12 个真机驱动降级成库形态**：判据层的纯函数（计划、审计、读数口径）保留 ——
它们被库形态的测试直接调用；执行段退役（见 §8.5）。

### 8.5　真机驱动缺口

**这 12 个驱动的执行段没有替代实现。**

`workload_codegen_h20` / `workload_search_h20` / `workload_llm_search_h20` /
`durable_profile_h20` / `correctness_profiles_h20` / `harness_pass_rate` /
`agent_action_h20` / `llm_e2e_h20` / `template_e2e_h20` / `template_exhaustion_h20` /
`reference_profile_h20` / `workload_decision_h20` —— 它们原先由 `Conductor.execute()`
跑「生成候选 → 多轮搜索/修复 → 三级验证 → 落产物」。那条主循环**没有**替代实现：
宿主路径（`operator_agent/app/host_workflow.py` + `hitl_tools.prepare/verify`）是
产品面的替代，但它不是这些驱动能直接复用的编排层（驱动各有自己的冻结计划、授权哈希、
准备账与 claim 语义）。

处置方式是**显式报错**，不是静默换一条路：

```
benchmarks/_retired.py :: LegacyInnerLoopRetired
```

一个真机 harness 在无人察觉的情况下换了实验对象，比当场停下更坏 —— 读数还在，
但它测的不再是原来那个东西。所以 `python benchmarks/drivers/<某个>.py` 现在会**当场
停下并说清为什么**；驱动的前半段（计划冻结、授权哈希、准备、claim、清理、留痕）
仍然活着、仍然有守卫。

### 8.6　包导出与棘轮表

- `operator_agent/__init__.py` 去掉了三组再导出：`Conductor` / `Router`（4 个）、
  `generate/agent_logger` 的 4 名、`generate/agents` 的 3 名。`RouteType` 枚举**保留**
  （包根导出 = 公开 API），但 docstring 注明它唯一的生产者 `Router` 已退役、**现在没有
  生产者**。`tests/unit/test_package_imports.py` 新增退役守卫：`getattr(operator_agent,
  'Conductor')` 必须抛 `AttributeError`。
- `tests/hygiene/test_repo_layout.py`：
  - **目录预算按实际数下调**（棘轮只往下走）：`operator_agent/generate` 26 → 12、
    `operator_agent/app` 12 → 9、`operator_agent/core` 30 → 29、
    `operator_agent/decide` 36 → 35、`operator_agent` 4 → 2、`tests/unit` 220 → 179、
    `tests/acceptance` 60 → 5、`tests/hygiene` 10 → 6、`tests` 6 → 4、
    `benchmarks/drivers` 25 → 24、`benchmarks` 10 → 7、`docs/design` 62 → 55、
    `docs/research` 75 → 72、`docs/phase1` 8 → 5；并**新增**两行
    （`tests/legacy` = 1、`docs/architecture` = 8 —— 这两个目录此前没有预算，
    等于「文档可以随便长」是默认状态）。每一行旁边写清了「为什么是这个数」。
  - `UPWARD_IMPORTS` 删掉 2 条陈旧行（`core/execution_audit.py -> generate`、
    `decide/quality_pairing.py -> execute`）。这张表**不许有陈旧行** —— 留着等于给一份
    越来越假的历史表。

### 8.7　验证记录（2026-12-08，第二批）

| 验证 | 结果 |
|---|---|
| `python -m pytest tests/unit tests/acceptance tests/hygiene -q -n 4 --dist loadfile` | **4800 passed / 2 skipped / 0 failed**（第一批收尾时是 6165 passed；差值来自 40 个测试文件随旧内层循环退役而删除，以及若干用例被剪成库形态。4800 里含 §8.9 新增的 20 条退役守卫） |
| `python -m pytest tests/hygiene -q` | 124 passed（棘轮表 / 协议清单 / 退役守卫；104 → 124 是 §8.9 新增的 20 条） |
| `python -m pytest tests/unit/test_input_seed_spec.py -q` | 19 passed（协议身份 72 条 + 退役名单不得复现） |
| `python -m pytest tests/unit/test_corpus_commit.py -q` | 63 passed（入库判据链：`Conductor._save_to_db` 那一段搬进测试当本地 harness，判据一条不少） |
| `node --test test/*.test.mjs`（插件契约） | **198 pass / 0 fail / 7 skipped**。**必须带 `OPERATOR_AGENT_PYTHON=<带 numpy 的 python>`**（本仓那个 `.venv` 里的解释器 —— 仓内不许写绝对家目录路径，扫描守卫会拦），否则 MCP server 起不来 → `Connection closed`。那是**环境问题**，干净的 HEAD 树上同样失败 —— 见 §七 的注 |

**仍未验证的**：随包示例与交付冒烟脚本（`benchmarks/delivery/installed_smoke.py`、
`integrations/dsh-operator/examples/v07/offline_smoke.py`）改成了 prepare → verify → status，
但本机没有干净的 3.12 venv + 解包后的插件包 + DSH Desktop，**没有对着真安装产物跑过** ——
只能算「按实测回包形状写的」，不算「已验证」。

### 8.8　文档面同步（第二批收尾）

删文件只做了一半 —— **文档是另一份索引**，它指向已删路径时不报任何错，只是让读者点不开。

- **当前态文档**（读者会照着做的那种）按**现行形态**改写，不留「以后再说」：
  - `README.md`：跑法（`demo_spine_local.py` / `test_nvidia_matmul.py` 两个已删入口都换成
    存活的 `demo_hitl_chain.py` 与宿主路径）、目录树里删掉 `test_nvidia_*.py` 一行、
    两处点名 `Conductor` 的说明改掉。
  - `docs/user_guide.md`：**改动最大的一份**。§1.2 核心功能表与 §1.3 架构图整段重画
    （原图是 Conductor/Router/Planner/四个 Agent）；§2.2 / §2.3 的脚本与目录树；
    §3.1 方式一/方式二（`from operator_agent import Conductor` 的样例整段改成
    `prepare` → `verify` → `status`，**样例是照着实跑出来的返回形状写的**）；
    §3.3（`capture_execution` 等三个名字已不再导出，原样例会 `ImportError`）；
    §4.2 的落盘说明与 `kernel_db=None` 那一段（原文引用的是 `Conductor.__init__`）；
    §4.3 `Conductor 参数` 整节（改成「已退役，只作历史记录」+ 现行参数在
    `prepare`/`verify`/`status` 上）；§4.5 日志清理（**这一节原来写的是错的** ——
    它说「现在由 `host_workflow.py` 按同一组环境变量管理留存」，而实际上
    `host_workflow.py` 从不读那两个变量，见 §8.3）；§5.5 / §5.6 的排查建议
    （`max_optimize_rounds`、SearchAgent、`cleanup_old_logs` 全退役）；
    §6 开篇加一条「判定层只判不处置」的说明；§7 的 `operator_repair`；
    附录 A.3 的路由策略（`RouteType` 保留但**已无生产者**）。
  - `docs/design/dsh-plugin-implementation.md`、`docs/design/dsh-operator-portability-4090.md`：
    第一批已刷，本批复核。
- **历史文档**（研究日志、状态报告、评审记录）**不改写正文** —— 改写历史是不诚实的。
  按第一批立的规矩，加一行「2026-12-08 提示」横幅，说明文中引用的路径已随旧内层循环
  **物理删除**、本文作为历史记录保留。本批给 2 篇补上（`docs/design/dsh-operator-completion-plan-20261026.md`、
  `docs/status/dsh-operator-s0-20261026.md`），累计 18 篇。
- **仍然指向已删路径的历史文档**（以散文形式提及 `conductor.py` 等，不带链接）：
  约 45 篇 `docs/research/` 下的研究日志与 `docs/status/` 下的旧报告。它们**不产生死链**，
  改动它们要动历史正文的措辞，**本批不做** —— 记在这里当作已知项，不假装已经扫干净。

### 8.9　退役名单被钉成守卫

删除是一次性动作 —— 「没人再 import 它」不等于「没人会把它写回来」。

- `tests/hygiene/test_architecture_absence.py` 新增
  `TestTheRetiredInnerLoopFilesStayDeleted`：18 个退役文件（14 个模块 + 4 个 prompt 模板）
  **逐一钉成「文件不得存在」**，外加两条「包根不得导出旧名」「包本身仍可导入」。
  这条守卫与 `tests/unit/test_input_seed_spec.py` 的「身份清单不得复现退役项」是
  **同一份事实的两个副本** —— 一份管文件，一份管身份哈希。
- 顺手清掉了 `tests/hygiene/test_architecture_absence.py` 里那个**已经没人用**的
  `CONDUCTOR` 常量（它指向一个已删文件，定义着但没有任何断言用它）。

## 九　第三批：判据层的两个内层循环模块（2026-12-09）

第二批删的是**编排层**（谁来做、怎么做）。判据层还留着两件为那条编排服务的判据本体 ——
它们的唯一生产读者就是那条已退役的编排，于是它们自己也没有读者了。本批把它们一并拿走。

### 9.1　删了什么

| 位置 | 文件 | 它是什么 |
|---|---|---|
| `operator_agent/decide/` | `escalation.py`（244 行） | §10.3 的**三条件升级门**：什么时候才许让 LLM 做结构性改动（平台化 / 有可归因的硬限制证据 / 还存在结构方向） |
| `operator_agent/decide/` | `exhaustion.py`（133 行） | §10.4 的**覆盖判据**：候选空间被覆盖了吗（三态 `exhausted` / `unexplored` / `unknown`） |

**随它们一起走的还有**：

- `tests/unit/test_escalation.py`（第二批已删）与 `tests/unit/test_exhaustion.py` ——
  两个守卫钉的就是这两件判据，判据没了，守卫钉的是什么就无从谈起。
- `tests/unit/test_occupancy_instrument.py` —— 它守的是**占用率量具本体**
  （`occupancy_bound_evidence` / `smem_bound_evidence`），量具随 `escalation.py` 一起退役。
- `benchmarks/mut_specs/occupancy_instrument.py` —— 变异表的靶子就是 `escalation.py` 里的
  那些函数（量具不清醒 → 证据照报）。⚠️ 这张表在 HEAD 上**本来就跑不起来**（`F` 未定义，
  `NameError`）—— 靶子退役这件事没有改变它的可运行性，只是让它彻底没有意义了。

**没有跟着走的**：量具的**生产者**。`max_threads_per_sm`（每 SM 线程上界）由
`decide/verifier.py::_detect_theoretical_peak()` 发布，值来自 `core/hardware_caps.py` 的
`HardwareCaps.max_threads_per_sm`。这个**事实**与量具是两件事 —— 量具是「拿这个事实去
论证瓶颈」的判据，事实是「这台卡每 SM 多少线程」。

### 9.2　量具的守卫搬去了哪里（不是「跟着一起消失」）

`test_occupancy_instrument.py` 里有两个类，处置**不同**：

- `TestTheInstrumentOnlySpeaksWithEvidence`（8 条）守的是**量具语义** ——
  「说得出出处才算证据」「缺任一侧 ⇒ 空（三态）」「同一件事只许一个认领者」。
  量具退役 ⇒ 这 8 条随量具一起删。
- `TestTheInstrumentHasAProducerOnTheRealPath`（2 条）守的是**一条活事实** ——
  「`max_threads_per_sm` 由 verifier 发布，且与 `HardwareCaps` 里的是同一个数」。
  这条事实与量具无关（它同族的 `shared_mem_per_sm_kb` 就在隔壁），所以它**搬**到了
  `tests/unit/test_hardware_fact_single_source.py`（那个文件本来就是「硬件事实的单一真源」
  的守卫），改名为 `TestTheThreadBoundIsPublishedFromTheCapsTable`。

> **为什么不能「量具没了，守卫也一起算没了」**：那正是「有生产者、有事实、无人问津」
> 的形状 —— `max_threads_per_sm` 照样被发布进 L3 metrics，只是不再有人拿它论证瓶颈。
> 事实的守卫留在，读者会知道它**是什么**；守卫跟着消失，读者连它存在过都不知道。

### 9.3　覆盖缺口（点名）

| 格 | 原生产落点 | 现在的状态 |
|---|---|---|
| §10.3 的三条件升级门（门开 ⇒ 问 LLM 要结构改动） | `decide/escalation.py` | **判据本体已删**。门开不开这件事，今天没有人判 —— 结构性改动由外层模型自己决定（这本来就是产品路径的做法，见 §2.2） |
| §10.3 条件 2 的两把量具（`smem-bound` / `occupancy-bound`） | `decide/escalation.py` | 量具退役 ⇒ **「有可归因的硬限制证据」这一格今天没有实现**。`spill` / `bank conflict` 本来就没有量具，现在 `smem` / `occupancy` 这两把也没了 ⇒ 该格从「两把」变成「零把」 |
| §10.4 的覆盖判据（`exhausted` / `unexplored` / `unknown`）与 `CoverageLedger` | `decide/exhaustion.py` | **判据本体已删**。「可靠停滞」的第二条件（有希望的区域已穷尽）今天没有人判 —— 收口只剩轮次上限与 §10.2 预算 |
| `metrics["max_threads_per_sm"]` | `decide/verifier.py` | **仍然发布**（它是 caps 表的投影，与 `shared_mem_per_sm_kb` 同源）。但读者没了：占用率量具退役 ⇒ 这格现在只进产物，不再参与任何判定 |
| `COMPILE_FACT_KEYS`（`num_warps` / `n_regs` / `n_spills` / …） | 远端 runner 发布 → `decide/verifier.py` 组装进 L3 metrics | **仍然发布**（远端 `_triton_compile_metadata` 照旧取编译产物，控制端照旧组装）。它们的判据读者随升级门退役 ⇒ 同样是「事实还在、判定没了」 |

> **这五格与第二批那十二格是同一族，但方向相反**：第二批是「生产者走了、事实还在」
> （没人再写这一格）；本批是「**判定走了、事实还在**」（没人再拿它做判定）。
> 后者更隐蔽 —— 因为生产代码一行没少，metrics 的键集一个没变，报告读起来一切正常。
> 所以必须写在这里，而不是靠「代码里搜不到就以为没事」。

### 9.4　身份变了（与第二批同一条后果）

| 身份 | 按什么哈希 | 变化 | 后果 |
|---|---|---|---|
| `core/run_contract.protocol_identity()` | **路径** | 条数 **仍是 72**（这两个模块**本来就不在**清单里 —— 清单登记的是判据层里**还活着**的那些模块）。**本批**只改了清单里的 **2 个**文件（`decide/verifier.py` 与 `remote_scripts/run_kernel.py` 的注释），但摘要是**整份清单**的哈希 ⇒ 从第二批留下的 `7135907b…` 变成 `984cd7fa…`（这个变化里也含第二批的改动 —— 摘要对比的是两个树，不是两个批次） | 按路径登记的清单**条数没变、内容变了** —— 旧冻结记录与新记录**不能互换** |
| `decide/quality_evaluation.evaluator_identity()` | **文件名** | 少 0 个文件名（`decide/escalation.py` / `decide/exhaustion.py` 不在它的 `extra` 清单里），但 `production=protocol_identity()` 那半变了 ⇒ 从 `86346c68…` 变成 `0d4a4f69…` | ⚠️ **冻结实验身份已变**（第二次变）。与 §8.2 同一条规矩 |

**本批为什么要动 `decide/verifier.py` 与 `remote_scripts/run_kernel.py`**：这两处的注释
点名了 `occupancy_bound_evidence` —— 而那个函数今天已经不存在了。注释指向一个不存在的
函数，读者会以为「那个量具还在，只是没接线」。改注释是**唯一**诚实的选项（删掉整条
发布链是另一件事，代价大得多且不在本批范围内）。

**代价**：这两处在清单里，改了它们的**内容**就改了清单摘要 —— 于是冻结身份第二次变。
这是「诚实」的价格，不是意外：为了不让注释撒谎，就得接受哈希变。

### 9.5　棘轮表与退役守卫

- `tests/hygiene/test_repo_layout.py`：`operator_agent/decide` **35 → 33**，
  `tests/unit` **179 → 177**（两个守卫文件随其被测模块退役；量具的生产者事实搬进了
  已有文件，不新增文件数）。两行都写明了「为什么是这个数」。
- `tests/hygiene/test_architecture_absence.py`：`RETIRED_LOOP_FILES` 从 18 条增到 **20 条**
  —— 新增 `operator_agent/decide/escalation.py` 与 `operator_agent/decide/exhaustion.py`，
  **逐一钉成「文件不得存在」**。这一条与 `tests/unit/test_input_seed_spec.py` 的
  「身份清单不得复现退役项」是同一份事实的两个副本。
- `tests/unit/test_input_seed_spec.py`：退役名单补进这两个路径 —— 它们本来就不在身份
  清单里，加这一行是钉住「不许再登记回去」。

### 9.6　文档面同步

- **当前态文档**（读者会照着做的那种）：`README.md` 与 `docs/user_guide.md` **没有**提到
  这两个模块（第二轮刷新时已核过），本批无需再改。
- **历史文档**（研究日志、状态报告、评审记录）**不改写正文** —— 改写历史是不诚实的。
  按立好的规矩加一行「2026-12-09 提示」横幅，说明这两个路径已**物理删除**。本批给
  **8 篇**补上：`docs/research/69-*.md`、`docs/research/76-*.md`、`docs/research/CHECKLOG.md`、
  `docs/research/README.md`、`docs/status/v08/README.md`、`docs/design/v09-regression-debt.md`、
  `docs/design/v09-model-integration-acceptance.md`、`docs/design/repo-slimming-20261031.md`。
  `docs/status/autonomous-operator-agent-status.md` 已有 2026-12-08 横幅，本批**追加**一段
  说明 §10.3 / §10.4 两行描述的是当时的状态。
- **仍然以散文形式提及这两个模块的历史文档**：**10 篇**（`docs/research/` 5 篇 +
  `docs/status/` 2 篇 + `docs/design/` 3 篇；全 `docs/` grep 出来是 11 篇 —— 差的那 1 篇
  是本记录自己。按 `grep -rl "escalation\|exhaustion" docs/` 数；
  其中 8 篇本批已加横幅、`autonomous-operator-agent-status.md` 追加了说明，
  剩下 `docs/research/60-*.md` 里的「escalation」是论文原文里的词，与本仓无关）。
  它们**不产生死链**（全仓 md 链接扫描：指向这两个路径的链接 **0 条**），
  改动它们要动历史正文的措辞，**本批不做** —— 记在这里当作已知项。
- **真机探针**：`benchmarks/probes/probe_remote_jit_metadata.py` 的 docstring 点名了
  `escalation.occupancy_bound_evidence`。**探针留着** —— 它查的那个问题（「真源到底
  露在哪」）今天仍然是活的，查出来的发布链（`remote_scripts/run_kernel.py::
  _triton_compile_metadata`）照旧在发布编译产物元数据。量具退役不等于这个事实退役，
  所以改的是注释（说明量具已退役），不是删探针。

### 9.7　验证记录（2026-12-09，第三批）

见交付说明。两个 CI 门都在**最终树**上跑过：

- `pytest tests/unit tests/acceptance tests/hygiene -q -n 4 --dist loadfile --tb=line -rf`
- `node --test test/*.test.mjs`（在 `integrations/dsh-operator`，须带 `OPERATOR_AGENT_PYTHON`）

棘轮核对：**20 行**目录预算**全部 == 实际数**（`tests/unit` 177、`operator_agent/decide` 33，
其余各行不变；`benchmarks/mut_specs` 实数 31，但它**不在**棘轮表里 —— 那张表只登记
18 个目录，各目录的「预算」钉的是**直子项**数，不是每一层）。

身份核对：`protocol_identity()` **72** 条（与第二批同数 —— 这两个模块本来就不在清单里），
摘要 `984cd7fa…`；`evaluator_identity()` `0d4a4f69…`。
