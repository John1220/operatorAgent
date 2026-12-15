# v0.9 算子开发 Agent 的模块现状与实施路线

> ⚠️ **2026-12-08**：本文按**当时**（2026-12-06 核对）的形态写。旧内层循环
> （`coder_pipeline` / `conductor` / `generate/` 下的 11 个模块）随后**物理删除** ——
> 见[旧内层循环退役记录](legacy-loop-retirement-20261208.md) §8。
> 表格里点名那些路径的格子已就地标注；本文作为**当时现状的记录**保留，不按新形态改写。

**v0.9 的框架验收链已经搭通，并在 H20 上跑通一条完整任务：`prepare → verify → 独立终评 → 框架验收 → 采用/保留/待重测决定`。** 候选真的进了整层调用点，决定只认整层读数，「kernel 更快不等于整层更快」由真机数据证实。框架回执已入任务账本、resume 能回流结论（⚠️ 跨轮时序下会落空：终评一封账，框架验收就只能拿到回执、进不了账本 —— 见 [§13.2.4](../design/v09-model-integration-acceptance.md)，已用封账事实记成可查的一行，并**在 2026-12-07 顺延封账**：契约声明了框架验收的任务，终评完成不再是封账条件，见 [§13.2.6](../design/v09-model-integration-acceptance.md)），框架验收判据（整层阈值 / 调用点适配器 / 测量次数 / 输入清单哈希 / 参考臂基线身份）已可冻结进 prepare 契约。本轮把**框架层测量**补成与算子级同族的成对交错：两臂在同一扇窗按块交替，离散度与可分辨带宽复用 `decide/measurement`，同卡/同窗判定复用 `execute/placement` 的 `observed_pairing` + `pairing_conflict`，`decide()` 在 UNINFORMATIVE 时给 `insufficient_evidence`（下一步 retest，不改源码），并把「多小的差异算噪声」按档位分开——落在带宽内的负差不再写成「候选把整层拖慢了」。CPU 判据与账本回流已核，H20 真机复跑待做；剩下最值得补的是恢复 2026-12-05 一次 `git reset --hard` 事故丢失的判据面。**发行边界已于 2026-12-07 收口**：测量驱动与两个调用点适配器搬进 `operator_agent/framework/`，torch 成为可选依赖 `[framework]`，softmax 的框架输入清单入库并被哈希钉住。即使最终保留原生实现，维护者也应能从结论一路查回源码——账本侧这条链已接通。

核对日期为 2026-12-06。产品代码基线取 `codex/v0.9-task-declaration@c1e7491`；P2③ 的成对测量改动是写本文时的未提交工作区改动，提交后以提交号为准。插件 manifest 列 **10 个 host 工具**（新增 `operator_framework_accept`），`tool_version=23`（22 把框架验收判据冻结进 prepare 契约，23 再补输入清单哈希与参考臂基线身份）。本文取代 2026-12-05 基于 `5bde3b4`（9 工具 / 契约 17）的快照：那份快照里「候选没进整层」「框架侧放过 NaN」「A/B 汇总器 KeyError」三个缺陷均已修复，PR1–PR4 主体已落地。[行业总图](industry-architecture.md) · [组件细图及其版本依据](operator-development-architecture.md) · [v0.9 插件清单](../../integrations/dsh-operator/manifest.json) · [历史验收摘要](../design/v09-acceptance-summary.md)

## 八个模块的覆盖情况

| 行业总图模块 | v0.9 已经能做什么 | 还缺什么 |
| --- | --- | --- |
| 任务与工作负载 | 算子任务契约冻结 BaselineDef、ShapeDist、required_cases / max_regression / case_weights；工作负载确认核对冻结哈希与逐 case 证据。 | 框架验收六项判据（`adapter` / `min_forward_gain_pct` / `warmup` / `repeat` / `inputs_sha256` / `baseline`）都可由声明里的 `framework_accept` 块冻结进契约：声明了 ⇒ 进 hash，`accept` 运行时判据与它不符即 `framework_contract_drift` 拒判（输入清单哈希测量前核对、参考臂基线身份测量后核对参考回执）；未声明 ⇒ 沿用运行时参数（老契约 hash 不变）。形状权重当前全为 1.0，非真分布。[任务声明](../../operator_agent/core/task_declaration.py) · [契约](../../operator_agent/core/contract.py) · [accept 入口](../../operator_agent/app/framework_accept.py#L37) |
| 硬件知识与历史实现 | 硬件能力描述、实现库、失败库、Triton 技能齐全；`kernel_db.search` 硬过滤 hardware/dsl，`note_retrievals` 把命中 ids 记入 JSONL。 | 检索与命中记录**没有任何产品面路径**了 —— ⚠️ **2026-12-08**：原先记着「只在内部生成器路径（coder_pipeline / conductor）」，那条路径随旧内层循环**物理删除**；现在 DSH 主路径 `host_context` 仍只给模板与技能，不检索、不记录命中了哪份实现、设备形状是否适用、据此改了哪个实验。**写核检索历史实现这件事现在没有落点**（宿主要检索得自己做）。[实现与失败库](../../operator_agent/core/kernel_db.py) · [宿主上下文](../../operator_agent/generate/host_context.py) |
| 搜索与实验调度 | 框架结论经 `next_action` 译成 deliver / fix / optimize / retest / stop，附触发观测与预算事实；**测量无效禁改源码**（insufficient → retest）在框架层也已接通：UNINFORMATIVE 的成对测量直接给 `insufficient_evidence`；预算账输出 `final_recommended`，A/B 汇总器缺失时报 null。 | 框架回执已入账本、resume 读框架结论；框架层干扰**量具**仍只覆盖离散度，launch 地板 / util 污染 / SM 时钟在回执里显式记「未确立」；同预算收益只有 `comparable_for_gain` 门槛，无实测对照。[下一步翻译](../../benchmarks/drivers/framework/v09_next_action.py) · [宿主流程](../../operator_agent/app/host_workflow.py) |
| 候选实现生成 | 候选从**独立终评那一轮的冻结证据**加载：完整性 / 源码哈希 / 契约+L2 三道核对，任一不过即拒；入口按形参名映射语义槽，认不出就拒；接缝处一枚极小张量探针验运行时。 | 已满足主路径。注意力适配器缺省仍导入历史实现，但 `accept` 路径已用证据候选覆盖它。[证据加载](../../benchmarks/drivers/framework/v09_from_run.py#L94) · [验证入口](../../operator_agent/app/hitl_tools.py) |
| 编译与设备执行 | 本地 / SSH / 测试后端，设备双层租约，NVIDIA NCU 剖析；**算子级 L3** 有成对交错测量、noise preflight、pair evidence（核 uuid / 计时身份 / 时钟漂移 / 窗口跨度 / contamination）；**框架层**也改成成对交错：两臂同一扇窗、按块交替、带窗口 id 与两臂设备身份，离散度交给 `measurement.assess`，同卡判定复用 `placement.observed_pairing` + `pairing_conflict`（CPU 探针如实报 `unobserved`，不声称同卡）。 | 框架层**已采集** launch 地板 / GPU util 污染 / SM 时钟（2026-12-07，[§13.2.7](../design/v09-model-integration-acceptance.md)）并喂进 `measurement.assess` —— 真机上因此从 `valid` 变 `degraded`（地板占 12.2%）；`noise_preflight` **不采**且写明理由（同窗离散度回答的是另一个问题）；H20 真机回执已入库。[前向验收驱动](../../benchmarks/drivers/v09_model_forward.py) · [成对测量用例](../../tests/unit/v09/test_paired_measurement.py) · [算子级成对证据](../../operator_agent/execute/host_task_budget.py) |
| 正确性与性能评测 | 非有限值三处强制（适配器 compare / 算子 tolerance / 回归检查）；调用点证明（缺 call_counts 即拒、回退后候选零调用）；终评走独立额度与账本推荐+哈希核对；**框架 `decide()` 消费测量有效性**：UNINFORMATIVE → `insufficient_evidence` → retest；DEGRADED 仍可判，且「差多少才算差」按档位带宽分开（`measurement.NOISE_BAND`，valid 0.1% / degraded 0.4%）——落在带宽内的负差记 `no_forward_gain` 而不是 `forward_regression`；两臂回执来自不同窗口直接拒判。 | `check_regression` 只比冻结 p95 上限，无相对基线回退项；带宽之外的小差异仍可能被读成结论，宿主需读回执里的 `overall_validity` / `noise_band` / `distinguishable`。[框架决定](../../benchmarks/drivers/framework/v09_from_run.py) · [回归检查](../../benchmarks/drivers/adapters/check_regression.py) |
| 候选与实验记录 | 验证轮 write-once 保存 candidate.py / result.json / report.md，complete.json 记 files_sha256；resume 核对声明重建、哈希、预算与 accepted source_hash；框架决定写 `framework_accept` Job（源码哈希 / 契约 / 输入清单哈希 / 实际调用 / 决定 / 测量协议与有效性），resume 回流。 | **「为什么选这次实验」仍只在会话里**：宿主假设与变量选择没有进账本，等 P1 的上下文/实验对照恢复后再补。[任务账本](../../operator_agent/core/task_journal.py#L73) |
| 框架集成与业务验收 | 两个调用点（MHA 注意力、Softmax 头）共用同一套调度 / 判据 / 回执 / 回退；整层与单核分开计时；三态决定 adopt / keep / insufficient；H20 整链回执已入库。 | 注意力框架输入仍是 `(1,8,128/256,64)`，落在算子级 `ATTENTION_SCOPE`（heads=16 / head_dim=128 / S≥1024）外；整链决定回执只有 softmax 一份；`softmax_head-inputs.json` 已于 2026-12-07 入库（哈希 `947bf16e…` 即在契约 `0f06d2ed…` 的 `inputs_sha256`）。模型吞吐 / 服务延迟需另接真实工作负载。[注意力适配器](../../benchmarks/drivers/adapters/sdpa_mha.py) · [Softmax 头](../../benchmarks/drivers/adapters/softmax_head.py) · [算子级范围](../../operator_agent/decide/correctness_profiles.py#L111) |

## 三个探针缺陷已修复（2026-12-05 快照曾列为开放）

1. **候选已真正进入整层前向。** 适配器 `forward` 改为「投影 → 可替换 attention → 输出投影」，候选与参考同路、只在 attention 分叉；`call_counts()` 分别记两侧整层命中。CPU 探针 `forward` 命中从 0 变为 1。[适配器](../../benchmarks/drivers/adapters/sdpa_mha.py#L105)
2. **框架侧不再放过 NaN。** 两调用点共用 `adapters/compare.py`：先数非有限值再谈容差。CPU 探针「参考有限 / 候选 NaN」从 `passed=True` 变为 `False`。[比较实现](../../benchmarks/drivers/adapters/compare.py#L31)
3. **A/B 汇总器 KeyError 已修。** 生产端预算快照输出 `final_recommended` / `final_recommendation_reason`（闭合词表），消费端改用 `budget.get(...)`，缺失报 null。[A/B 消费端](../../benchmarks/drivers/v09_candidate_ab.py) · [预算生产端](../../operator_agent/execute/host_task_budget.py#L968)

形状覆盖那条（两层验收形状不一致）**对注意力仍未闭合**：现有框架清单换算 `(B,H,S,D)` 为 `(1,8,128,64)` / `(1,8,256,64)`，被算子级 attention 范围检查拒绝。真机整链改走 Softmax `(8192,1024)` 绕过它；注意力若要交付，需为框架用例另建落在 scope 内的形状并单独标定。

## 真机整链证据（2026-12-05，H20 GPU 7）

一条完整任务链，全部由本仓工具产出与消费：`operator_prepare`（softmax / fp16 / `(8192,1024)`，契约 `eb83d779…`）→ `operator_verify(stop_after=L2)` 第 2 轮 L2 通过 → `operator_verify(purpose=final)` 第 3 轮 L1/L2/L3 通过 → `operator_framework_accept(run_dir, 3, …)`。

回执 [framework-decision-softmax-20261205-h20.json](../../benchmarks/drivers/adapters/receipts/framework-decision-softmax-20261205-h20.json)：整层调用 **23 次，reached=true**（参考侧 0 次）；kernel p50 0.1173 vs 0.0351 ms，forward p50 0.2553 vs 0.1731 ms；逐批质量通过、0 坏点；决定 **keep_reference / forward_regression / optimize**。手写 max-exp-sum 在 1024 类上比 torch 融合 softmax 慢 3.3×，这个慢传到了整层。沿途反作弊拒了 `F.softmax` 原生回退——判据在起作用。注意力侧另有两次独立成对测量（warmup 5 / repeat 30，相对差 <2%），证实候选的慢传到整层（forward 1.52×），并区分「没收益」与「更慢」。

## 剩余工作路线（按交接成本排序）

保留现有分工：DSH 主会话选实验、写改候选、解释停止；Python 插件冻结契约、执行、独立判分；框架适配器把经验证实现放进调用点并提供回退。

| 优先级 | 具体改动 | 如何验收 |
| --- | --- | --- |
| **P0 · 卫生** | ① ✅ exec 清单已移除 `_execute_triton_cuda`（6b46ad7 已改文件导入；[test_exec_guard.py](../../tests/unit/test_exec_guard.py) 的 `EXPECTED` 表带注释）；② ✅ 本路线图表已按 2026-12-06 快照重写；③ ✅ `docs/architecture/` 已入库、`final_recommended` 断言在 [test_candidate_ab.py](../../tests/unit/v09/test_candidate_ab.py#L86) 与 [test_final_recommendation.py](../../tests/unit/host/test_final_recommendation.py#L105)、无游离 tarball。同时收掉 2026-12-06 的布局红：`tests/unit` 10 个 `quality_*` 用例搬进 `tests/unit/quality/`（223→213，无路径引用），`.claude/` 登记为本地目录并进 `.gitignore`，`operator_agent/decide` 预算 35→36（理由见守卫注释：该层按路径/文件名做身份，搬文件会改冻结身份）；另删 27 条「同一子句换字段」的重复用例，并把已完成批次的 552 条守卫归档进 `tests/legacy/`（默认门只收 `tests/unit` / `tests/acceptance` / `tests/hygiene`，单元门 6 分 34 秒 → 5 分 41 秒）。 | `tests/hygiene` 全绿（99 passed）；全量 `tests/unit` 仅剩两条**本机沙箱**用例红（`ps` 被禁 ⇒ 孙进程身份证明拿不到，`test_task_cancellation` / `test_task_budget_runtime`），非代码缺陷；文档与代码同快照。 |
| **P1 · 恢复事故丢失的判据面** | 按[停放 README](../archive/2026-12-05-lost-work/README.md) 顺序：容差冻结（atol/rtol/rho 进契约、判定用冻结值）→ L3 协议身份（接线 `timing_policy` + inputs_identity）→ ✅ 上下文/实验对照（2026-12-07 恢复：`_profile_comparison` / `_actual_source_change` / 父子基线按精确轮次 + 实验记录 `experiments/<id>.json`，见 [宿主上下文工作流](../design/dsh-host-context-workflow.md)）→ host 默认路径（**未做**，≈30 用例的迁移）。**沙箱已封存（产品路线 §7.3），不恢复**；孤儿模块明确标记或移除。 | 停放用例逐组恢复成绿；改容差表会改契约判定但不改历史回执身份；L3 回执带采样协议与输入身份。 |
| **P2 · 闭合框架链的账本与契约** | ① ✅ 框架回执入任务账本（framework 事件关联验证轮 / 源码哈希 / 输入清单哈希 / 实际调用 / 决定），resume 读框架结论；② ✅ 框架验收六项判据（调用点适配器 / 整层阈值 / 测量次数 / 输入清单哈希 / 参考臂基线身份）已可声明冻结进 prepare 契约（`framework_accept`，声明进 hash + 运行时漂移拒判；未声明沿用运行时参数）；③ ✅ 框架层复用算子 L3 的成对交错、有效性判定与同卡/同窗检查，`decide()` 消费 `can_gate` 与档位带宽。**H20 真机已复跑**（[回执](../../benchmarks/drivers/adapters/receipts/framework-measurement-softmax-20261206-h20-gpu7.json)，GPU 7：四轮同向 keep_reference、改善 −45~−48%、配对比值中位数 0.68–0.69、同卡观测 `same_remote_device`、`gauges_not_established` 仍四项）；**证据绑定那条链已于 2026-12-07 在 H20 真机跑通**（见 [§13.2.2](../design/v09-model-integration-acceptance.md)：终评证据 `d9b40dda…` 进整层，决定 keep_reference / forward_regression，测量 valid；当次还暴露了 Triton 候选装载的缺口，已修）。入口已就绪：2026-12-06 把本机 DSH 侧指回仓库树（`OPERATOR_AGENT_WORKFLOW=host` + 去掉重复覆盖），`operator_capabilities` 现在报 `tool_version=23`、10 工具含 `operator_framework_accept`；④ ✅ 发行边界已收口（2026-12-07）：驱动与适配器搬进 `operator_agent/framework/`，老 `benchmarks/drivers/**` 路径留成转发壳（`module:factory` 字符串进契约哈希，路径是身份）；torch 改为可选依赖 `[framework]`，缺它回 `framework_runtime_unavailable` 而不是「测量失败」；`softmax_head-inputs.json` 入库并由哈希钉住；**装出来的 wheel 已在 H20 真卡跑通**（[§13.2.5](../design/v09-model-integration-acceptance.md)：仓库树不参与，keep_reference / −73.43% / valid）。 | 维护者给定 run_dir 能从账本查明「跑了哪份源码、结果如何改变下一步、为何采用/保留」；换源码或缺回执被识别；测量 UNINFORMATIVE 触发 retest 而非改源码。框架回执的 `measurement` 块带协议 / 窗口 / 块长 / 两臂有效性 / 档位带宽 / 未确立的量具，账本另记 `measurement_noise_band` 与同卡观测。 |
| **P3 · 复用与下一阶段** | 接复现分支的 `operator_repro_observe/export` 与复现 Skill、按症状分流；注意力整链形状对齐 + `softmax-inputs.json` 入库；DSH 主路径检索记录；同预算 A/B 实测；模型吞吐 / 下游 GPU CI / 国产卡后端。 | 第二个算子只增任务材料与适配器即复用全套；坏候选触发失败→探针→导出→修复→独立复验红转绿；同种子/模型/硬件/预算的独立对照给出收益结论。 |

**整体框架搭好的标志**：维护者给定一个运行目录，就能查明 Agent 为什么选这次实验、实际运行了哪份源码、结果怎样改变下一步，以及为何最终采用候选或保留参考。P2 的账本、契约冻结与测量有效性是这条标志的最后一环（①②③④ 均已接；④ 于 2026-12-07 收口）。接口、回退、失败路由和记录可在 CPU 上开发；真机编译、数值复验和成对计时集中在一个单卡窗口。

## 本地复核整层调用与 NaN 判定

在仓库根目录运行以下 CPU 探针。当前基线打印的三项结果依次为 `1`、`1`、`False`（2026-12-05 快照曾是 `1`、`0`、`True`）。

```bash
.venv/bin/python - <<'PY'
from types import SimpleNamespace
from unittest.mock import Mock
import torch
from benchmarks.drivers.adapters.sdpa_mha import Adapter

spec = {"device": "cpu", "embed_dim": 8, "heads": 2, "seed": 7}
adapter = Adapter("candidate", {"model": spec})
batch = {"x": [[0.25] * 8, [-0.4] * 8]}
probe = Mock(side_effect=lambda k, q, v, causal: torch.full_like(q, 123))
adapter._flash = SimpleNamespace(kernel=probe)
with torch.inference_mode():
    adapter.kernel(batch)
    print("kernel candidate calls", probe.call_count)
    probe.reset_mock()
    adapter.forward(batch)
    print("forward candidate calls", probe.call_count)
    result = adapter.compare(torch.tensor([1.0]), torch.tensor([float("nan")]))
    print("NaN comparison passed", result["passed"])
PY
```