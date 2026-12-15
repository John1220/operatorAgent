# v0.9 业务接入验收：一页摘要

## 0. 核对状态：一句话看这份记录能信到哪

| # | 主张 | 状态 | 证据 |
| --- | --- | --- | --- |
| 1 | 真实框架调用点已接入并可复跑 | **已核实** | `sdpa_mha.py` + 输入清单 + 复跑命令 |
| 2 | 质量合格（含候选核本身） | **已核实** | 两份回执的 `quality` / `kernel_quality` |
| 3 | kernel 与端到端分开计时并各自成表 | **已核实** | 回执 `kernel_ms` / `forward_ms` |
| 4 | 回退到参考实现可用且一致 | **已核实** | 回执 `fallback.passed`，`max_abs = 0.0` |
| 5 | 身份与输入哈希可追溯 | **已核实** | 回执 `identity` / `inputs_sha256` |
| 6 | 接入回归可重复执行 | **已核实** | `check_regression.py` 实跑 `ok: true` |
| 7 | 契约 20 / 包与插件同快照 | **已核实** | tarball 内 manifest sha 与仓内一致 |
| 8 | 命令行入口能执行（prepare/verify） | **已核实** | 见验收记录 §14 |
| 9 | **性能不回退** | **已核实为否** | 候选核 1.4–1.75× 慢于 SDPA |
| 10 | 全量回归通过 | **未核实（已知不通过）** | 32 failed（root）/ 63（非 root） |
| 11 | GUI 内插件加载 | **未核实** | 需重启一次；命令行能跑不等于已加载 |
| 12 | 双候选 A/B 收益 | **未核实** | 需两次 host 运行，未做 |
| 13 | launch 地板缺失如何处理 | **待决定** | 全仓无生产者；两条路都动判据语义 |
| 14 | `MockGPU` 不再声明 `REAL_DEVICE` | **待确认** | 已实施并有 −31 效果，可一条命令回退 |

规矩：**"已核实"只指有回执或提交可打开核对**；推论、预期、别人的口头结论一律不算。



**结论**：接入、质量、回退、身份、复跑**成立**；性能**不成立**（候选核回退）；
全量回归与双候选 A/B **未达成**。逐条证据见 [验收记录](v09-model-integration-acceptance.md)。

## 出口条件逐条

| 条件 | 状态 | 证据 |
| --- | --- | --- |
| 真实框架/模型接入 + 可复跑 | ✅ | [sdpa_mha.py](../../benchmarks/drivers/adapters/sdpa_mha.py)（`nn.MultiheadAttention` / SDPA） |
| 约定输入与分布 | ✅ | [sdpa_mha-inputs.json](../../benchmarks/drivers/adapters/sdpa_mha-inputs.json)（N=128/256、fp16、8 头、embed 512、causal、seed 7） |
| 质量（含候选核本身） | ✅ | 回执 `quality` 与 `kernel_quality`：max_abs ≤1.22e-4，0 坏点 |
| kernel / 端到端 / 投入分开报 | ✅ | kernel p50 0.047 vs 0.031 ms；forward p50 4.024 vs 4.094 ms |
| 身份与回退路径 | ✅ | 回执 `identity`（含 `candidate_kernel`、`causal`、GPU）；回退后 `max_abs = 0.0` |
| 干净安装（契约 20） | ✅ | Desktop profile 指向 v0.9 树（插件 0.2.10）；独立 MCP 报 `0.7.2` / `tool_version 20` |
| **性能不回退** | ❌ | 候选核 1.4–1.75× 慢于 SDPA（N=128…2048） |
| **全量回归通过** | ❌ | H20 `tests/unit`（排除 v08）63 failed / 6483 passed；驱动层 `tests/unit/v09` 8/8 通过 |
| **双候选 A/B 同预算** | ❌ | 需两次完整 host 运行；命令与前置条件已写入记录第 9 节 |

## 回执文件

| 文件 | 内容 |
| --- | --- |
| `forward-sdpa-mha-candidate-20261203.json` | 候选臂：kernel/forward p50·p95、质量、回退、身份 |
| `forward-sdpa-mha-reference-20261203.json` | 参考臂：同上（SDPA） |

两份回执均在**空闲 GPU 5** 上测得；GPU 7 被他人占用 91% 时的读数已作废（同形状两次差 8 倍）。

## 复跑

```bash
CUDA_VISIBLE_DEVICES=<空闲卡> python3 -m benchmarks.drivers.v09_model_forward \
  --adapter benchmarks.drivers.adapters.sdpa_mha:make \
  --inputs benchmarks/drivers/adapters/sdpa_mha-inputs.json \
  --impl candidate --warmup 5 --repeat 30 --check-fallback --out /tmp/out.json
```

## 三条不粉饰的事实

1. 候选核在冻结区间内**始终比 SDPA 慢**，端到端因投影开销而**不可分辨**——不能由 kernel 比值外推 E2E。
2. 63 项既有失败中只有 15 项已归因修复，其余 48 项分散在资格层与报告层，**与交付路径无关**（该层 8/8 绿）。
3. 双候选收益结论**未做**，不拿历史 `logs/*/contract.json` 凑数。

## 定点回归（与接入相关的绿区）

```bash
ssh h20 'cd /data3/v09-src && python3 -m pytest tests/unit/v09 \
  tests/unit/test_reference_contract.py tests/unit/test_remote_input_fidelity.py \
  tests/unit/test_conductor_stagnation.py tests/unit/test_search_belief_gate.py -q'
```

**170 passed**（20.2 秒）。这五个集合覆盖：交付驱动层（v09 前向验收 / A/B 汇总）、
参考身份契约、输入保真、停滞计数、信念门。

与全量的关系必须说清：**这是"与接入路径相关"的绿区，不是全量通过**；全量仍有 32 项既有失败
（root 口径），见 [债务清单](v09-regression-debt.md)。

## 附：关联工作树 PR3 的状态（避免两棵树各说各话）

PR3 在同级工作树 `operatorAgent-kernel-repro`（分支 `feat/kernel-repro-agent`，HEAD `6ab85d7`）。
它与本记录**没有依赖关系**，但同属"把算子接进真实场景"的交付面，状态一并列出：

| 项 | 状态 | 证据 |
| --- | --- | --- |
| 三份材料冻结（`task-01/02/03`） | **已核实** | 各自 `formal.json` + 逐文件 verify |
| A 臂 × 三案例 | **已核实** | 回执在 `benchmarks/repro/pr3/runs/`（两个 `reproduced`、对照未命中） |
| C 臂 × 三案例（16 次请求封顶） | **已核实为否** | 账本 3 行全是 `not_completed` / `model_budget_exhausted` |
| 插件工具面（MCP）在新进程下 | **已核实** | `case=` 解析到服务材料、`export` 收两份规格、`fix` 被拒 |
| 启动器（首轮带材料） | **已核实（dry-run）** | `arms/launch.py` 输出含 InputSpec 与提交契约 |
| 正式九格 | **未核实** | 只跑了 C 的三格（且全未完成）；A 三格旧口径；B 未接计量 |
| 真机盲测 | **未做** | 触发规格均由评测侧提供 |

**一句结论**：PR3 现在证明的是"材料、判据、预算、隔离**能工作**"，还没证明"任何一组**能找到**触发"。
把它与本 v0.9 记录并列时，不要互相借光。

## 附：交付材料完整性核对（2026-12-03）

| 检查 | 结果 |
| --- | --- |
| 三份验收文档里的相对链接 | **无悬空引用** |
| 两份回执的 `inputs_sha256` 与冻结输入清单 | **均一致** |
| 回执 `ok` 位 | 两份均 `true` |
| kernel / forward p95 与冻结上限 | 0.052 / 5.27 与 0.034 / 5.36，均远低于 50 / 80 |
| 回执内的回退结论 | 两份均 `passed` |

口径：这些是**材料自洽性**核对，不是性能主张的重复论证。
