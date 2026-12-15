# v0.9 业务接入验收记录（真实调用点）

> **2026-12-09 提示**：本文按**当时**的形态写，文中引用的 `operator_agent/decide/escalation.py`、
> `operator_agent/decide/exhaustion.py`（§10.3 升级门与 §10.4 覆盖判据）已随旧内层循环退役
> **物理删除**（见[退役记录](../architecture/legacy-loop-retirement-20261208.md)）。本文作为**历史记录**保留，不按新形态改写。


**日期**：2026-12-03 · **硬件**：NVIDIA H20（GPU 5，空闲卡）· **Python** 3.10.12 · **torch** 2.14.0+cu130

本记录对应路线图 5.3 的出口条件。结论先行：**接入与回退链路成立，质量成立，性能不成立**
—— 候选核在冻结区间内始终慢于 PyTorch SDPA，属 kernel 级回退。

## 1. 调用点

| 项 | 值 |
| --- | --- |
| 框架 | PyTorch `torch.nn.MultiheadAttention` / `F.scaled_dot_product_attention` |
| `kernel()` | 只走注意力（QK^T → softmax → PV） |
| `forward()` | 整层（投影 + reshape + softmax + 输出投影） |
| 候选 | 仓库内已验证 triton Flash-Attention 核（`benchmarks/repro/attention_causal_20261109/historical_fix.py`） |
| 参考 | SDPA，`is_causal=True` |
| 回退 | `set_implementation('reference')`，实测切回后 `max_abs = 0.0` |

## 2. 冻结输入

`benchmarks/drivers/adapters/sdpa_mha-inputs.json`（sha 已记入回执）：两个 batch，N=128 / 256，
fp16，8 头，embed 512，causal，seed 7；阈值 `atol=rtol=1e-2`，上限 kernel p95 ≤ 50ms、
forward p95 ≤ 80ms。

## 3. 三组结果（warmup 5 / repeat 30）

| 组 | kernel p50 | kernel p95 | forward p50 | 质量（forward） | 质量（kernel） | 回退 |
| --- | --- | --- | --- | --- | --- | --- |
| candidate | **0.047 ms** | 0.052 ms | 4.024 ms | 2/2 通过 | max_abs ≤1.22e-4，0 坏点 | 通过 |
| reference | **0.031 ms** | 0.034 ms | 4.094 ms | 2/2 通过 | 同上 | — |

## 4. 适用边界（交错测量）

| N | SDPA | 候选 | 比 |
| --- | --- | --- | --- |
| 128 | 0.028 ms | 0.050 ms | 1.75× |
| 512 | 0.034 | 0.056 | 1.65× |
| 1024 | 0.043 | 0.067 | 1.56× |
| 2048 | 0.082 | 0.114 | 1.40× |

随 N 收窄，未反超。**结论：该核不适合这个调用点。**

## 4.1 成对交错测量的真机复跑（2026-12-06，H20 GPU 7）

框架层的成对交错（[v09_model_forward.run_paired_acceptance](../../benchmarks/drivers/v09_model_forward.py)）
此前只有 CPU 判据。这次在真卡上把**同一套代码**跑了一次，回执
[framework-measurement-softmax-20261206-h20-gpu7.json](../../benchmarks/drivers/adapters/receipts/framework-measurement-softmax-20261206-h20-gpu7.json)
入库。

```bash
# 控制机（仓库树）→ H20
rsync -az --exclude .git --exclude .venv --exclude triton --exclude output \
      --exclude logs --exclude tests ./ h20:/data3/v09-fw-20261206/
ssh h20 'cd /data3/v09-fw-20261206 && CUDA_VISIBLE_DEVICES=7 python3 -m \
  benchmarks.probes.probe_framework_paired --rows 512 --embed 512 --classes 1024 \
  --out paired-softmax.json'
```

环境：`NVIDIA H20`（`CUDA_VISIBLE_DEVICES=7`，torch 2.13.0+cu130 / triton 3.7.1 / py3.10.12）；
调用点 softmax 头（`embed=512`、`classes=1024`，logits 512×1024 fp16），候选是探针自带的
Triton softmax，参考是 `F.softmax`；`warmup=5`、`repeat=30`、2 批 ⇒ 60 样本、20 块、块长 3。

| 轮次 | 决定 | 整层 p50（候选 / 参考） | 改善 | 配对比值中位数 | 配对离散度 | 有效性 | 带宽 |
|---|---|---|---:|---:|---:|---|---:|
| 1 | keep_reference | 0.0478 / 0.0329 ms | −45.3% | 0.690 | 0.039 | valid | 0.1% |
| 2 | keep_reference | 0.0492 / 0.0333 ms | −47.8% | 0.680 | 0.028 | valid | 0.1% |
| 3 | keep_reference | — | −47.2% | — | — | valid | 0.1% |
| 4（入库） | keep_reference | 0.0471 / 0.0323 ms | −46.0% | 0.689 | 0.034 | valid | 0.1% |

四轮同向、量级一致，`distinguishable=true`（46% ≫ 0.1% 带宽）。同卡观测被**看到**：
`pairing.device_scope=same_remote_device`，标签 `cuda:0 NVIDIA H20 (visible=7)` ——
注意 `visible_index=0` 而 `cuda_visible_devices=7`，正是 doc 63「index 0 被当成卡号」那个
陷阱，共享权威 `placement.device_label` 把两者都印出来，所以标签不会骗人。

**这块回执能证明什么、不能证明什么。** 能证明：两臂在同一扇窗里按块交替、窗口 id 一致、
同卡复核通过、离散度与档位来自 `measurement.assess`、决定消费了带宽（46% 远超 0.1%，
所以不是把噪声当结论）。不能证明：这不是**证据绑定**的那条链 —— 候选是探针自带的核，
没有 `operator_prepare` 契约、没有 L1/L2 轮次；`launch_floor` / `gpu_util_contamination` /
`sm_clock_drift` / `noise_preflight` 四项量具在回执里仍是「未确立」。

**顺带抓到一个真缺陷。** 第一轮在真机上直接崩在落盘：`torch.device_properties.uuid` 是
`_CUuuid` 对象而不是字符串，`json.dumps` 抛 `TypeError`。CPU 探针上 uuid 恒为 `None`，
所以只有真机才看得见。已修（`_text()` 统一成 `str`，缺值仍为 `None`），并在
`tests/unit/v09/test_paired_measurement.py` 用非 str 替身钉住。

**块序列里的东西。** 入库那轮的逐块比值中位数是
`0.514, 0.660, 0.673, 0.660, 0.689, …`；第 1 块明显偏低（冷启动），之后稳定在 0.66–0.72。
这正是交错要处理的东西：顺序测会把这段暖机整个算到其中一臂头上，而按块交替让它均摊到两臂，
并在两臂各自的离散度（5.7% / 3.6%）里如实报出来。

## 5. 三项分开报

| 项 | 结论 |
| --- | --- |
| kernel 性能 | 慢 1.4–1.75×，回退 |
| 端到端 | 4.02 vs 4.09 ms，不可分辨（被投影主导）—— 不能由 kernel 比值外推 |
| 开发投入 | 接入工作量：适配器 1 个文件 + 输入清单；无模型改动，`set_implementation` 保留切回 |

## 6. 复跑

```bash
CUDA_VISIBLE_DEVICES=<空闲卡> python3 -m benchmarks.drivers.v09_model_forward \
  --adapter benchmarks.drivers.adapters.sdpa_mha:make \
  --inputs benchmarks/drivers/adapters/sdpa_mha-inputs.json \
  --impl candidate --warmup 5 --repeat 30 --check-fallback --out /tmp/out.json
```

**前提**：必须选空闲卡。GPU 7 上被他人占用 91% 时，同一形状两次读数相差 8 倍，那种数不可用。

## 7. 未完成

- 交付锁定：工作区仍有约 40 个未提交修改（协议改动进行中），同一源码快照构建包与插件这一步未做；
- PR3 九格回执在另一工作树，与本记录无关。

## 8. 全量回归的既有失败（交付前必须写明的事实）

在目标硬件（H20，torch 2.14.0+cu130）上跑 `tests/unit`（排除依赖 `output/` 产物的 v08）：

| 时点 | 结果 |
| --- | --- |
| 修前 | 74 failed / 6472 passed / 737 subtests |
| 修后（本轮） | **63 failed / 6483 passed / 737 subtests** |

**这些失败不是本次接入造成的**：对同一批文件在 `git archive HEAD` 的干净快照上复跑，失败数一致
（例：exec_guard + case_ledger + escalation 三文件，HEAD 11 项、工作区 11 项）。它们是仓库既有的
测试债，按成因分三类：

| 类别 | 例子 | 判定 |
| --- | --- | --- |
| 假后端声明与载荷不一致 | 脚本注入 gflops 的假 GPU 报 `device='cpu'`，却继承 `REAL_DEVICE` 声明 → provenance 判「出处自相矛盾」→ 整轮 uninformative | **已修**：让载荷如实报卡（`test_conductor_stagnation` 9→0、`test_exhaustion` 5→1） |
| 契约完整性 | 测试的 `TaskSchema` 未声明 `cases` / `required_cases` / `max_regression` → 资格层按「未确立」拒绝 `can_tune` | 产品行为符合设计；需补测试契约 |
| 状态分类学与守卫归属 | `'crashed' != 'limit_exceeded'`、`{'execute/mock_gpu.py': …} != {'decide/calibration.py': …}` | 待逐项归因，HEAD 同样红 |

**归因进度**：63 项里已归因并修复 **15 项**（假后端设备声明 14 项 + belief_gate 1 项），
其余 **48 项分散在 10 余个文件**、各有各的原因。本轮已证伪「补测试契约可以批量收口」这个假设：
同一改法在 belief_gate 奏效 1 项，在 improvement_band_drift 完全无效（已回退）。

**与交付物的关系**：交付路径自己的测试是绿的 —— `tests/unit/v09`（前向验收与 A/B 汇总的
驱动层）在 H20 上 **8/8 通过**。因此 48 项未归因失败位于算子开发闭环的资格层与报告层，
**不影响本记录给出的接入结论**，但不能据此宣称「全量回归通过」。

因此「全量回归通过」这一出口条件本轮**未达成**；已归因 15 / 未归因 48，且不是靠改产品语义
能达成的。本记录包含这一事实，不把 63 项失败算作接入的缺陷，也不隐瞒。

## 9. 双候选 A/B 收益结论：未做，以及为什么它不能糊弄

`benchmarks/drivers/v09_candidate_ab.py` 的口径是从**durable host 回执**汇总，
`comparable_for_gain` 要求两次运行**共享 seed、模型、硬件、契约与预算**，并各自声明
single/dual 策略：

```bash
python -m benchmarks.drivers.v09_candidate_ab \
  --single <单候选 run 目录> --single-strategy single \
  --dual   <双候选 run 目录> --dual-strategy   dual --out <回执>
```

本轮**未执行**，原因是它需要两次完整的 host 任务运行（同一份声明、只改候选策略），
每次都是真实模型 + 设备预算，不是可以现编的数据。仓库里的 `logs/*/contract.json`
是历史校准运行，无法证明属于同一预算/同一策略对，所以不能拿来凑这一格。

在拿到这样一对运行之前，本记录**不给出**「单候选 vs 双候选谁更划算」的结论。

**实测补充（2026-12-03）**：我用 CLI `prepare` 造了两份契约一致的 run 目录（只差策略声明），
再喂给汇总器，它在 `host_task_budget.snapshot()` 处失败：

```
HostTaskBudgetError: missing or symlink journal file   （host-task-policy.json 缺失）
```

⇒ 这一格**不能靠造目录凑数**：汇总器读的是 host 任务账本（`host-task-policy.json` + 预算状态 +
journal），只有走 DSH host 任务真跑才会产生。这既是"未做"的原因，也是"不能糊弄"的证据。

## 10. 接入回归：可重复执行，且约定复核条件

路线图 5.3 要求「建立可重复执行的接入回归，约定哪些环境或代码变化需要复核」。实现：
[`benchmarks/drivers/adapters/check_regression.py`](../../benchmarks/drivers/adapters/check_regression.py)，
以冻结回执为基线重跑一次，比对四项：输入清单哈希、forward 与候选核的质量、kernel/forward
的 p95 上限、回退是否仍一致。

```bash
CUDA_VISIBLE_DEVICES=<空闲卡> python3 -m benchmarks.drivers.adapters.check_regression \
  --receipt benchmarks/drivers/adapters/receipts/forward-sdpa-mha-candidate-20261203.json \
  --out /tmp/regress.json
```

实测（2026-12-03，GPU 5）：`ok: true`，无问题项；forward p95 5.27 → 6.15 ms（噪声内，上限 80）。

**必须复核的变更**（任一发生，receipt 不再代表当前状态）：

| 变更 | 原因 |
| --- | --- |
| torch / triton 版本、CUDA runtime 或驱动 | 计时与数值语义都随之变（本仓已钉 `torch==2.14.0` + `triton==3.8.0`） |
| 输入清单 `sdpa_mha-inputs.json` 的任何字节 | 不再评的是同一组输入（哈希进回执） |
| 候选核源码（`historical_fix.py`）或适配器 | 换的不是同一个实现 |
| 设备型号或是否独占 | 计时前提（空闲卡）不成立时的数字不可比 |
| 驱动层 `v09_model_forward.py` 的判据/计时口径 | 量具变了，旧读数不能与新读数并列 |

## 11. 插件包：从当前快照重建并核对身份

```bash
cd integrations/dsh-operator && PATH=/usr/local/bin:$PATH npm pack    # node 不在 PATH 时 npm 会报 env: node
```

| 项 | 值 |
| --- | --- |
| 包 | `dsh-operator-agent-0.2.10.tgz`（20 个文件，87,249 字节） |
| 包内 `manifest.json` | `package_version 0.7.2` / **`tool_version 20`** |
| 包内与仓内 manifest 的 sha256 | 均为 `00139c42…`（**一致**） |

注意两点：

1. **该 tarball 不在 git 里**（历史包也没被跟踪）。重建前我误删过一次，靠重新 pack 恢复；
   若要长期可复现，应把它纳入发布产物或 CI 构建，而不是留在工作区。
2. 打包用的是**当前工作区**（含未提交改动）——这正是路线图要的"同一源码快照"，
   但也意味着它**不等于** `HEAD`；交付时需要把快照身份一并记下（`git rev-parse HEAD` + 工作区脏标记）。

## 12. 更正：本机无法直接以 v0.9 树作为 Desktop 插件依赖

v0.9 的 bundle 在 `cordis.patch.yml` 里把 MCP 命令写成 `command: operator-agent-mcp` ——
它期望 PATH 上有一个由 **Python 包安装**出来的 console script。而本机没有装该包（一直是从
源码树跑），v0.9 树里也没有 `bin/operator-agent{,-mcp}` 这两个脚本（只有 `setup.mjs`）。

⇒ 我曾把 Desktop 的插件依赖切到 v0.9 树，这会让插件**起不来**（找不到 `operator-agent-mcp`）。
已**回退**到此前可用的 kernel-repro 树（其 `bin/` 里确有这两个脚本），本机 DSH 入口恢复原状。

正确的 v0.9 安装路径二选一，二者都需要一个真实安装动作，而不是改符号链接：

| 路径 | 做法 |
| --- | --- |
| pip 安装 | `pip install dsh-operator-agent==0.7.2`，PATH 上自然出现 `operator-agent-mcp` |
| 源码包装 | 在 v0.9 树补 `bin/operator-agent{,-mcp}` 两个 wrapper（kernel-repro 树已有先例），再把 patch 的 command 指过去 |

**因此「新版安装验收」仍未完成**，且不能用「MCP server 直接 `python -m` 起得来」代替 ——
那一步绕过的正是这里失败的那条路。

## 13. Desktop 指向 v0.9 树（启动器补齐后）

| 项 | 值 |
| --- | --- |
| `~/.dsh/profiles/desktop/package.json` | `dsh-operator-agent: link:<repo>/integrations/dsh-operator` |
| `node_modules/dsh-operator-agent` | 同上（符号链接） |
| `cordis.patch.yml` 的 `mcp-operator` / `operator-tools` | 指向该树的 `bin/operator-agent-mcp` / `bin/operator-agent` |
| 按配置中的命令实跑 | `0.7.2` / 契约 `20` / 9 个工具 ✅ |

旧 patch 备份在 `/tmp/desktop-patch.bak`。

**剩下的一步需要重启 GUI**：DSH 的 MCP 与 `operator-tools` 是长连进程，改依赖与 patch 后
只对新会话生效。重启后应核对：插件页显示 `0.2.10` 且两个组件运行中，`/op capabilities`
报 Python `0.7.2` / 契约 `20`。**在那之前，"新版安装验收"仍按"未完成"计**——命令行能跑通
不等于 DSH 里加载成功。

## 13.1 2026-12-06 更正：入口重新指向仓库树，`tool_version` 20 → 23

§13 记的那次切换一直没有真的生效：会话里 `operator_capabilities` 仍报 `tool_version=20`、9 个工具。
三层原因都实测确认过：

1. **跑着的是旧进程**。`tool_version=20` 在本仓历史里根本不存在（`git log -S"TOOL_VERSION = 20"`
   只有 12/13/15/17/21/22/23），它是某次旧配置下启动、之后一直没重启过的 MCP 子进程。
2. **profile 里缺 `OPERATOR_AGENT_WORKFLOW=host`**。仓库启动器不设它是 **legacy** 面：9 个工具
   （`prepare/context/verify/bench/run/repair/cancel/status/capabilities`），**没有**
   `operator_framework_accept`。最坑的一点：legacy 也是 9 个工具，只看数量看不出来。
3. **patch 里同 id 有两条覆盖**（一条 YAML、一条 JSON，`env` 与 `failOnStartupError` 都不同），
   哪份生效取决于合并顺序。

处置（`~/.dsh/profiles/desktop/cordis.patch.yml`，备份在 `/tmp/desktop-cordis.patch.bak-20261206`）：

- 两条覆盖合并成一条：`mcp-operator` / `operator-tools` 各只保留一处，`env` 带
  `OPERATOR_AGENT_WORKFLOW: host`，GPU pin（`OPERATOR_AGENT_REQUIRED_GPU=5` + UUID + name）与
  `operator-tools.hostModelBudget: {}` 一并搬入。
- `v082` profile 退休：它把命令钉在 `operatorAgent-v082` 那棵树上（`tool_version=14`），
  任何一次切过去都会回到旧判定层。已移到 `~/.dsh/profiles.retired/v082-20261206`（284 KB，可原样移回）。

**生效验证（当场）**：patch 的 `patchReload: live` 让 MCP 重启，随后
`operator_capabilities` 报 `version 0.7.2 / tool_version 23 / workflow host`，`available_tools`
含 `operator_framework_accept`。要用 `/op` 斜杠命令与全新会话，仍建议重启一次 GUI 再核一遍
（`/op capabilities` 应打「工具契约：23」）。

## 13.2 2026-12-06 收口：绑定期握手 + 独立验收实例

§13.1 的三层原因里，只有第 1 条（旧进程）靠"重启"解决 —— 它每次都靠人记得，所以第三次
仍然发生了：重启前 `operator_prepare` 照常成功（MCP 是新进程），随后进程内的旧插件在读
`host-task.json` 时以 `ENOENT … lstat` 打断整场会话。两件事把它变成结构问题而不是记性问题：

1. **绑定期握手**（插件 0.2.12）：`operator_prepare/_resume` 回执在绑定前核 `run.json` 的
   `tool_version` 与清单一致、预算状态确实在账本里。拒绝码 `host_task_version` /
   `host_task_ledger` / `host_task_legacy` / `host_task_layout`，不再指向某个文件。
2. **`bin/dshtest`**：独立 `DSH_HOME` + 随发行版的 `web` profile + `--patch` overlay，
   插件代码取内容哈希快照（`files` 清单）。验收不再借用开发 GUI 的 profile，也就不需要
   改 `cordis.patch.yml`、不需要备份/回滚、不会半新半旧。见 `docs/testing/dshtest.md`。

**仍未做**：Python 侧只是"指向"仓库树（`--python` / `--python-root`），不是快照；要真正冻结
判定层，需要用同一提交建独立 venv。`pack` 会核对两边的 `package_version` 与
`tool_version`，所以指错树是当场失败。

### 13.2.1 2026-12-07 框架验收的执行侧边界

本轮 DSH 会话报告契约 `0f06d2ed…` 的 Softmax 候选探索轮 L2 通过 12/12 个用例。同一源码
`d9b40dda…` 独立终评 L1/L2 通过，L3 带有 1.51× 读数，但测量档位为
`uninformative`，launch floor 占比约 73.7%。这笔 L3 记录留作诊断。两次
`operator_framework_accept` 都收到 `MCP connection closed`，原任务没有框架验收回执。

在本机 macOS arm64 上，用独立临时任务、通过 L2 的冻结证据和同一个 MCP stdio 入口复现。
`inputs.model.device="cuda"` 时，加载 Softmax 适配器成功。创建参考臂 `nn.Linear` 权重时，
PyTorch 抛出 `AssertionError: Torch not compiled with CUDA enabled`。异常传到 MCP 主循环，
进程以状态 1 退出，既未应答验收调用，也未应答后续 `ping`。这个栈来自独立复现，原会话两次
断连的 stderr 尚未取得。框架决定在测量返回后才入账，所以该失败阶段没有
`framework_accept` 决定。

当前入口把测量侧的 `AssertionError`、`ImportError` 和 `RuntimeError` 返回为
`framework_execution_failed`。宿主可据错误详情确认执行环境是否符合输入清单。框架验收在
启动 MCP 的 Python 进程上执行。算子验证的 `backend=ssh` 只负责那次验证，GPU pin 也只选择
执行机可见的设备。 `dshtest` 隔离了宿主家目录与插件快照，Python 仍由
`--python`、`--python-root` 指定。12 月 6 日的 H20 配对回执来自真卡驱动探针，
本轮证据绑定的框架验收仍待在真卡上重测。[框架验收入口](../../operator_agent/app/framework_accept.py) ·
[dshtest 启动配置](../../integrations/dsh-operator/bin/dshtest.mjs) ·
[H20 配对测量回执](../../benchmarks/drivers/adapters/receipts/framework-measurement-softmax-20261206-h20-gpu7.json)

复验这一次，任务封账后可将原始 `contract.json`、终评 `verify-N/` 的封存文件和原框架
输入清单复制到 H20 的独立目录，用相同代码版本的 `framework_accept.accept()` 在卡上执行。
沿用已声明的适配器、采样次数、参考实现及门槛。回执独立归档，核对终评源码哈希、契约哈希、
输入清单哈希、参考臂身份和测量有效性。宿主绑定读取本地任务目录和模型预算账本，因此把
MCP 单独搬到远端需要额外解决两端的目录及账本一致性。[宿主预算绑定](../../integrations/dsh-operator/host-model-budget.mjs) ·
[终评证据加载](../../benchmarks/drivers/framework/v09_from_run.py)

### 13.2.2 2026-12-07 H20 补跑：整链在真卡上闭合

§13.2.1 留的那一步做完了。做法是把它拆成两件互不牵连的事：**代码树**用 `git archive`
从同一提交取，**证据**整目录复制到远端独立目录 —— 于是宿主绑定（本机任务目录 + 模型预算
账本）这一层根本不需要跟着搬，验收直接调 `framework_accept.accept()`，与 MCP 工具面用的是
同一个函数、同一份判据。

| 项 | 值 |
| --- | --- |
| 执行机 | `algorithm-h20`（`algorithm-ykd4wefe-0000`），H20 ×8，sm_9.0 |
| 运行时 | `/opt/venvs/vllm/bin/python` 3.11.18，torch 2.14.0+cu130，triton 3.8.0 |
| GPU | `CUDA_VISIBLE_DEVICES=7`（共享卡，另有他人常驻 7.3 GiB） |
| 代码 | `git archive b0309bf` + `benchmarks/drivers/framework/v09_from_run.py` 取 `12514eb` 版 |
| 证据 | 原 run 目录副本；`contract.json` `ecd228f0…`、`verify-2/candidate.py` `d9b40dda…`、`framework-inputs.json` `947bf16e…` 三个哈希在远端逐字节复算一致 |
| 参数 | adapter `…softmax_head:make`、warmup 5、repeat 30、`min_forward_gain_pct` 1 —— 与契约 `framework_accept` 块逐字段相等（`accept` 自己在测量前核过，回执里也有 `invocation_matches_frozen`） |

**第一次尝试就撞到一堵墙，不是判据的问题。** 装载阶段抛
`candidate_unloadable: @jit functions should be defined in a Python file`：`bind_candidate`
把候选源码 `exec` 在 `compile(source, "<candidate>", "exec")` 这个不存在的文件名上。纯 torch
候选无所谓，但 `@triton.jit` 在**装饰期**就要 `inspect.getsourcelines` 读回函数源码，而
inspect 只认真实文件。这一层本来就把 Triton 源码排在试跑探针之外
（`probe_entry` 里 `if "triton" in source: return`），也就是说它**假定** Triton 候选装得动 ——
文件名是这条链上唯一的缺口。终评候选恰好是一份 Triton 核，于是「证据、契约、L1/L2 全对」
的整链断在一个与算子质量毫不相干的地方。修法见 `12514eb`：内容寻址落盘成
`/tmp/operator-candidate-<sha16>.py`，先写临时名再 `os.replace`。副作用是回执里的报错行号
从此指向真实文件。

**修完之后的回执**（归档在 `~/op-agent-evidence/output/v09/softmax-chain-20261207-framework-20261207/`，
仓库外，含 `receipt.json` 与 `provenance.json`）：

| 事实 | 读数 |
| --- | --- |
| 状态 / 决定 | `completed` / `keep_reference`，reason `forward_regression` |
| 整层 p50 | 候选 0.05638 ms vs 参考 0.03208 ms ⇒ **慢 75.74%** |
| 单核 p50 | 候选 0.03558 ms vs 参考 0.01640 ms（整层变慢不是调用点接错，核本身也慢） |
| 候选进没进调用点 | `reached=true`，整层前向命中 126 次 |
| 质量 / 回退 | 逐批 `passed`（最大绝对误差 7.6e-6，atol 0.02）；回退路径 `passed` |
| 参考臂身份 | `torch.nn.functional.softmax`，与冻结 `baseline` 一致 |
| 测量有效性 | `valid`，`can_gate=true`，`block_interleaved`，窗口 `6fe487dd8d0a`，60 样本 / 3 块交错，噪声带 0.1%，同卡配对 |
| 下一步 | `optimize`（账本 `expired=true`，`remaining_verifications=2`） |

**口径**：L1/L2 复用终评那一轮，本次没有重验算子级正确性。§13.2.1 那条 1.51× 的 L3 读数
因为 `validity=uninformative`（launch 地板占 73.7%）**只作诊断**，不进任何采用结论；这也正是
它在框架层站不住的原因 —— 换成交错测量、把整层算进去之后，候选在 1.024k 列的小形状上是
**更慢**的，两次读数描述的不是同一件事（一个是派发开销的地板，一个是端到端）。

**⚠️ 2026-12-07 更正**：本节报的「慢 75.74%」少算了一次输入投影，诚实读数是 −48.57%，见 [§13.2.8](#1328-2026-12-07-更正整层读数以前少算了一次投影)。

**边界，不许外推**：共享卡不是独占读数（交错测量把邻居影响摊到两臂，窗口判 valid 只说明
「这一档可比」，不说明「卡是干净的」）；整层读数只覆盖输入清单里那一组配置
（rows=512、embed=512、classes=1024、fp16）；只补测了第 2 轮终评证据，第 1 轮探索轮没做框架
验收；原任务账本未写回，`journal.jsonl` 跑前跑后同为 `5dd6433d…`（任务已封账，
`_journal_decision` 对 `closed` 阶段按设计不追加）。归档目录里的 `provenance.json` 记了
上面每一个哈希与远端路径。[框架验收入口](../../operator_agent/app/framework_accept.py) ·
[装载修复](../../benchmarks/drivers/framework/v09_from_run.py)

### 13.2.3 2026-12-07 收口：驱动入包 + 软清单入库（P2④）

§13.2.2 证明了链条能跑，但跑法是**手工**的：`git archive` 出代码树、把证据目录拷过去、
用 `PYTHONPATH` 指过去。发行版里的 `operator_framework_accept` 仍然是死的 ——
测量驱动住在 `benchmarks/`，那是研究场（142 个平铺脚本、几十 MB 输入清单，被
`MANIFEST.in` prune、也不在 `packages.find` 里），所以**装出来的包**里这个工具永远回
`framework_driver_unavailable`。一个只在仓库树里存在的能力，不能算产品能力。

这次把它拆成两半做完：

| 动作 | 结果 |
| --- | --- |
| 驱动搬进包 | `next_action` / `model_forward` / `from_run` 与三个适配器（含共用的 `compare`）落进 `operator_agent/framework/`，成第六个层目录 |
| 老路径留壳 | `benchmarks/drivers/framework/*`、`benchmarks/drivers/v09_model_forward.py`、`benchmarks/drivers/adapters/*.py` 全部改成纯转发（PEP 562 `__getattr__`），实现只有一份 |
| torch 降级 | `[project.optional-dependencies] framework = ["torch>=2.0"]`；缺它回 `framework_runtime_unavailable` 并说明装什么，**不**混进 `framework_execution_failed` |
| 清单入库 | `benchmarks/drivers/adapters/softmax_head-inputs.json`（10 MB）入库，`sha256 = 947bf16e…`，与契约 `0f06d2ed…` 的 `inputs_sha256` 逐字相同 |

**老路径为什么不能删。** `contract.json` 的 `framework_accept.adapter` 冻结的是
`benchmarks.drivers.adapters.<name>:make` 这样的字符串，而它**进契约哈希**。删了壳，
已冻结的契约在仓库树里也解析不了 —— 那不是清理，是把判据弄坏。所以规则是：
**实现只允许一份（包里），路径作为身份保留（壳）**；新契约写
`operator_agent.framework.adapters.<name>:make`。

**torch 为什么做成 extra 而不是硬依赖。** 控制面（prepare / verify 的判定、账本、
账本绑定）是零第三方依赖的，这是 `pyproject` 里写着的承诺。硬依赖会让
`import operator_agent` 在一个没有 GPU 栈的机器上就要求 4.7 GB（H20 上 `torch` 1.2 GB +
`nvidia-*` 3.5 GB），而其中绝大多数能力并不需要它。缺 torch 与「装了但跑不了」
（CPU-only 构建分配 CUDA 张量 → `AssertionError`）是**两件事**，修复动作不同，所以是两个 code。

**软清单为什么进仓库而不是进包。** 它是任务材料，不是代码：`inputs_sha256` 进契约哈希，
所以复现一份回执必须有**逐字节相同**的这份文件。它不进 wheel（10 MB），也不进 sdist
（`MANIFEST.in` 已 `prune benchmarks`），只留在仓库里给「照着回执复算」用。
新任务不必再这样：`model_forward._materialise` 支持 `{shape, dtype, seed}` 的生成规格，
清单可以只有几 KB —— 但**已冻结的那份不能改写**，改字节等于换判据。

**当时没做的事**（已在 §13.2.5 补上）：本轮只在 CPU 上验过发行路径（`tests/unit/v09` 与
`tests/hygiene` 全绿、`framework_runtime_unavailable` 有专门用例），没有真的装 wheel
之后跑一次真卡测量 —— 那一刻「装出来的包能跑通 H20」还是推断。

### 13.2.4 2026-12-07 追记：封账排在框架验收之前

§13.2.2 的回执里，账本最后一条是 `task_closed`（`reason=host_closed_final_verification`）。
当时把它记成「任务已封账，所以决定没入账」。追下去发现这不是个案，是**顺序**：

- `host_task_budget.py` 把 `terminal` 定成 `phase in ('final_complete','final_failed','exhausted')`
  —— **终评一完成就算 terminal**；
- 插件在下一次请求看到 `terminal` 就把相位切 `discussion` 并写 `task_closed`；
- 而设计里的链是 `prepare → verify → 独立终评 → 框架验收`，最后一步**排在终评之后**；
- `_journal_decision` 对 `closed` 按设计跳过（`test_a_closed_task_is_not_journaled_but_accept_still_returns` 钉着这条）。

合起来：**框架决定能不能进账本，取决于它是不是和终评同一轮调用的**。同一轮里
`turnRunning` 还是 true，不封账，能入账；跨轮就封了。这个条件没写在任何地方，而断连、
重启、轮次上限都能把它跨过去 —— 2026-12-07 那次正是跨过去了（两次
`operator_framework_accept` 撞上 `MCP connection closed`，等再验时账本已经封了）。

代价是具体的：`latest_framework_decision` 读回 `None`，resume 那一格是空的。也就是说
「框架回执入账本、resume 能回流结论」这句话，**在跨轮时序下不成立**。

**这次做的一半（记录式）。** `task_journal.closure_facts(run)` 在封账时补两格：

| 字段 | 含义 |
| --- | --- |
| `framework_expected` | 契约的 `framework_accept` 块声明了 ⇒ `True`。没声明 / 目录里没契约 ⇒ 不写这两格 |
| `framework_decision` | 实际入账的决定值；该有而没有 ⇒ 显式 `None`（有决定时另带 `framework_verification_round` / `framework_source_hash`） |

于是缺口从一个**静默的不一致**变成账本里可查的一行：拿到 run 目录的人能分辨「这条流没走
框架验收」和「走了但没记上」。它不替谁补决定，也不改判据 —— 写者显式给了就以写者为准。
对 2026-12-07 那份真实证据，`closure_facts` 现在算出来是
`{'framework_expected': True, 'framework_decision': None}`。

**这次没做的一半（顺延封账）。** 真正对的修法是：契约声明了 `framework_accept` 的任务，
终评后**不立刻封账**，等到「框架决定入账」或「到点 / 额度耗尽 / 轮次结束」再封。它要同时改
JS 的封账条件与 Python 的 `terminal` 语义，还要说清多开那一段的预算暴露面 —— 那是独立一轮，
不该混在这次里。`closure_facts` 就是那一轮要读的钩子。

### 13.2.5 2026-12-07 补完：装出来的包在真卡上跑通

§13.2.3 记成「推断」的那一步做完了。做法是让**仓库树彻底不参与**：从 `82c2be3` 的
`git archive` 在临时目录构建 wheel，`pip install --target` 到一个隔离目录，`PYTHONPATH`
只指它，工作目录在仓库树外，torch/triton 由 H20 上那套同版本 venv 提供。

| 事实 | 读数 |
| --- | --- |
| 身份 | `operator_agent.__file__` 落在安装目录（`instroot`），不是仓库树；`from_instroot=true` |
| 证据绑定 | `load_candidate` 三道核对通过：`d9b40dda…` / `0f06d2ed…` / L1✅ L2✅ |
| 测量 | 与 `accept()` **同一个驱动、同一组参数**（warmup 5 / repeat 30 / min 1），adapter 用包内路径 `operator_agent.framework.adapters.softmax_head:make` |
| 决定 | `keep_reference` / `forward_regression`，整层 p50 慢 **73.43%** |
| 调用点 | `reached=true`，整层前向命中 126 次 |
| 质量 / 回退 | 逐批 passed（最大绝对误差 7.6e-6）；回退 passed |
| 参考臂身份 | `torch.nn.functional.softmax` |
| 测量有效性 | `valid`，`block_interleaved`，窗口 `9be0ecdc7b2e`，两臂同窗，60 样本 |
| 输入清单 | `947bf16e…`，与契约声明一致 |

与 §13.2.2 那次（仓库树、`−75.74%`、窗口 `6fe487dd8d0a`）同向、同量级。**两次读数不相互
比较**：不同窗口、共享卡、中间隔了四小时，邻居不同。这里只说方向与量级一致，具体几个
百分点跑一次变一次 —— 这正是交错测量要按窗口记账的原因。

**⚠️ 2026-12-07 更正**：本节的 −73.43% 同样少算了一次投影，诚实读数是 −48.57%，见 §13.2.8。

**边界，一并记。** 用**老契约冻结的** adapter 字符串再走一次 `accept()`，在纯安装环境里
得到 `framework_execution_failed: No module named 'benchmarks.drivers'`。这不是这次的失败：
2026-12-07 之前的契约把 `benchmarks.drivers.adapters.…:make` 写进了契约 hash，那个模块只
存在于仓库树。所以口径是 —— **wheel 是运行物，仓库树是档案**：老回执要复现就回仓库树，
新任务写包内路径。这也意味着这次没有覆盖 `accept()` 里「冻结判据逐字段比对」那一段（它需要
一份声明了包内 adapter 的新契约，即一次新的 prepare）；本次没开新任务。

归档（含 wheel 哈希、隔离方式、三段步骤的原始回执）在
`~/op-agent-evidence/output/v09/softmax-chain-20261207-installed-20261207/`。

### 13.2.6 2026-12-07 顺延封账：让「该有而没记上」变成「根本不会发生」

§13.2.4 用封账事实把缺口记成了一行。这一节把它关掉：**契约声明了框架验收的任务，
终评完成不再是封账条件**。

三处改动，判据只有一处：

| 位置 | 改动 |
| --- | --- |
| `host_task_budget._snapshot` | `terminal` 在 `final_complete` 且「契约声明了 `framework_accept`、账本里还没有它的决定」时为 `false`，并带 `terminal_deferred='framework_accept_pending'` |
| `host-model-budget.taskState` | 终态**以预算快照为准**（`task.terminal`），不再从 `final` 记录自己推一遍；旧账本没有这一格时才退回本地推断 |
| `hitl_tools` 的剖析守卫 | `terminal or terminal_deferred` 都算终态 —— 行为与改动前逐字不变（终评跑完就没有「开发中的候选」可剖了） |

JS 那处不是锦上添花：改之前**有两处**各自推终态，夹具里只要有一条 `completed` 的 `final`
记录，宿主就照样封账 —— 撤掉这条改动，顺延用例当场变红（已验证）。

**预算暴露面（这是唯一需要论证的地方）**：顺延期间 `phase` 停在 `final_complete`、
`development_closed` 为真，于是 `can_reserve_exploration` 与 `can_reserve_final` 都是假 ——
**不会多出一次验证**。多出来的只是「这条流还没封账」的相位与时间，而它由三样东西兜底：
框架决定入账、截止时间到点、模型额度耗尽。三者任一发生就回到终态。

**兜底仍然在**：如果模型再也不回来、时间耗到截止，账本照样封，`closure_facts`
照 §13.2.4 记 `framework_expected=true / framework_decision=null`。也就是说这次改的是
「常态下不会发生」，不是「删掉了缺口记录」。

**验证**：Python 5 条（顺延发生 / 不多开额度 / 决定入账后立刻终态 / 没声明不拖长 /
终评失败不等框架验收）+ JS 2 条（快照说顺延就不封账、快照说终态就封账）。两条改动各自
撤掉都会让用例变红。对 2026-12-07 那份真实证据，`_framework_pending` 现在算出 `True`
——它当时确实该等。

**边界**：这只覆盖 `final_complete`（终评失败没有可验收的候选，等它没意义）。另外它把
「任务活儿干完了但还没封账」这段时间拉长了，最长到任务的墙钟截止（默认 600s）——
那段时间里会话仍处于 active 相位。

### 13.2.7 2026-12-07 框架层量具：从「写死未确立」改成「采到什么说什么」

`_measurement_block` 里原来有一行字面量：

```python
gauges_not_established=['launch_floor', 'gpu_util_contamination',
                        'sm_clock_drift', 'noise_preflight']
```

四个名字写死在代码里，于是**「没采」与「采了但正常」在回执里分不开** —— 而前一晚那条
1.51× 的 L3 恰恰是 launch 地板占 73.7% 的读数。框架层当时对这件事一无所知，只把它列进
「未确立」。这次把三个能采的接上，名单改成由观测推出：

| 量具 | 怎么采 | 缺了怎么写 |
| --- | --- | --- |
| `launch_floor` | 进程内 200 次极小 CUDA op 摊薄派发成本（`in_process_torch_min_op`） | 设备索引未知 / CPU |
| `gpu_util_contamination` | 窗口**之前** `nvidia-smi utilization.gpu` | 同上 |
| `sm_clock_drift` | 窗口前后各采一次 `clocks.sm` | 同上 |
| `noise_preflight` | **不采**，且写明为什么：同窗成对离散度回答的是「这扇窗里能分辨多少」，不是「这台机器平时多吵」 | 恒在名单里，理由进回执 |

采到的值不是只躺在回执里：`_assess_summary` 把它们喂进 `measurement.assess`，与算子级
**同一条**规则判定（地板 >10% ⇒ degraded，>30% ⇒ uninformative；util 污染 ⇒ degraded）。

**真机效果（同一份证据、同一组参数、装出来的 wheel）**：

| | 接线前 | 接线后 |
| --- | --- | --- |
| 档位 | `valid` | **`degraded`** |
| 可分辨带宽 | 0.1% | **0.4%** |
| 理由 | — | `launch 地板占实测时间 12.2% (> 10%)` |
| 未确立 | 四项（写死） | 一项（`noise_preflight`，带理由） |

也就是说：核 p50 35.9 µs 里有 4.67 µs 是派发地板，前一份回执没观测到这件事。决定仍是
`keep_reference`（DEGRADED 仍可判），但带宽随档位从 0.1% 放宽到 0.4% —— 判据表被真的
消费了，不是只改回执里的一个字符串。

**边界**：`launch_floor` 是**进程内最小 torch op 的摊薄派发成本**，与算子级远端 runner
那套按真核标定的地板不是同一个量具，回执用 `launch_floor_source` 标明来源；
`nvidia-smi` 不认 `CUDA_VISIBLE_DEVICES`，所以只在「单卡可见且是数字」时采（本仓真机
跑法就是 `CUDA_VISIBLE_DEVICES=7`），多卡可见或指不明时留 `None` 而不是猜。

归档：`~/op-agent-evidence/output/v09/softmax-chain-20261207-gauges-20261207/`。

### 13.2.8 2026-12-07 更正：整层读数以前少算了一次投影

外部评审逐条报出六个缺陷，核实**六条都存在**。前四条当场修完，其中两条直接改变了
§13.2.2 与 §13.2.5 的结论 —— 那条「整层慢 73%~76%」**撤回**。

**缺陷一：`forward()` 复用单核阶段的投影缓存。** 两个适配器都把 Q/K/V（或 logits）按
`id(batch)` 缓存，缓存是 `kernel()` 阶段填的，于是「整层前向」那几十次计时里输入投影
一次都没跑。实测：一次成对测量里 forward 被调 14 次、投影只执行 **2** 次（每臂一次，
都在 kernel 阶段）。两臂都少算同一项，比值还有意义，但 `forward_p50` 这个名字是错的。

**缺陷二（修一才露出来）：输入在计时窗口里被搬了一遍。** `_materialise` 在 CPU 上造张量，
适配器每次 `as_tensor(device=cuda)` 都搬一次 512×1024 fp16 —— 约 **9 ms/次**。以前被投影
缓存挡着，投影补上之后它立刻主导读数（离散度只有 2.8%，不是卡的抖动）。

同一份证据、同一组参数，三个数字：

| 阶段 | forward p50（候选 vs 参考） | 整层增益 | 错在哪 |
| --- | --- | --- | --- |
| §13.2.2 / §13.2.5 报的 | 0.0564 / 0.0321 ms | −73.4% | 只量了 softmax + 输出投影 |
| 只修投影 | 9.2133 / 9.1209 ms | −1.01% | 每次调用一次 H2D，把两臂一起淹了 |
| 投影 + 驻留都修 | 0.0859 / 0.0578 ms | −48.57% | 暖机遍数还没修（见下） |
| **再加上暖机按声明跑满（最终口径）** | **0.0835 / 0.0546 ms** | **−53.01%** | — |

决定没变（`keep_reference` / `forward_regression`），但**幅度**从 73% 落到 53%。口径也
变了并写在这里：现在量的是「给定**驻留**输入的整层」，不含 H2D —— 与算子级 L3 一致。

**第三处计时缺陷：暖机遍数。** 声明 `warmup=5`，实际是 `batches[:max(1, warmup)]` ——
2 个 batch 上只暖 2 次，`warmup=0` 还偷偷暖 1 次。回执里写的协议和实际做的不是一回事。
修成「遍数」之后同一份证据又变了 4.4 个百分点（−48.57% → −53.01%），说明暖机不足
会把参考臂的读数拖高。

**另外两条也当场修了：**

| 缺陷 | 修法 |
| --- | --- |
| 异常映射按类型枚举，漏一个就打穿 MCP（`AttributeError` 实测让进程退出、后续 `ping` 无响应） | `accept()` 改成兜底 `except Exception`，只保留 `ToolError` 与「缺 torch」两个专门分支 |
| CLI 自己拼一条链，`_check_framework_contract` 只有 MCP 会调（同一份冻结门槛 2%，MCP 拒判、CLI 照样出决定） | CLI 走 `accept()`，判据只有一个执行点 |
| 检查读一遍、驱动再读一遍输入清单（TOCTOU；实测检查时 `12f3c278…`、测量时 `b57f2977…`） | 清单只读一次，同一份字节既进哈希也进测量 |
| 适配器 `synchronize()` 不带设备、设备身份读 `current_device()` | 同步传自己的 device；身份优先读适配器声明的索引（`index_source` 进回执） |

**没修的，留档**：终评/框架决定/封账没有绑定到同一候选（决定可以来自第 1 轮、终评在第 3 轮，
两者不被比对），以及 `next_action` 不读 `can_reserve_*`（任务已不能探索，回执仍可建议
`optimize`）。这两条要动任务状态机，单独一轮。

归档：`~/op-agent-evidence/output/v09/softmax-chain-20261207-honest-layer-20261207/`
（含修正后与「只修投影」两份回执，三个数字可逐项复核）。

### 13.2.9 2026-12-07 补：顺延封账在生产里是空的（以及三处小缺陷）

上一版 §13.2.6 的顺延封账**只在单测夹具里生效**。核实后发现：`terminal` 与
`terminal_deferred` 是 `snapshot()` **现算**的，从不写进账本；账本 `budget.host_task`
里只有内部状态（`records` / `started_epoch` …）。DSH 侧 `readHostTask` 读的正是账本，
读不到那两格就退回旧逻辑（有 `final` 记录即终态）—— 于是「顺延」被绕过，任务照封。

| 缺陷 | 修法 |
| --- | --- |
| 终态判断不落盘 | `_write_state` 带上 `derived`（phase / terminal / terminal_deferred / expired），与 `snapshot()` 同源；框架决定入账的**同一条事件**里带上刷新后的预算快照（否则决定写进去了、终态还停在上一份，没有谁会写下一个） |
| 决定可以不认候选 | `_framework_pending` 现在要求决定的 `source_hash` 等于**终评那份**候选；`insufficient_evidence` 不算「走完了」（下一步是重测，任务得开着） |
| 等验收时 `resume` 说「停止」 | 新增 `next_action='run_framework_accept'` 分支 —— 以前落到 `report_stopped`，把「还差最后一步」说成「结束了」 |
| 缺身份项被算成「可比」 | `_performance_comparable` 要求身份项**都在**；`_l3_comparison` 的 `is_current_best` 也只在可比时置真。实测复现过：两条只有延迟的裸记录算出「改善 50%」 |
| CPU 适配器被记成卡 0 | `_declared_device_kind` 先问适配器声明的设备类别；声明的 CPU 不被 GPU 主机带偏 |

**没修的两条**，一并留档：SM 时钟采到了但不参与判定（1800→900 MHz 仍判 `valid`），
以及框架验收仍在 MCP 主进程同步执行、没接长工具的取消/超时。前者要定义漂移阈值，
后者要改执行位置，都是独立一轮。

### 13.2.10 2026-12-07 收口：一个 Softmax · 一张 H20 · 一条真实工具面

上一轮（§13.2.9）之后还剩两处连接没接上，且那个 DSH 会话在补它们的中途断了 ——
不是判据的问题，是会话上下文涨到 524k tokens 后，每次请求都把整份 prompt 重发一遍，
私有 MaaS 部署的 TPM 接不住，5 次重试全返回 `Throttling.ResourceExhausted`。这一轮换个
会话接着做，改的是两处代码，然后用**真实工具面**从头跑一遍。

| # | 缺口 | 修法 |
| --- | --- | --- |
| 1 | 决定写进账本了，终态仍停在「待验收」 | `journal_body(pending_decision=…)`：用**即将写入的那条决定**算终态，决定与终态落在同一条事件里（`_journal_decision` 传入 decision/source_hash/round） |
| 2 | 框架验收只能在有卡的机器上跑 | 新增 `operator_agent/framework/remote.py`：代码与证据 tar 到远端、只把回执取回；判据核对全留在本地，回执回来**再核一次**源码/契约哈希（`framework_evidence_mismatch`）；`cuda_visible_devices` 显式选卡；回执里的证据路径换成本机那份，远端原文留在 `remote.reported`；远端目录名不可预测、0700、拿到回执后拆掉 |

工具面因此多了 `backend/host/user/port/key_path/work_dir/python/timeout/cuda_visible_devices`，
`--emit-manifest` 已重算（`tools_hash` `53d67720…`、`operator_framework_accept` 的
`schema_hash` `1c211726…`）。

**验收跑法**：[`benchmarks/delivery/v09_e2e_accept.py`](../../benchmarks/delivery/v09_e2e_accept.py)
（归档里 `e2e_chain.py` 是同一份流程的参数化前版本），全程走 `mcp_server._call_tool`
（与 DSH 调的是同一批处理器），测量全部 `backend=ssh` 到 `algorithm-h20`，判据与账本在
本机。每一步的回包原样落在 `steps/`。

| 项 | 值 |
| --- | --- |
| 契约 | `d9b11d81…`，`framework_accept` 块含 adapter / baseline / warmup 5 / repeat 30 / `min_forward_gain_pct` 1 / `inputs_sha256` `947bf16e…` |
| ① 声明 | 秒回；`softmax` / `fp16` / `[[512,1024]]` / `required_caps=['real_device']` |
| ② 探索轮 L2 | 105.2 s，`{L1: true, L2: true}` |
| ③ 独立终评（第 2 轮） | 113.6 s，`{L1: true, L2: true, L3: false}`，`validity=uninformative`（launch floor 占比过高，与 §13.2.1 同一现象，未修） |
| ④ 框架验收 | 8.3 s；`keep_reference`；整层 p50 `0.0764 ms`、kernel p50 `0.0355 ms`；`forward_gain_pct` **−49.08%**；`call_site.reached=true`（整层里候选被调 142 次）；两臂都记在 `cuda:0 NVIDIA H20 (visible=7)` |
| 测量有效性 | `degraded` —— 缺 `noise_preflight` 量具；不是「结论翻转」，是「这一档读数只能定性」 |
| ⑤ 封账 | 账本 `job_finished` **同一条事件**里带 `framework.decision=keep_reference` 与 `budget.host_task.terminal=true`、`terminal_deferred=null`；`resume` 读回 `report_final` / `keep_reference` / 第 2 轮 / `stop_reason=independent_final_completed` |

两个哈希在三处对得上：`inputs_sha256` 冻结契约 = 本地清单 = 远端回执；`source_hash`
`d9b40dda…` 终评与框架验收是同一份源码。**换作者/换机器都没有换尺子。**

复跑（远端入口重构后的一次独立调用，同一份证据、同一张卡）：`keep_reference`，
`−52.39%`。方向稳定，幅度在共享卡上有 ~3 pp 抖动 —— 这也正是 `noise_preflight`
该补的理由，而不是把某一次读数当结论。

归档：`~/op-agent-evidence/output/v09/softmax-chain-20261207-e2e-20261207/`
（`run/` 账本与两轮证据、`steps/` 每个工具回包、`run.log`、`summary.json`）。

**这轮没做的，一并留档**：

1. `degraded` 挡住的是「幅度进性能结论」，不是「方向」；要升 `valid` 得先建噪声量具
   （`operator_prepare(preflight_receipt=…)`），那是另一步。
2. 整链脚本走的是 `_call_tool` 这批处理器，**不是** GUI 里那个长连 MCP 进程 ——
   后者要重启才会拿到新 schema。manifest 已重算，但「GUI 内加载」仍是第 13 节那条
   待办。
3. L3 仍 `uninformative`，与 §13.2.1 同源，未修。
4. 框架验收仍在调用方进程里同步等待（远端跑完才返回），没接长工具的取消/超时。

## 14. DSH 入口验收（命令行侧，已实测）

用 profile 里配置的同一个启动器（`integrations/dsh-operator/bin/operator-agent`）跑：

| 步骤 | 结果 |
| --- | --- |
| `capabilities` | `0.7.2` / 契约 `20` / 后端 `mock/local/ssh` 均 wired |
| `repro-budget` | 报「invalid choice」—— 这是**预期**：该子命令属于 kernel-repro 树（PR3），不在 v0.9 |
| `prepare --operator relu --precision fp32 --shapes 1024,1024 --hardware mock_gpu` | 成功，写出声明 JSON |
| `verify --backend mock --code <relu>` | `ok: true`，`eligibility` 五项全 true（`can_verdict/can_tune/can_persist/can_report/can_count_progress`），`passed: false` |

两点值得记：

1. **`eligibility` 全 true** 说明去掉 `REAL_DEVICE` 之后，mock 路径**没有**被打成
   uninformative —— 那处改动没有破坏 mock 的验证能力（这是它最需要被验证的副作用）。
2. `passed: false` 的具体原因在 `levels` 里（本轮未展开）；对入口验收而言，`ok: true`
   与资格位成立已足够证明「工具面能执行，不只是能列出」。

仍未完成的是 **GUI 内加载**（长连进程需重启），见第 13 节。

## 15. 开发投入（路线图要求与 kernel/端到端分开报）

| 项 | 数值 |
| --- | --- |
| 新增手写代码 | 263 行（适配器 118 + 边界探针 72 + 回归检查 73） |
| 新增文档 | 503 行（验收记录 212 + 一页摘要 42 + 债务清单 249） |
| 提交数（本项） | 24 |
| 生成物（不计入手写量） | 两份验收回执 + 一份输入清单（65k 元素级张量，由脚本生成） |
| 产品代码改动 | 2 处：`mock_gpu` 内核落盘加载（修 triton 3.x `exec` 限制）、`mock_gpu` 不再声明 `REAL_DEVICE` |
| 未改动 | 模型、框架、候选核源码 —— 接入是**旁路**的（`set_implementation` 保留切回） |

口径说明：这是**接入与验收**的投入，不含算子本身的开发成本（那部分由 v0.9 的算子闭环产生）。
把三者并列时应当强调：**接入只需约 260 行旁路代码，候选核本身没有改动**——这正是"插件化接入"的价值主张，
但它**没有**在本季兑现性能（见第 4/5 节：候选核比 SDPA 慢 1.4–1.75×）。
