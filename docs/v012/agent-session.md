# v0.12 · Qwen3 RMSNorm 自主优化会话

2026-12-13 · [P0 数值回归与修复](repair/README.md) · [原生推理基线](README.md) · [手写融合实验](rmsnorm.md)

这一轮把 Qwen3-1.7B 的真实 RMSNorm 交给 Agent：从真实激活出发，由模型独立写 Triton 核，
宿主负责 L1/L2/L3 判定与封账。第一次会话里 L3 的读数被判定层拒收；本文记的是**为什么被拒、
换成什么形状之后读数可用**、以及最终那个核在整模上的位置。

---

## 1. 计时形状：为什么 decode 的 (1, 2048) 量不动

L3 判定里的 launch 占比是 `地板 / (地板 + 净执行时间)`（`operator_agent/decide/measurement.py`
的 `launch_dominance`）。H20 的地板是 `hardware_caps` 里的常量 **20.24 µs**（空闲卡、
event 窗口、不冲刷口径），门槛 30% ⇒ 候选净执行时间必须 ≥ 约 47 µs，否则读数被判
`uninformative`，`can_gate` 全 false，处方退化成 `hold_for_measurement`。

decode 侧的一次 RMSNorm 只有 (1, 2048) = 8 KB，实测净执行 6.0 µs ⇒ 地板占 **77.2%**，
判定拒收。此时核本身并不慢：同一轮 L3 里候选是基线的 **3.84×**（0.005984 ms vs 0.022976 ms），
被拒的原因是**量具**而不是核。

### 1.1 形状探针

在 H20（GPU 2，UUID `GPU-13c6c4b4-…`）上，用**生产 runner 自己的** `_timed_runs` /
`_resolve_counts`（CUDA event + 256 MiB L2 冲刷、时间预算折算轮数）测候选核与 PyTorch
eager 基线，候选是上一轮 Agent 实际写出的那个 Triton 核：

| 形状 | 候选 µs | eager µs | 加速比 | 地板占比（对 20.24 µs） | 判定 |
| --- | ---: | ---: | ---: | ---: | --- |
| (1, 2048) | 6.02 | 22.53 | 3.74× | 0.771 | 拒收 |
| (1024, 2048) | 9.22 | 55.65 | 6.04× | 0.687 | 拒收 |
| (8192, 2048) | 29.31 | 338.14 | 11.54× | 0.409 | 拒收 |
| (16384, 2048) | 51.84 | 646.05 | 12.46× | 0.281 | 勉强可用 |
| **(32768, 2048)** | **98.66** | **1253.09** | **12.70×** | **0.170** | **可用** |

取 (32768, 2048) 而不是 (16384, 2048)：门槛是双向的——净执行低于 47 µs 会被拒，
而 (16384, 2048) 的 51.8 µs 只高出 10%，**一个更快的核反而会被拒**；(32768, 2048) 有两倍余量。

该形状是真实负载：32768-token prefill 时 layer 0 `input_layernorm` 的输入，
Qwen3-1.7B 的 `max_position_embeddings` 是 40960，32768 在模型能力范围内。

探针脚本入库后用同一套代码复跑了一次（[复跑记录](l3-shape-probe-rerun.json)）：
各形状的净执行相差 1%–2%（(32768,2048) 两次都是 98.66 µs、占比都是 0.1702），
地板占比这一栏的结论不受跑间浮动影响。

⚠️ 表里的「地板占比」一栏对的是生产实际用的 **20.24 µs 常量**。同一时刻在这张卡上
实测的空闲派发地板约 12.35 µs（比常量低），但生产 L3 在没有显式启用版本化 CUDA 量具
时读的是常量，所以判定按 20.24 算——**不能**拿实测的那个更小的数去解释判定结果。
探针 JSON 里的 `dominance_flush` 一栏是无效的（那一轮测量没有真的冲 L2），
只有 `dominance_legacy` 可用。

### 1.2 采集

用 `benchmarks/experiments/v012/export_prefill.py` 在 H20 上跑一次 32768-token prefill，
hook 住首层 `input_layernorm` 的输入，落成无损 int16 文件
`32768x2048.bf16`（134,221,824 字节 = (32768+1)×2048×2，X 与 weight 连续存放）。
`benchmarks/experiments/v012/` 下的脚本按层取第一份，其余层留作独立回放。

---

## 2. 改了哪些地方

| 位置 | 改动 |
| --- | --- |
| `operator_agent/decide/bench_cases.py` | `QWEN_SHAPES` 增加 (32768, 2048)；`_rms_capture` 改成流式算 SHA-256，不再为了建 case 把 134 MB 读进内存 |
| `operator_agent/app/hitl_tools.py` | `build_task` 的计时用例锁从「必须是 (1,2048)」放宽成「必须是 `QWEN_SHAPES` 里的某一个」，其余仍然关闭 |
| `benchmarks/delivery/dsh_kernelbench.py` | 声明 `shapes=[[32768, 2048]]`；提示词里的形状清单与「L3 只测」同步；单次模型输出上限 8192 → 16384，总预留 163840 → 327680 |
| `tests/unit/v012/test_qwen_capture.py` | 正确性套件 6 → 7 例；新增一条「大形状可作计时用例」的用例 |

单次模型输出上限这一处不是形状问题：前两次会话（`c1`/`c2`）的最后一回合都以
`turn_end reason=max-tokens` 收场，模型单步 thinking 就吃光 8192 个输出 token，
回合被截断、DSH 判定「没有交付」、进程 exit 1——两次会话里触顶的那一步，
`outputTokens` 都恰好是 8192。提到 16384 之后，会话 c3 的十步里单步输出最大 1376
（合计 4378），没有再触顶。⚠️ 这一轮同时改了提示词与形状，所以这是 n=1 的对照，
**不能**把「不再触顶」归因到上限本身。

---

## 3. 会话 c3

`debug/v012/c3`（本地产物，未入库）· DSH + GLM-5.3-Flash · H20 GPU 2 ·
10 个模型步 · 245.95 s · exit 0。

**9 次工具调用，8 次完成、1 次被门禁拒收**：

| # | 工具 | 结果 |
| ---: | --- | --- |
| 1 | `operator_resume` | 恢复任务，读到 5 次验证 / 20 次模型调用 / 2400 s 墙钟 |
| 2 | `operator_context(generate)` | 取契约与诊断 |
| 3 | `operator_verify` | 第一个候选，L1/L2/L3 全过 |
| 4 | `operator_context(optimize, round=1)` | 取第 1 轮决策 |
| 5 | `operator_context(登记实验)` | **被拒**：`metric_prediction.metric` 必须是 NCU 指标，模型填的是 `median_time_ms` |
| 6 | `operator_context(登记实验)` | 改填 `dram_throughput_pct`，登记成功（实验 `f511b537`） |
| 7 | `operator_verify` | 单变量改动（`num_warps` 4 → 8） |
| 8 | `operator_verify(code_file=round-1 源码, final)` | 独立终评 |
| 9 | `operator_resume` | 封账核对 |

### 3.1 三轮判定

| 轮次 | 源码 | L1/L2/L3 | 净执行 | 加速比 | 地板占比 | 带宽利用率 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | 基础版 | ✅✅✅ | 0.08032 ms | 15.61× | 0.201 | 83.6% |
| 2 | `num_warps=8` | ✅✅✅ | 0.09722 ms | 12.91× | 0.172 | 69.0% |
| 3 | **终评，回退到第 1 轮源码** | ✅✅✅ | 0.08050 ms | 15.59× | 0.201 | 83.4% |

**预登记的假设被测量证伪**：模型登记「8 warps 提高 DRAM 吞吐」，L3 读回带宽利用率从
83.6% 降到 69.0%、时间变慢 21%，模型据此回退到第 1 轮源码并原样提交终评。
终评与第 1 轮是同一份源码（hash `16912e2e…`），独立复测 15.585× vs 15.609×，差 0.15%。

L2 侧 7 个真实形状全部远程全量比对通过：6 个 case 最大误差 `0.00e+00`（逐位一致），
(8192,128) 为 `1.56e-02`，在 atol=1e-3 / rtol=1e-2 的 AND 判据下通过。

### 3.2 这一轮**没有**闭合的东西

- **第八环（计数器复核）无法闭合**：本任务按设计关闭 profiler
  （`OPERATOR_AGENT_EXPERIMENT_NO_PROFILE=1`），登记的 `dram_throughput_pct` 预测没有
  父子计数器报告可比，只有 L3 独立计时与带宽利用率可以证伪它。
- **`formal_delivery` 仍 pending**，reason = `final_l3_not_valid_or_not_persistable`：
  L3 判定可用且通过，但档位是 `degraded`（地板占 20.1% > 10%，且卡与 4 个其他进程共享、
  怀疑有干扰进程），按现行规则不得作为「可持久化提升」入账。**这不是正确性或性能问题**。
- **5 次验证额度用了 3 次**（1 探索 + 1 探索 + 1 终评），20 次模型调用用了 8 次，
  墙钟 ~221 s / 2400 s。

---

## 4. 三方对比：native / manual / agent

把封存候选（`16912e2e…`）放进整模，和手写融合核、原生 PyTorch 三臂对照。
`benchmarks/experiments/v012/compare_rms.py`，每档将三个实现的六种排列各运行两遍，共 12 组配对。

### 4.1 整模时间（ms 中位数）

| 输入长度 | 阶段 | 原生 | 手写融合 | Agent 候选 | 手写 vs 原生 | Agent vs 原生 | Agent vs 手写 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | Prefill | 16.472 | 12.910 | 13.521 | −21.81%（12/12） | −17.94%（12/12） | **+4.53%（0/12）** |
| 128 | Decode/token | 15.187 | 11.431 | 12.010 | −24.66%（12/12） | −20.92%（12/12） | **+4.93%（0/12）** |
| 1024 | Prefill | 34.471 | 29.637 | 29.934 | −13.99%（12/12） | −13.12%（12/12） | **+0.97%（0/12）** |
| 1024 | Decode/token | 15.284 | 11.659 | 12.262 | −23.67%（12/12） | −19.70%（12/12） | **+5.30%（0/12）** |
| 4096 | Prefill | 132.942 | 117.602 | 119.054 | −11.51%（12/12） | −10.46%（12/12） | **+1.21%（0/12）** |
| 4096 | Decode/token | 15.224 | 11.676 | 12.287 | −23.24%（12/12） | −19.42%（12/12） | **+5.09%（0/12）** |

两个融合核都比原生快，Agent 的核每档每阶段都更快（12/12），但**每一档都慢于手写核**
（0/12 更快）。

上表是第一次运行的数字。同一候选、同一套脚本复跑一次（[复跑记录](agent-three-way-rerun.json)）：
Agent vs 原生仍是 6 个格子全部 12/12，中位数降幅 10.50%–19.78%（第一次 10.46%–20.92%）；
Agent vs 手写的配对胜数在 3 个格子里从 0/12 变成 1/12、2/12，中位数仍慢 0.97%–5.70%。
**方向不变，幅度有 1–3 个百分点的跑间浮动**——共享卡上做 12 组配对也只能到这个精度。
数值侧（逐位一致性）在两次运行里完全相同。

### 4.2 数值：逐位一致与否

独立回放 226 组真实激活（113 个模块 × prefill/decode），与 PyTorch 自己的输出逐元素比：

| 组 | 原生 | 手写融合 | Agent 候选 |
| --- | --- | --- | --- |
| prefill 开发组（3 case / 524 万元素） | 0 处不一致 | **0 处不一致** | 70 处不一致，max_abs 0.0156 |
| prefill 留出组（110 case / 2.02 亿元素） | 0 处不一致 | **0 处不一致** | 1517 处不一致，max_abs 1.0，**11/110 case 超出 rtol=0.01 / atol=0.001** |
| decode 开发组 + 留出组（113 case） | 0 处不一致 | **0 处不一致** | **0 处不一致** |

手写核与 PyTorch 逐位一致，是因为它按 PyTorch 的归约顺序实现了 2048 维的 FP32 均方
（见 `benchmarks/experiments/v012/rmsnorm.py` 的 `PREFILL` 分支）。Agent 的核用
`tl.sum` 直接归约，顺序不同 ⇒ 末位舍入可能不同。

**这个差异是数据相关还是路径相关？** 另做了一次全量逐模块扫描（227 组真实激活，
2.75 亿元素，`benchmarks/experiments/v012/probe_numeric.py`）：

| 扫描对象 | 组数 | 有位差异的组 | 位不同的元素 | 最差相对误差 |
| --- | ---: | ---: | ---: | ---: |
| decode（每模块 1 行） | 113 | **0** | 0 | 0 |
| prefill 1024-token（每模块 1024–16384 行） | 113 | **91** | 1587 / 2.076 亿元素（0.00076%） | **1.379%** |
| 32768-token 捕获 | 1 | **0** | 0 / 6711 万元素 | 0 |

结论：**同一条核路径，换一批数据就是逐位一致**（decode 全部 113 组、32768-token 捕获
全部 6711 万元素）。差异出现在 prefill 多行数据上，量级是产物幅值的百分之零点几到 1.4%，
最差一组是 `layers.25.input_layernorm`（绝对差 1.0，参考值 −72.5，相对 1.379%）。
**1.379% 高于 L2 门的 rtol=1%**，旧版回放用 `torch.allclose` 的加性判据得到 11/110 超差。按生产 L2 的 AND 判据重新回放后，实际是 28/110 超差。声明的 7 例 L2 套件按容差全部通过，其中 (8192,128) 有非零误差，所以它**通过了声明的套件，但不等于在全部真实激活上与原生逐位一致**。

放大到整模 logits（与原生逐元素比）：

| 输入长度 | 默认 SDPA：手写 / Agent | 指定数学 SDPA：手写 / Agent |
| ---: | --- | --- |
| 128 | 0 处（max 0.0） / 458 万处（max 1.5） | 0 处（max 0.0） / 456 万处（max 3.625） |
| 1024 | 337 万处（max 0.4375） / 458 万处（max 11.57） | **0 处（max 0.0）** / 463 万处（max 6.668） |
| 4096 | 398 万处（max 1.0） / 468 万处（max 4.19） | **0 处（max 0.0）** / 459 万处（max 4.625） |

指定数学 SDPA 后手写核的 logits 与原生**逐位一致**（默认 SDPA 的差异是 SDPA 后端自身的
非确定性，见 [手写融合实验](rmsnorm.md#正确性与适用范围)）；Agent 的核在两个后端下都有差异，
所以这**不是** SDPA 的锅，是归约顺序带来的数值差。贪心 token 序列三档全部一致
（`different_tokens = 0`）。

### 4.3 结论与边界

- Agent 在**没有见过手写核、也没有目标参数**的情况下，从真实激活出发独立写出的核，
  在整模上拿到 10.5%–20.9% 的时间下降，且 12/12 配对全部更快。
- 与手写核的差距是 1.0%–5.3%，方向一致（手写更快；归档那次配对胜数 0/12，
  复跑后其中三格是 1–2/12）。
- 手写核与原生逐位一致，Agent 的核在 prefill 多行数据上有末位舍入级差异
  （最差相对误差 1.379%，高于 rtol=1%），在 110 个留出 prefill 用例里有 11 个超出
  rtol=0.01 / atol=0.001 的组合容差。
  **它通过了声明的 7 例 L2 套件，但不等价于在全部真实激活上与原生逐位一致。**
- 以上只覆盖单卡、单请求、连续布局、短程生成（32 步 decode）的 Qwen3-1.7B；
  三档输入的结论不外推到长程生成、其他设备或已融合的推理框架。

---

## 5. 复现

```sh
# 1) 采 32768-token 的真实激活（需要 H20 上的模型目录）
python benchmarks/experiments/v012/export_prefill.py "$MODEL_DIR" cases 32768

# 2) 跑一次 DSH 自主会话
python -m benchmarks.delivery.dsh_kernelbench --qwen-cases "$PWD/<cases-dir>" \
  --python "$PYTHON" --plugin integrations/dsh-operator \
  --gpu-index "$GPU_INDEX" --gpu-uuid "$GPU_UUID" --output "$OUTPUT"

# 3) 三方对比（native / manual / agent）：会话目录里要有 dsh-evidence.json 与 candidate.py
python -m benchmarks.experiments.v012.three_way --session "$OUTPUT" \
  --gpu-uuid "$GPU_UUID" --model "$MODEL_DIR"

# 4) 两个真机探针（形状依据与数值结论的依据），都在卡上跑
python benchmarks/experiments/v012/probe_shape.py <candidate.py>
python benchmarks/experiments/v012/probe_numeric.py
```

复现需要的输入不在仓里：真实激活捕获（每档 100 MB 以上）与 prefill/decode 全模块
激活（`prefill.pt` / `decode.pt`）只保存在 H20 的工作目录；本地这一轮的会话产物在
`debug/v012/c3`（未入库）。

[会话证据](agent-session.json) · [形状探针](l3-shape-probe.json) · [形状探针复跑](l3-shape-probe-rerun.json) · [三方对比](agent-three-way.json) · [三方对比复跑](agent-three-way-rerun.json) · [全量数值扫描](agent-numeric-scan.json)
