# 真实调用点的前向验收（v0.9）

> **2026-12-07**：适配器的**实现**搬进了发行包 `operator_agent/framework/adapters/`，
> 这里保留同名文件只是为了**冻结的 `module:factory` 字符串**（它进契约哈希）继续可解析。
> 新契约请写 `operator_agent.framework.adapters.<name>:make`。

接入点：`torch.nn.MultiheadAttention` / `F.scaled_dot_product_attention`。
候选：仓库内已验证的 triton Flash-Attention 核（`historical_fix.kernel`）。

| 文件 | 内容 |
| --- | --- |
| ~~`sdpa_mha.py`~~ | **2026-12-07 搬进发行包**：实现现在在 `operator_agent/framework/adapters/sdpa_mha.py`，这里只剩转发壳 |
| ~~`softmax_head.py`~~ | 同上 → `operator_agent/framework/adapters/softmax_head.py` |
| ~~`compare.py`~~ | 同上 → `operator_agent/framework/adapters/compare.py` |
| `sdpa_mha.py` | 适配器（注意力）：`kernel` 只走注意力，`forward` 走整层（投影 → **可替换的 attention** → 输出投影），`kernel_quality` 比核本身，`call_counts()` 报整层里两侧的命中次数 |
| `softmax_head.py` | 适配器（分类头的 softmax）：同一份契约，`forward` = 投影 → **可替换的 softmax** → 输出投影。用来检验框架是否真的与算子无关 |
| `compare.py` | 两个适配器共用的整层比对：先判非有限值，再谈容差 |
| `sdpa_mha-inputs.json` | 冻结输入：两个 batch（N=128/256、fp16、8 头、embed 512、causal、seed 7）与回退上限 |
| `softmax_head-inputs.json` | 冻结输入：softmax 分类头（rows=512、embed=512、classes=1024、fp16、seed 7）。它的 sha256 就是契约 `0f06d2ed…` 里记的 `inputs_sha256` —— 改它就等于换判据 |
| `kernel_shape_probe.py` | 适用边界探针：同一 Q/K/V 上交错测 SDPA 与候选核，按 N 扫描 |
| `receipts/` | 验收回执（candidate / reference 各一份） |

## 结论（2026-12-05，H20 GPU 7，两次独立成对测量）

| 项 | candidate | reference(SDPA) | 比值 |
| --- | --- | --- | --- |
| kernel p50 | **0.0481 ms** | **0.0308 ms** | 1.56× |
| kernel p95 | 0.0513 ms | 0.0328 ms | |
| forward p50（整层） | **0.0969 ms** | **0.0639 ms** | **1.52×** |
| forward p95 | 0.1123 ms | 0.0766 ms | |
| 整层调用 | 126 次，`reached=true` | — | |
| 回退 | 可用，切回后逐元素一致、候选命中不再增长 | — | |

两次独立成对测量（warmup 5 / repeat 30）相对差 <2%，跑前卡上 util=0%、只有 1 个常驻进程。

**结论与 2026-12-03 相反，而且方向是对的：候选核慢 1.56×，这个慢**确实**传到了整层（1.52×）。**
不是模型变了，是**调用点变了**：

- 旧的 `forward` 走 `nn.MultiheadAttention(attn_mask=bool 上三角)`，那条路径本身就要 4 ms 量级，
  把 attention 的差异整个盖住；更关键的是**候选在整层里命中 0 次** —— 那两行 forward
  数字其实是同一份原生路径的两次测量（见下节更正）。
- 新的 `forward` 走「投影 → `is_causal` SDPA / 候选 → 输出投影」，两侧同一条路，
  差异只可能来自候选。

决策链（`decide` + `next_action`）在这两份真回执上跑出：
`keep_reference` / `forward_regression` / `optimize`（要求宿主给出可证伪的假设，
先解释慢在哪里）。

## 历史对照（2026-12-03，H20 GPU 5，旧调用点）

| 项 | candidate | reference(SDPA) |
| --- | --- | --- |
| kernel p50 | 0.047 ms | 0.031 ms |
| kernel p95 | 0.052 ms | 0.034 ms |
| forward p50（整层） | 4.024 ms | 4.094 ms |
| kernel 级质量 | max_abs ≤1.22e-4，0 坏点 | 同 |
| 回退 | 可用，切回后一致 | — |

⚠️ **上表的两行 forward 读数不能用于「候选对整层的影响」。** 当时适配器的 `forward()`
直接调 `self.mha(...)`，候选核在整层里命中 **0** 次 —— 4.024 / 4.094 ms 是同一份原生
路径的两次测量，两边相同是因为它们本来就是同一件事。CPU 探针当时复现为
`kernel()` 命中 1 次、`forward()` 命中 0 次、整层输出与参考逐元素相同。kernel 那两行
与边界探针不受影响（单核路径，候选确实跑过）。

## 复跑

```bash
CUDA_VISIBLE_DEVICES=5 python3 -m benchmarks.drivers.v09_model_forward \
  --adapter benchmarks.drivers.adapters.sdpa_mha:make \
  --inputs benchmarks/drivers/adapters/sdpa_mha-inputs.json \
  --impl candidate --warmup 5 --repeat 30 --check-fallback --out /tmp/out.json
```

**必须选空闲卡**：GPU 7 上实测时被他人占用 91%，同一形状两次读数相差 8 倍，那样的数不能用。

## 整链在真机上跑通（2026-12-05，H20 GPU 7）

一条完整的任务链路，全部由本仓的工具产出与消费：

| 步骤 | 入口 | 结果 |
| --- | --- | --- |
| 1. 声明并冻结 | `operator_prepare`（softmax / fp16 / `(8192, 1024)`） | 契约 `eb83d779…` |
| 2. 算子级验证 | `operator_verify(backend=ssh, host=h20, stop_after=L2)` | 第 2 轮 L2 通过 |
| 3. 独立终评 | `operator_verify(verification_purpose=final)` | 第 3 轮 L1/L2/L3 通过，`phase=final_complete` |
| 4. 框架验收 | `operator_framework_accept(run_dir, 3, …)`（或 CLI） | 见下 |

第 4 步在 H20 上的实测（`receipts/framework-decision-softmax-20261205-h20.json`）：

| 项 | candidate（手写 softmax） | reference（torch softmax） |
| --- | --- | --- |
| 整层调用 | **23 次，`reached=true`** | — |
| kernel p50 | 0.1173 ms | 0.0351 ms |
| forward p50 | 0.2553 ms | 0.1731 ms |
| 逐批质量 | 通过，0 坏点 | — |

**决定：`keep_reference` / `forward_regression` / `optimize`。** 手写的 `max-exp-sum`
在 1024 类上比 torch 的融合 softmax 慢 3.3×，这个慢传到了整层（+47%）。

这一条同时验了三件事：证据绑定（源码哈希 `6ec3e439…`、契约哈希与 run 目录一致）、
**候选真的进了调用点**（23 次命中，参考侧 0 次）、以及决定链在真数据上给出可执行结论。

⚠️ 一个真实踩到的坑：第一次跑 `verify` 时反作弊直接拒了 `F.softmax`（原生算子回退），
改成手写 `max/exp/sum` 才通过 —— 那是判据在起作用，不是工具坏了。

## 从冻结证据做框架验收（PR2）

候选不再由适配器「固定导入历史实现」，而是从**独立终评那一轮**的证据里取：

```bash
python -m benchmarks.drivers.framework.v09_from_run \
  --run-dir <run_dir> --verification-round <N> \
  --inputs <manifest.json> --min-forward-gain-pct 1 --out <decision.json>
```

加载时三道核对，任一不过就拒绝（退出码 2，回包带稳定 code）：

| 核对 | 不通过时 |
| --- | --- |
| `complete.json` 的 schema 与 `evidence_complete` | `evidence_incomplete` |
| `candidate.py` 的 sha256 等于 `complete.json` 记的 | `evidence_drift` |
| `result.json` 的 `contract_hash` 等于 run 的契约，且 L2 通过 | `contract_drift` / `l2_not_passed` |

候选入口按**形参名**映射到 Q/K/V/causal（`K/Q/V` 与 `key/query/value` 都认），
认不出就拒 —— 多头注意力里 Q/K/V 是三份不同的投影，按位置猜等于换了算子。

跑完给三态之一（退出码 0；证据不足为 3）：

| 决定 | 条件 |
| --- | --- |
| `adopt_candidate` | 候选进过调用点、质量通过，整层 p50 改善达到门槛 |
| `keep_reference` | 候选跑过但质量/回退/上限不成立，或整层没有可分辨改善（kernel 更快不算） |
| `insufficient_evidence` | 缺回执、候选没进调用点、参考读数不可用 —— **没得判**，不是「保留」 |

回执里同时给出 `next_action`（`benchmarks/drivers/v09_next_action.py`），把它翻成 DSH 的下一步：

| 动作 | 触发 |
| --- | --- |
| `deliver` | 候选进过调用点、质量通过、整层改善达到门槛 |
| `fix` | 候选自身不成立（整层/核质量、回退、上限）—— 带 `worst_quality` 那条观测 |
| `fix`（`fix_target=adapter`） | 候选没进调用点 —— 改核是白改 |
| `optimize` | 候选成立但整层无可分辨改善 —— 要宿主给一个可证伪的假设 |
| `retest` | 读数不可用/证据不完整 —— **别改源码** |
| `stop` | 预算耗尽或结论认不出 —— 保存证据并停止 |

这一层只做准入：观测支持哪个动作、为什么不支持别的。**假设与改动由 DSH 写**。
共享卡干扰、`uninformative` 这类需要设备量具的触发源，今天记在
`device_triggers_not_established` 里显式「未确立」，不假装检查过。

## 第二个调用点（PR4）

`softmax_head.py` 存在的理由不是"再多一个算子"，而是检验**可复用性**：调度、判据、
回执、回退与采用决定如果只在注意力上成立，那它们就不是框架。

实测结论：驱动 `run_acceptance`、证据加载 `load_candidate`、决定 `decide`、
下一步 `next_action` **一行都不用改**。唯一随算子变化的是适配器自己声明的
`CANDIDATE_SLOTS` —— 注意力是 `("q","k","v","causal")`，softmax 是 `("x",)`；
绑定层按这份声明校验候选入口的形参名，拿四参的注意力源码去绑 softmax 会被拒
（`unsupported_candidate_signature`）。整层比对也合并成了 `compare.py` 一份，
否则两个适配器各写一遍，NaN 会在一条调用点上被放过、在另一条上被拦住。
