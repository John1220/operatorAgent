# v0.13 P0 · Qwen3-1.7B 的热点迁移

2026-12-13，H20 共享卡。下一项优先测试 **MLP Gate 和 Up 合并投影**。两者在优化版 Prefill 和 Decode 分别占设备事件总耗时的 36.57% 和 19.18%。这些比例是可影响的工作量，不能当作整模加速预测。

[原始分组事件及配对时间](profile.json) · [按阶段排序的热点](ranking.json) · [采集脚本](../../benchmarks/experiments/v013/hotspots.py) · [离线排名](../../benchmarks/experiments/v013/rank.py)

## 已有能力和新增部分

- [v0.10 NCU](../v010/p1.md) 用于独立算子的硬件计数器核对。[NSYS](../v010/p2.md) 能关联 NVTX 范围、Runtime 调用、设备活动和同步，现有解析面向候选验证范围，尚未提供整模逐层归因。本次没有重采 NCU 和 NSYS。
- [v0.12 基线](../v012/README.md) 已有 PyTorch Profiler、叶模块标记、ATen 形状、CUDA 时间区间并集和无采集计时。三方回归支持同一模型替换、真实输入回放和生成轨迹检查。沿用 [DSH 双行版](../v012/autonomous/README.md) 的终评源码，SHA-256 以 profile.json 为准。
- 新增原生与 DSH 两组交叉采集、模块到 ATen 及 kernel 的联合分组、独立阶段排名和离线核账。适配当前 Qwen3 的模块名与 6144 维中间层。SiLU 和叶模块外相同中间宽度的乘法归入同组。cat 聚合了多种拼接，不能全部归给 KV cache。
- 首次采集发现只依赖 CPU 事件关联会遗漏 Triton。复采用真实 CUDA 事件名和时长多重集限制每条关联的使用次数，剔除合成模块范围，再单列未关联的 `_rmsnorm_kernel`。相同名称及时长的事件无法靠此方法唯一定位到具体层。两次顺序下两阶段的事件数、总耗时均核对一致。优化版每步 113 次直接启动，未归属事件为零。

## 同一实例配对计时

BF16 eager、SDPA、batch 1，输入 1024 token。先验证两组首 token 及后续 32 步贪心选择一致，不要求 logits 逐位相同。各预热 3 轮，AB 和 BA 各 4 对。计时期间关闭 profiler、移除模块钩子，空缓存开始 Prefill，Decode 复用缓存，32 步总时间除以 32。下表各组取中位数，降幅单独对逐对比例取中位数。

| 阶段 | 原生 | DSH | 配对延迟下降 | 胜数 |
|---|---:|---:|---:|---:|
| Prefill | 34.581 ms | 30.291 ms | 12.61% | 8/8 |
| Decode | 17.666 ms/token | 14.186 ms/token | 19.83% | 8/8 |

## GPU 热点

单独按 AB、BA 采集，每次 1 次 Prefill 和连续 4 步 Decode。按步归一后取两次平均。分母为设备事件耗时之和，含拷贝和清零，可能存在重叠，不含 CPU 空隙。不能用它和上表相减推算 CPU 开销。

| 分组 | Prefill 原生 → DSH | Decode 原生 → DSH |
|---|---:|---:|
| 每步设备事件数 | 1673 → 882 | 1647 → 856 |
| 设备耗时合计 | 32.135 → 28.649 ms | 4.059 → 3.004 ms |
| RMSNorm | 13.62% → 3.39% | 32.11% → 7.69% |
| Gate + Up | 32.64% → 36.57% | 14.25% → 19.18% |
| Down | 17.05% → 19.09% | 8.15% → 10.95% |
| QKV | 12.85% → 14.32% | 12.62% → 17.06% |
| SiLU × Up | 1.79% → 1.99% | 1.71% → 2.36% |

RMSNorm 每步设备耗时从 4377 降至 970 µs、从 1303 降至 231 µs。Gate + Up 分别从 10488 变为 10477 µs、从 578 变为 576 µs。占比增加主要来自分母缩小。Prefill 原先已由投影主导，Decode 的首位从 RMSNorm 转到 Gate + Up。仅凭本次归因无法确认 Decode 的墙钟瓶颈是主机调度还是设备访存。

## P0 选出的实验

固定双行 RMSNorm，先将每层两份权重在计时前按输出维打包，保留 PyTorch GEMM。将 28 层共 56 次投影合为 28 次，再按末维拆分，保持 SiLU、乘法和 Down 不变。计算量和权重总量基本不变。检查拆分后视图的步幅、隐式拷贝和峰值显存，并另计一次性打包成本。以 128、1024、4096 三档在同一模型交替复测，分别判定两阶段收益，检查真实输入、logits 和生成轨迹。若没有稳定收益则保留原版。另行让 DSH 试验 SiLU × Up 融合，和投影改动分开归因。

## 封版与复算

本版覆盖 Qwen3-1.7B、BF16、batch 1 和三档实测长度。P3 复验保留了三档 Decode 合并投影和 1024、4096 的 Prefill 激活融合。128 的 Prefill 慢了 0.81%，未超过预设的 1% 回退线。最终部署仍需按实际输入验证。两份最终源码均已随仓库归档，另见 [策略复现入口](policy/README.md)。离线复算不需要 GPU、模型权重或 debug 目录。


仓库根目录运行 `python benchmarks/experiments/v013/rank.py docs/v013/profile.json` 即可离线复算。真机复采用仓库中的 [RMSNorm 源码](../../benchmarks/experiments/v013/kernels/candidate.py) 和本地 Qwen3-1.7B 权重。在已分配并持有租约的 H20 工作目录中放入 candidate.py、hotspots.py、v012 下的 qwen_baseline.py、rmsnorm.py、compare_rms.py、numeric_gate.py 和 operator_agent/core/tolerance.py，使用空输出目录运行。

```sh
CUDA_VISIBLE_DEVICES="$GPU_UUID" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  python hotspots.py "$MODEL" 96e99258a920f666799ef66791bf581153f5a9c966df1bd8032d226272d1b668
```

[后续 P1 · Gate 和 Up 合并投影与单 token 分支实测](projection/README.md)

[后续 P2 · DSH SwiGLU 融合与五组模型对照](swiglu/README.md)

[后续 P3 · 模型策略自动选择、独立复验和回退](policy/README.md)
