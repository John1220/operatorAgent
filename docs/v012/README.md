# Qwen3-1.7B · H20 原生 PyTorch 推理基线

2026-12-12，单张共享 NVIDIA H20，驱动 580.105.08，PyTorch 2.11.0+cu130，Transformers 4.57.3。单请求 BF16、eager、SDPA，未使用编译、CUDA Graph 或推理服务。模型加载与分词不计时。

[RMSNorm 数值回归、DSH 修复与独立门禁](repair/README.md) · [NCU 计数器与正式性能复核](profile/README.md) · [DSH 自主采集 NCU 与版本结论](autonomous/README.md)

## 无 profiler 的同步墙钟时间

| 输入 token | Prefill ms | 输入 token/s | Decode ms/token | 输出 token/s | 峰值分配 MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 15.949 | 8,026 | 14.807 | 67.54 | 3335 |
| 1024 | 34.324 | 29,834 | 14.825 | 67.45 | 3479 |
| 4096 | 132.721 | 30,862 | 14.949 | 66.90 | 3972 |

同一中文提示重复分词后按长度截取。每档预热 3 次，正式测 7 次取中位数。Prefill 包含末位 logits 和贪心选出首 token。Decode 复用 KV cache，连续执行 32 次单 token 前向，整段同步后取每步均值。峰值为 PyTorch 分配量。

## 1024 token 下的 GPU 算子分布

单独采集一次 Prefill 与随后的 4 次 Decode。分母为各阶段 ATen 自身 GPU 时间之和，包含拷贝，不含 CPU 空隙。模块与算子是同一批事件的不同归类，不能相加。

| ATen | Prefill | Decode |
| --- | ---: | ---: |
| `mm` | 68.43% | 44.15% |
| `mul` | 9.33% | 14.2% |
| `copy_` | 3.79% | 9.38% |
| `cat` | 4.21% | 6.02% |
| `_cudnn_attention_forward` | 5.65% | 5.59% |
| `mean` | 2.17% | 5.66% |
| `add` | 2.53% | 5.33% |
| `pow` | 1.21% | 2.63% |
| `rsqrt` | 0.35% | 2.97% |

## 如何选择优化对象

**Prefill 先看 MLP 投影。** gate 和 up 投影合计 56 次，矩阵形状为 `[1024,2048] × [2048,6144]`。down 投影 28 次，形状为 `[1024,6144] × [6144,2048]`。三者合计占 49.71%，适合先测合并 gate/up 投影，再独立测 SiLU 与逐元素乘法融合。cuDNN Attention 占 5.65%，该结论仅覆盖此次输入长度。

**Decode 优先验证 RMSNorm 融合。** 每步 gate、up、down 的矩阵行数降至 1，三者合计占 22.24%。按叶模块归因，输入、Attention 后、最终输出及 Q/K 五类 RMSNorm 合计占 31.59%（Prefill 为 13.61%）。28 层共 113 次归一化，涵盖隐藏维 2048 和每头 128 两种归约长度。建议先用实际张量布局验证融合精度和独立耗时，再比较完整模型的每 token 墙钟延迟。所有线性投影合计仍是重要开销。

**时间线限制。** 独立的 CUDA-only 采集显示，Prefill 的 1675 个设备事件合计覆盖 32.05 ms，首尾跨度 35.24 ms。Decode 连续 8 步平均每步 1647 个事件，覆盖 4.08 ms，跨度 23.17 ms。采集明显拉长了 Decode，因此仅将事件间隙视为检查宿主调度与小算子启动开销的线索，不能据此计算未采集时的 CPU 占比或预计加速。设备事件包括拷贝。带模块标记的采集剔除了合成区间，两个阶段的设备事件时长之和均与 ATen 自身 GPU 时间之和一致。

## 复验

在已有本地模型和上述软件环境的机器上，指定分配到的物理 GPU。脚本中固定了输入与采样次数。

```sh
CUDA_VISIBLE_DEVICES="$GPU_UUID" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  python benchmarks/experiments/v012/qwen_baseline.py "$MODEL_DIR" > qwen-baseline.json
```

[基线脚本](../../benchmarks/experiments/v012/qwen_baseline.py) · [逐轮计时、算子形状、模块和 kernel 汇总](qwen3-1.7b.json)

[后续实验 · RMSNorm 真实输入回放与模型替换](rmsnorm.md) · [自主优化会话 · 计时形状与三方对比](agent-session.md)
