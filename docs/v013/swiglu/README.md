# v0.13 P2 · Qwen3 SwiGLU 激活融合

2026-12-13，在同一张共享 H20 上固定 v0.12 DSH RMSNorm，比较 `silu(gate) * up` 的 PyTorch 与 Triton 实现。[两次提交源码、采集摘要、独立回放、五组逐轮计时和汇总](evidence.json)。

## 自主开发范围

现有 BF16 RMSNorm 的生产契约不覆盖同形双输入。本次复用 Operator Agent 的 DSH headless 启动配置、MCP 协议、GPU 租约和 L2 数值比较，单独提供实验工具 `swiglu_verify`。GLM-5.3-Flash 生成源码，宿主逐次审阅后在 H20 执行并回填结果，模型据此修改与选版。宿主另行执行留出复验、模型替换和 NCU。没有使用生产任务账本、正式 L3 增益门禁或 DSH 自主计数器决策。

从第一层 MLP 的两个投影输出采集 128、1024、4096 三档 Prefill 和首个 Decode 步。开发只反馈这 6 例，另把第 20 层 1792 token 的两个样本保留到选版之后。均为真实 BF16 输入，使用同一文本序列的不同长度，不能据此推断跨语料精度。

DSH 首版用 1024 元素的块，在 FP32 算 SiLU，先舍入 BF16 再乘。第二版对大张量用 4096 元素和 8 warps，开发数据没有显示一致改善。DSH 选择首版 `2a85e811…`。新进程复验 8 例，全部逐元素一致。

| 独立回放 | PyTorch µs | 融合 µs |
|---|---:|---:|
| 单步 Decode | 10.58 | 14.13 |
| 128 | 10.99 | 14.79 |
| 1024 | 22.78 | 14.29 |
| 1792 留出 | 41.34 | 21.20 |
| 4096 | 88.80 | 44.51 |

CUDA events 每次包围 20 次调用，交替测 10 对取各组中位数，包含调度空隙。小张量对启动开销敏感。基于开发档位选取 1024 作为长输入分界，未做连续长度搜索。

## 模型对照

每档各组预热 3 次，五组循环移位并反序，共 10 轮，每组在每个位置各出现两次。单请求 BF16 eager，Prefill 含首 token，Decode 复用 KV cache 连续 32 步。以同一轮内延迟降幅的中位数计算，不把不同运行窗口的结果相减。

- base 固定 RMSNorm，保留原始 MLP。
- projection 使用 [P1](../projection/README.md) 的单 token 合并投影。
- fusion 全程只融合 SiLU 和乘法。
- both 在 projection 上全程融合激活。
- selective 在 projection 上仅对序列长度至少 1024 的输入融合激活，短输入保留 P1 路径。

### 相对 base 的延迟降幅

每格依次为 Prefill、Decode，正值表示更快。

| 长度 | projection | fusion | both | selective |
|---:|---:|---:|---:|---:|
| 128 | −0.73% / +1.51% | −3.35% / −2.75% | −3.10% / −0.57% | −0.12% / +0.78% |
| 1024 | −0.01% / +0.98% | +1.13% / −3.76% | +1.10% / −0.41% | +1.23% / +1.53% |
| 4096 | −0.02% / +1.37% | +0.96% / −2.32% | +0.85% / −0.62% | +1.00% / +1.39% |

**相对 P1 的增量**。selective 在 1024、4096 的 Prefill 分别下降 1.22%、0.99%，各胜 10/10，峰值分配分别增加 4、16 MiB。Decode 相对 P1 的变化依次为 −0.68%、+0.38%、−0.12%，这条路径没有启用激活融合。128 的 Prefill 也没有开启融合。保留 selective 作为长输入候选，放弃全程启用。阈值来自已测档位，尚未覆盖其他批量和中间长度。

每组每档的两种 SDPA 后端，首 token 和后续 32 次贪心选择全部与 base 一致。数学 SDPA 的 logits 逐位一致。默认 SDPA 下存在差异，最大绝对差 1.125，不能宣称整模逐位等价。

## 硬件证据

单独对首层 4096 token 的相同输入用 Nsight Compute 采集一次。原始两个 kernel 对应 SiLU 和乘法，融合只启动一个。L2 流量由约 360.7 降至 216.6 MiB，下降 39.9%。DRAM 读写合计由 206.4 降至 129.7 MiB，下降约 37.2%。方向与避免中间张量写回再读取一致。NCU 回放及缓存状态可能影响绝对字节数，未用 NCU 时间作性能结论。五组模型结果表明，独立激活耗时减半在整模上只有约 1% 的增量。

## 证据校验与复验入口

[最终融合源码](../../../benchmarks/experiments/v013/kernels/kernel.py) 与 DSH 首次提交逐字节一致。归档和策略生成均检查两次提交、源码哈希、设备、六例开发集和八例终评集、各例层号与形状、数值统计、NCU kernel 名称与计数器汇总。新回执的每个用例保存实际回放文件的 SHA-256，与捕获清单逐项比对。历史回执未记录该字段，只对与原 P3 发现证据指纹完全一致的归档兼容。没有给旧数据补写新字段。


[实验代码](../../../benchmarks/experiments/v013/swiglu)。沿用 P1 的 GPU 租约、隔离工作目录、依赖、projection.py 和封存 RMSNorm candidate.py。每个 H20 进程使用同一张卡，按下列顺序串行运行。DSH 是本地主机上的单独会话，需已配置的 provider 和安装了 Operator Agent 的解释器。

1. H20 执行 `python capture.py "$MODEL" "$RMS_SHA"`。保留 captures.json 与八份输入，将清单复制到本地工作目录。
2. 本地仓库根目录执行 `python -m benchmarks.experiments.v013.swiglu.launch "$WORK"`。仅使用隔离的实验 MCP 工具。宿主检查每次提交的源码摘要目录下的 kernel.py 后，在 H20 同目录放入该候选，执行 `python replay.py "$SHA" dev`。将 dev.json 保存到对应摘要目录并原子发布为 result.json 供 DSH 读取。原会话使用同配置的本地启动脚本，归档入口是整理版。
3. 选版后重新核对 kernel.py，依次运行 `python replay.py "$SHA" final`、`python model.py "$MODEL" "$RMS_SHA" "$SHA"`。NCU 分别用 base、fusion 运行下方命令。将 final.json、model.json 和两份 CSV 放回选定摘要目录。本地执行 `python benchmarks/experiments/v013/swiglu/summary.py "$WORK"` 重算本次两轮实验。

```sh
ncu --profile-from-start off --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed \
  --csv --page raw --print-units base --log-file "$ARM.csv" python counters.py "$SHA" "$ARM"
```
