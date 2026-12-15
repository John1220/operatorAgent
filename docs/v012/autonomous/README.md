# v0.12 · DSH 自主采集与复核 NCU

## 复验边界

使用 [r5 辅助修复会话](../repair/README.md)封存的源码，重新在 Qwen3-1.7B 两条各 40960 token 的首层 BF16 激活上验证。计时形状为 `[81920, 2048]`，包含 17 个正确性用例。这个批次只用于算子复验。

宿主校验来源、做五次噪声预检、验证第 1 轮，然后启动 DSH。提示词要求用硬件证据检验一个瓶颈假设，告知可用的 profiler，要求读取 optimize 决策。未给出瓶颈、改动参数、父子采集顺序或 `profile_compare` 指令。自主性指 DSH 根据工具回执选择和执行动作，包含 Operator Agent 的决策引导。单次会话不能估算自主触发率。

## 2026-12-13 H20 会话

[封存摘要、工具轨迹和独立审计](evidence.json)记录了 GLM-5.3-Flash 的 11 步会话，DSH 阶段耗时 518.43 秒，10 次工具调用全部成功。两次 NCU extended 采集分别耗时 72.27 和 72.60 秒。

1. DSH 调用 resume，读取第 1 轮 optimize 上下文，主动采集父代。
2. DSH 登记预测，保持 4 个 warp，将每块处理的行数从 1 改为 2，预期 DRAM 吞吐占峰值的比例上升。随后提交子代验证。
3. 第 2 轮 optimize 返回 `verify_counter_hypothesis`。DSH 按决策补采子代，使用同一实验 ID 和两份报告调用 `profile_compare`。审计重算匹配 1 对，出现 1 次待复核决策，跟进 1 次。
4. DSH 原样提交子代终评，最后 resume 核账。账本为 `final_complete`，未完成的验证为 0。两次采集的契约、输入摘要和 GPU 一致，显存回读、采集范围与报告重新导出均通过检查。

| 指标 | r5 单行 | 双行子代 |
| --- | ---: | ---: |
| 线程块总数 | 81920 | 40960 |
| 每块线程 / 每线程寄存器 | 128 / 32 | 128 / 32 |
| DRAM 吞吐占峰值 | 62.11% | 62.40% |
| Long Scoreboard | 70.58% | 72.27% |
| 独立 L3 中位耗时 | 268.512 µs | 267.616 µs |

计数器方向判定为 `supported`。DRAM 吞吐只升了 0.29 个百分点，Long Scoreboard 也在上升，无法据此证明访存等待减少。三轮均通过 17 例，最大绝对误差为零，L3 均为 valid。终评源码 `96e99258…` 与子代完全一致，独立耗时 **267.584 µs**，相对 r5 下降 **0.346%**。共享 GPU 有其他活动迹象，计时未判污染。账本给出 `gain=false`、`pending=true`、`below_formal_threshold`，未超过 2.5% 门槛。这里 pending 指正式增益尚未确立，会话已经结束。

启动器最初在子进程退出后丢失了输入目录，原始摘要为 `comparison_unreadable`。保留原回执，修复汇总时的目录绑定后，用同一份封存材料重算得到 `supported`，与独立审计一致。两次分析复用同一场 GPU 实验。

## 三方模型复验与版本结论

在相同 H20 上重新加载 Qwen3-1.7B，使用终评源码替换 RMSNorm。三批共 678 个激活回放逐元素一致，复用了既有样本设计。数学 SDPA 下逐步核对 11187 次调用，47 个元素存在舍入差异，超出容差的元素为 0。默认及数学 SDPA 的三档贪心 token 均与原生相同，logits 未逐位一致，最大绝对差为 1.3515625。数值与轨迹门禁均通过。

单请求下按逐对耗时变化取中位数。Decode 按每 token 计算。

| 输入长度 | 双行版比原生 Prefill 快 | 双行版比原生 Decode 快 | 双行版比手写 Prefill 慢 | 双行版比手写 Decode 慢 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 15.25% | 18.28% | 7.56% | 8.39% |
| 1024 | 12.51% | 17.48% | 1.91% | 7.63% |
| 4096 | 9.96% | 17.21% | 1.81% | 8.00% |

v0.12 已验证真实输入提取、独立回放、DSH 自主采集和对比、独立终评及模型替换回归。本次模型对照未包含 r5，无法将相对原生的加速归因于双行改动，也没有测量双请求 40960 token 的整模延迟。保留手写版本作为模型性能参考。[此前 18.73% 的正式算子增益](../profile/README.md)来自宿主指定的单 warp 实验，应与本次自主优化分开报告。

## 复现

在已配置 DSH、H20 SSH 和指定 GPU 的环境中，使用带 v3 回归样本及双请求激活的真实输入目录。R5 指向原始完整会话，OUT 指向新目录。审计需要相同的输入文件以重建契约。

```sh
export OPERATOR_AGENT_QWEN_CASES="$CASES"
"$PYTHON" -m benchmarks.delivery.dsh_kernelbench \
  --python "$PYTHON" --plugin "$PWD/integrations/dsh-operator" \
  --qwen-cases "$CASES" --qwen-parent "$R5" --counter-arm on \
  --gpu-index "$GPU_INDEX" --gpu-uuid "$GPU_UUID" --host h20 \
  --reasoning-effort off --output "$OUT"
"$PYTHON" -m benchmarks.delivery.counter_audit "$OUT"
"$PYTHON" -m benchmarks.experiments.v012.three_way --session "$OUT" \
  --output "$OUT/gate" --gpu-uuid "$GPU_UUID" --host h20 --model "$MODEL" \
  --remote "$REMOTE_CAPTURE_ROOT" --prior-holdout "$PRIOR"
```
