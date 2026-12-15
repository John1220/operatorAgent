# v0.13 P3 · Qwen3 模型策略自动决策

2026-12-13，Qwen3-1.7B，单张共享 H20，batch 1，BF16 eager。目标是从已有实现中选出可复验的组合。这里的自动化由 Operator Agent 的确定性规则执行，无需模型再次生成代码。

## 从发现到复验

1. [决策模块](../../../operator_agent/decide/workloads/qwen.py) 从 [P0 排名](../ranking.json) 中按各阶段 GPU 耗时列出已有实现的优化对象。Gate + Up 对应 P1 的单 token 合并投影，SiLU × Up 对应 P2 融合。其他热点还没有实现，不参与选择。
2. 从 [P2 发现数据](../swiglu/evidence.json) 重算单项相对 base 的逐对收益。不使用手写 selective 的阈值。候选要求两种注意力后端的贪心 token 相同、数学 SDPA logits 逐位一致，且降幅中位数至少 0.5%，10 对至少赢 7 对。每阶段采用满足条件的首个热点。仅对原始请求长度 128、1024、4096 生成策略。Decode 复用对应原始请求的策略。
3. [实验入口](../../../benchmarks/experiments/v013/policy/experiment.py) 生成 [候选表](plan.json)，申请 GPU 租约并创建新的远端目录。[真机执行器](../../../benchmarks/experiments/v013/policy/trial.py) 核对物理 GPU、RMSNorm 和激活源码摘要，重新加载模型。两组均固定 DSH RMSNorm，权重共享。原始组使用原始 MLP，候选按表执行。未命中时用原始 MLP。
4. 新会话独立计时，仍用相同三档输入，检验跨窗口复现性。每组预热 3 次，AB、BA 各 6 对。同步计时 Prefill 及后续 32 步 Decode，按每对耗时变化取中位数。新窗口没有增加独立语料。
5. [原始记录](trial.json) 与候选表绑定。[最终表](decision.json) 的 routes 可交给同一 configure 函数。每个长度只保留实际复验过的完整组合。任一门槛失败则该长度整组回退，空字典表示原版。输入不完整、轮次错序、身份不符或计时非法则拒绝发布整份决定。

## 预先设定的实验门槛

- 数值沿用候选筛选条件，默认 SDPA 允许有限的 logits 差异。最大额外峰值分配为 16 MiB，按每对差值的最大值判断。
- 启用优化的阶段要求降幅中位数至少 0.5%，至少赢 8/12，AB、BA 两组降幅中位数都为正。未启用的阶段最多允许 1% 回退。
- 此处是模型级实验判据。算子 L3 的正式收益门禁保持原样。默认部署、在线流量切换和未测形状的泛化均不在本轮范围内。

## H20 新窗口结果

表中正值表示比仅替换 RMSNorm 的基线更快。

| 输入长度 | Prefill 策略 | Prefill 降幅及胜数 | Decode 策略 | Decode 降幅及胜数 | 最大额外峰值 |
|---:|---|---:|---|---:|---:|
| 128 | 原始 MLP | −0.81% · 2/12 | 合并投影 | +2.19% · 12/12 | 0 MiB |
| 1024 | 激活融合 | +1.09% · 11/12 | 合并投影 | +1.84% · 10/12 | 0 MiB |
| 4096 | 激活融合 | +0.88% · 12/12 | 合并投影 | +1.24% · 10/12 | 0 MiB |

三个组合均保留。128 的 Prefill 仍会经过分发函数，虽未切换算子，实际慢了 0.81%，接近 1% 回退线。短提示、极短输出场景需要另测。两种 SDPA 下各档 33 次贪心选择一致，数学 SDPA logits 逐位一致。默认 SDPA 后两档最大绝对差均为 0.8125。两组在打包后共享权重，本次测量不含打包临时峰值。P3 直接将两次投影结果传入融合函数，P2 使用局部变量持有两份结果。两次峰值表现不同，未独立确认原因。

## 复现

在仓库根目录使用已安装依赖的宿主解释器执行。默认使用仓库中的 [RMSNorm](../../../benchmarks/experiments/v013/kernels/candidate.py) 和 [SwiGLU](../../../benchmarks/experiments/v013/kernels/kernel.py)。可用 --norm 和 --activation 指定相同源码副本，宿主在申请租约前检查摘要。OUT 为尚不存在的目录。SSH 主机需具备本地模型及 PyTorch、Triton、Transformers。配置同一物理 GPU，实验完成后查看 OUT 中的 decision.json。离线可运行 `python -m pytest -q tests/unit/v013/test_policy.py` 重算归档并验证回退。

```sh
python -m benchmarks.experiments.v013.policy.experiment \
  --host h20 --output "$OUT" \
  --remote "$REMOTE_WORK" --model "$MODEL" --python "$REMOTE_PYTHON"
```
