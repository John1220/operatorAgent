# v0.18 · P2–P5 运行与核验

[自然任务](p2.md) · [证据消融](p3.md) · [性能](p4.md) · [长程](p5.md) · [代码](../../benchmarks/experiments/v018/)

2026-12-15，DSH Desktop 0.2.1-rc.2 的 headless 主会话，插件 0.2.14，Python 工具契约 33。SCNet 提供 DeepSeek-V4.1-Flash-1017-Event，推理强度 low。DSH 在本机调用模型，Triton 候选经 SSH 在 NVIDIA H20 执行。每对使用同一 GPU UUID，机器有其他用户，各任务可在不同卡并行。适用于比较本次交付过程，不能外推独占卡性能、显著性或计费金额。

## 控制条件

- 每组每次从新目录、数据库和新任务开始。长程重启和显式恢复保留原账本、证据、验证额度和截止时间，使用新主会话，不回放之前的聊天。重启前后的成本相加，额外干预另标。P2 和 P3 每题轮换起始模式，第二次逆序。P4 和 P5 每题每模式一条主轨迹。
- 标准组保留默认 headless 工具和插件。精简组使用 P1 同样的 19 工具，关闭通用文件、Shell 等。专用组加载 Operator Agent 预设。各组关闭标题模型和自动模型重试。绑定后相同宿主预算阻止非算子工具。绑定前标准组能访问本地工具，复跑应使用隔离的可信测试环境。
- [实验传输层](../../benchmarks/experiments/v018/transport.py)只统一 prepare 的预算以及显式 SSH 验证的 persistent 和 480 秒超时。不会为模型补 host、源码、目的、验证层级或实验参数。P2 只给任务、设备、交付目标。P3 用 P1 操作模板和故障原稿。P4/P5 的起点由实验脚本测量，后续模型自主调用。
- Attention 将公开合成输入在临时 runner 内预生成。RMSNorm 使用仓库已有 Qwen3-1.7B 捕获，按内容 SHA-256 暂存到本次 H20 私有工作区。两组沿用相同的原值及回读协议。只预置输入字节，编译、验证、终评与性能测量仍独立执行。无生产代码替换。捕获文件不随报告发布，复验需要原始本地数据。

| 阶段 | 绑定后模型请求上限 | 总验证额度，含 1 次终评 | 任务墙钟秒 |
|---|---:|---:|---:|
| P2 | 12 | 4 | 1800 |
| P3 | 12 | 4 | 1200 |
| P4 | 22 | 5 | 3600 |
| P5 | 48 | 12 | 5400 |

每次最多输出 16,000 Token。额外的进程级上限是绑定调用限额加一，覆盖尚未绑定的派发。多进程仅该外层限制随进程创建，原任务的绑定额度不刷新。总输出预留等于绑定上限乘单次上限。

## 指标

1. [请求计量](../../benchmarks/experiments/v018/meter.cjs)按提供方边界的实际派发计数，包括绑定前和超时请求，不计本地拒绝。每个请求检查模型、强度、输出上限和工具范围。用 DSH 的 step_end.usage 逐项核算非缓存输入、缓存读写和输出，在有用量回执时检查与 totalTokens 一致。另对照绑定账本的已知用量。无回执的请求单列，累计仅为已知下界。每成功任务成本分子含全部失败成本。
2. 无效工具为显式工具调用没有 completed 结果，包括守卫拒绝和参数错误。返回完整错误证据的编译或正确性失败另计。自动取材不算模型决策。首版指首次已执行探索，固定失败原稿任务取原稿之后的首次探索。修复轮数为已返回探索次数减一，最低 0。无结果的预留另计。未提交终评按没有 final 预留统计，另区分是否已有合格候选。
3. [核验脚本](../../benchmarks/experiments/v018/results.py)重新冻结声明、核查完整性封印、契约、源码、设备 UUID 和测试集。成功须存在相同源码的完整探索，随后 final 独立重跑、全 L2 通过、未命中缓存、未超时且账本 final_complete。P4/P5 的独立正确性、冻结 L3 目标、正式性能收益分开统计。
4. [性能审计](../../benchmarks/experiments/v018/performance.py)核对五次预检、基线、性能账本及 profiler 原始文件哈希。有效尝试为起点后、终评前的新源码在同一合格窗口内取得可比较 L3，含共享卡上通过资格判定的样本。预留失败、重复已测源码、数值失败和无合格时延均列入无效。超过噪声带的时延下降为探索改善，超过噪声带的上升为退化，与当时保留版本相比。退化源码未被独立终评选用且确有交付才算避开。正式收益按冻结任务 formal_delivery 判断。不得用 NCU 或 Nsight Systems 的时长证明加速。
5. GPU 采样时间采用 CUDA 事件的候选平均时间乘样本数求和，含起点和有记录的终评，受均值舍入影响。预热、参考实现、回读、编译、探针和 profiler 在该量之外。另给验证预留和 profiler 墙钟。无法从这些数值推算整卡计费时长。
6. P5 上下文长度按每个有回执的请求输入含缓存计算。重复提交按探索预留源码 SHA-256 计，包含失败后同源码重试，排除独立终评。另查同 PTX。重复失败为再次遇到相同失败种类和失败用例集合，结合工具消息复核。恢复结论按首个新验证前的公开回答，逐项核对探索次数、最佳合格轮、上一版正确性与延迟、剩余验证额度。未经历重启标为不适用。

## 复跑

在仓库根目录使用已配好 SCNet、DSH、Node、SSH 别名 h20 和项目依赖的 Python 3.12。以下实跑命令会消耗模型和 GPU 资源。请使用全新输出根。P2/P3 的卡号映射见 study.GPU。P4/P5 和追加复核的卡号按本次运行给出。脚本先检查设备并锁定 UUID。

```bash
py=.venv/bin/python3.12
mod=benchmarks.experiments.v018
out=debug/v018-new
for task in softmax matmul fused attention; do
  "$py" -m "$mod.study" "$out/p2" --execute "$task"
  "$py" -m "$mod.p3" "$out/p3" --execute "$task"
done
"$py" -m "$mod.recheck" "$out" --execute-gpu 6
"$py" -m "$mod.p3" "$out/supplement" --execute softmax
for task in matmul attention; do
  "$py" -m "$mod.p4" "$out/p4" --execute "$task" --gpu 2
done
"$py" -m "$mod.p4" "$out/p4" --execute rmsnorm --gpu 4
LAB_LARGE_RMS=1 "$py" -m "$mod.p4" "$out/large5" --execute rmsnorm --gpu 5
for mode in operator standard; do
  "$py" -m "$mod.p5" "$out/p5" --execute "$mode" --gpu 5
done
"$py" -m "$mod.sweep" "$out/sweep" --execute 4
"$py" -m "$mod.sweep" "$out/continuous" --continuous --execute 3
"$py" -m "$mod.sweep" "$out/guarded" --continuous --guarded --execute 6
```

最后一组另用 [实验性覆盖检查](../../benchmarks/experiments/v018/coverage_gate.py)。宿主根据预先登记的 10 份文件哈希和已完成的测量，只允许按序进行下一次探索，提前终评或跳号会得到带剩余文件名的显式错误。该组提示也列出剩余清单，模型仍须自己发起每个验证。此组与未加检查的结果分列。

本次在小尺寸 RMSNorm 专用会话达到输出上限后，在仍有预算时用 `resume --execute debug/v018/p4/rmsnorm/operator` 恢复一次。大尺寸 RMSNorm 标准会话达到同一上限后，对 large5/rmsnorm/standard 使用同一恢复入口。连续组专用会话中止后也对 continuous/operator 接续。仅未终止且仍有额度的会话可用。RMSNorm 会话结束后用 `"$py" -m "$mod.cleanup" --execute "$out"/p4/rmsnorm/{standard,operator} "$out"/large5/rmsnorm/{standard,operator}` 移除本次工作区暂存的捕获字节。清理会逐文件校验 SHA。

以下离线命令只读本次留存的原始目录，不发模型或 GPU 请求。报告 JSON 提供可分享的逐次摘要，完整原始记录保留在本机 debug 下。离线重建需要原始目录位于原路径。

```bash
py=.venv/bin/python3.12
mod=benchmarks.experiments.v018
out=debug/v018
"$py" -m "$mod.check" "$out"
for phase in 2 3 4 5; do
  "$py" -m "$mod.results" "$out/p$phase" "$phase" >"/tmp/v018-p$phase.json"
  cmp "/tmp/v018-p$phase.json" "docs/v018/p$phase.json"
done
"$py" -m "$mod.recheck" "$out"
"$py" -m "$mod.results" "$out/supplement" 3 --only softmax
"$py" -m "$mod.results" "$out/large5" 4 --only rmsnorm
"$py" -m "$mod.results" "$out/sweep" 5
"$py" -m "$mod.results" "$out/continuous" 5
"$py" -m "$mod.results" "$out/guarded" 5
"$py" -m pytest -q tests/unit/v018
```
