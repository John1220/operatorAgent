# v0.14 P2 · H20 故障恢复与安装包兼容性

2026-12-13 · [验收矩阵](../h20.md) · [P1 模型基线](../installed/README.md) · [通用 SwiGLU](../general/README.md)

## 环境与判定范围

控制端使用 Python 3.12.16，远端使用 Python 3.12.14。真机为 NVIDIA H20，GPU-13c6c4b4-45ce-8963-1122-df2b3d72fb76，物理卡由多个用户共享。控制端租约只协调共享同一个租约目录的任务。模型环境复用 PyTorch 2.11.0+cu130 和 Triton 3.6.0，算子验证环境复用 PyTorch 2.14.0+cu130 和 Triton 3.8.0。两者分别在隔离虚拟环境安装 wheel，禁止将算子测量与模型测量合并计算收益。

## 本轮候选包的模型复验

[可离线复算的摘要](summary.json)来自同一 wheel 的 [W1](w1/results.jsonl)、[W2](w2/results.jsonl)、[W3](w3/results.jsonl) 和 [54 个冷启动样本](cold/results.jsonl)。Qwen3-1.7B，BF16，batch 1，32 步 Decode。B 为仅替换 RMSNorm，C 在 B 上叠加按长度选择的 MLP 优化。以下为 B 到 C 的配对延迟降幅，百分数越高越好。

| 输入长度 | 有效窗口 | Prefill | Decode | 整次请求 | 估算回本请求数，空缓存 / 复用缓存 |
|---|---|---:|---:|---:|---:|
| 128 | 无 | — | — | — | — |
| 1024 | W1、W3 | 1.18% / 1.16% | 1.67% / 1.27% | 1.65% / 1.28% | 40 / 2 |
| 4096 | W1、W2 | 0.83% / 0.91% | 1.69% / 0.78% | 1.49% / 0.69% | 64 / 1 |

按时间顺序取最早两个有效窗口，不按收益排序。128 的 W1 出现 Decode 和总时长噪声，W2、W3 出现 Prefill 噪声。1024 的 W2 和 4096 的 W3 均触发 Decode 和总时长噪声。4096 在 P1 工件上证据不足，本轮独立获得两个有效窗口。不同包的读数不拼接。这些数据来自同日同卡，不能证明跨日稳定性或新版本代码令模型变快。

回本估算使用 C 相对 B 新增的打包与首请求成本，以及两个有效窗口中较小的热态单次节省。对每次均为全新进程的短作业，应另测原生 A。此处的融合与投影实现来自冻结策略，不把收益归给另一次 DSH 生成的 SwiGLU。

### 数值和分派

[12 组新语料检查](numeric.json)对比相同前缀下的贪心选择。B 和 C 的 token 全部一致，数学 SDPA 下 logits 逐项相同，默认 SDPA 下 1024 和 4096 各两组存在 logits 差异。没有验证随机采样分布等价。

[候选分派](dispatch/results.jsonl)覆盖混排与 batch 2，随后在新进程[按判定分派并撤销](restore.json)。1024 和 4096 分别执行 28 次融合及两步共 56 次合并投影。128、1023、1025 未命中。单档禁用及整组撤销后检查原始 forward、钩子、存储与输出，均通过。这里的采用只在验收进程中生效，未更改线上默认值。

离线复算可从项目根目录运行 `python3.12 -m operator_agent model windows --root docs/v014/stability`。

### 真实 SSH 断线

W3 的控制连接返回 255 时，实验启动器释放了本地租约，原进程仍在运行。重新取得租约后核对工作目录、等待原进程退出，取回同一目录完整 results.jsonl。没有再发一次测量。[租约记录](lease.json)中的 W3 身份与回执一致。后续启动器为每个子轮次写独立成功标记，遇到断线只查询该标记。无法确认则保留租约到既有期限，需核实远端进程。修复后在 H20 用无 GPU 探针模拟成功后 SSH 返回 255，远端只记录一次启动。没有主动切断第二次模型任务。

## H11 · 身份与缓存

同一完整 UUID 经另一主机名申领，第二个控制任务在测量前收到冲突。主机名变更、GPU 前缀省略和大小写变化不再绕过同卡互斥。没有完整 UUID 时仍按主机限制索引和通配符，跨控制机没有分布式锁。别名测试在控制端构造第二个租约键，无需第二条 SSH 连接。

- [租约测试](../../../tests/unit/profile/test_gpu_lease_across_tasks.py)覆盖释放后重新取得租约、异卡和跨任务冲突。
- [损坏回执测试](../../../tests/unit/test_failure_knowledge.py)分别破坏更早和更新的 complete.json。另一条有效记录仍须命中，且新一轮 result.json 与 complete.json 均落盘。对哈希一致但结构错误的命中项，必须重新验证。
- [漂移负例](../../../tests/unit/v014/test_stability.py)分别替换窗口里的 GPU UUID、输入摘要、PyTorch 和 wheel。四种情况均须拒绝复用。这里使用存档注入错误，未验证异型号硬件。

## H12 · 中断恢复

[六次安装态实测](recovery.json)使用固定 ReLU 探针。打断前至少两次观察到同一私有 runner 的 PID、启动时间、卡 UUID 和非零 SM 利用率。三次正常跟测均独立通过全部 12 个 L2 用例。受控进程结束后均复查进程和租约，并连续读取两次 resume。每次任务都只记一笔验证，临时目录最终删除。

| 操作 | 观察 | 恢复边界 |
|---|---|---|
| CLI 取消 | 退出码 130，保留 incomplete，未伪造完整回执 | 远端退出可证，允许宿主另行决定下一步 |
| 8 秒请求超时 | 响应阶段 outcome_unknown，未进入 L3 | 总额度 2，探索已用 1，保留终评 1。无正确候选，拒绝再次探索 |
| MCP 客户端关闭标准输入 | 在途调用继续等到 12 秒 RPC 超时，随后清理 | EOF 不即时取消。只模拟客户端停止发送，未模拟 SSH 断网或整机故障 |

首次取消时，本地 worker 已回收，但 H20 Conda 解释器缺少 os.pidfd_open，仍观察到私有进程占卡。修复后优先使用 Python 原生接口，仅在 Linux x86-64 的 64 位进程上按系统 ABI 打开 pidfd。仍要求 UID、启动时间、脚本路径、会话标记全部匹配，且等待 pidfd 可读。权限失败或身份不符不发信号。清理证明仅覆盖本次持久 SSH 会话，不外推到模型供应商或任意子进程。

旧失败任务的账本曾在远端状态未知时允许继续。现在发现不可信的 owned-cleanup，或已就绪会话结束后缺少退出证明时，resume 返回 report_stopped 和 remote_cleanup_unknown，同任务再次 reserve 会拒绝。遇到此情况保留现场并单独核查私有进程，不能通过删除回执恢复额度。

## H13 · 硬件证据

[计数器和时间线摘要](profile.json)绑定同一候选 wheel、同一 UUID 和源码摘要。4096 的 gate/up 来自开发样本，两个算子路径都与 eager 输出逐元素一致。各预热四次，采集区间仅含一次调用。

| NCU 指标 | SiLU 加乘法 | 融合 SwiGLU | 降幅 |
|---|---:|---:|---:|
| kernel 启动 | 2 | 1 | 50% |
| DRAM 读字节 | 151,018,752 | 100,672,000 | 33.34% |
| DRAM 写字节 | 64,109,056 | 35,372,544 | 44.82% |
| L2 流量字节 | 379,860,960 | 227,915,840 | 40.00% |

DRAM 读写合计下降 36.76%，与减少中间结果写回和重读一致。该单算子证据支持 Prefill 的优化假设。模型的 Decode 路径走合并投影，不能用这组 SwiGLU 数字解释。

1024 的 NSYS 单请求以四次设备同步划分两个阶段。Prefill 有 770 次 kernel 启动，其中融合 28 次、RMSNorm 113 次。Decode 有 26,432 次，融合 0 次、RMSNorm 3,616 次。最后的输出 token 拼接在计时区间外，单独核对。按本进程所有 CUDA 流的 kernel 区间求并集，从第一个开始到最后一个结束的内部空隙分别为 2.79 / 31.09 ms 和 458.52 / 554.36 ms。空隙可能包含主机调度、传输和采集扰动，无法直接换算成可优化时间。

单独限制测试进程 PATH，使 ncu、nsys 均不可见，再跑普通推理。输入和生成 token 摘要与被测请求和三窗一致。此项验证显式降级路径，不声明生产服务能自动从任意 profiler 错误恢复。收益只使用无 profiler 窗口。

## H14 · 升级和回退

[配对证据与 SHA256](upgrade.json)包含本地打包的两对 wheel 和插件，顺序为 31 → 32 → 31 → 32。旧组合来自 8fc7883。两版 Python 分发版本均为 0.7.2，插件均为 0.2.13，仅凭版本号无法区分。必须按摘要选择制品，并以工具版本和完整 manifest 校验配对。候选 wheel 搭配旧插件时兼容性检查拒绝。

四次从隔离目录加载插件入口，读取旧版 mock ReLU L2 回执和预算，检查原件摘要。新版凭原始 BF16 开发输入可打开 SwiGLU 合约，缺少输入时拒绝。旧版明确返回 unsupported_operator。H20 另做四次配套安装态 runner 执行，同一 Triton ReLU 输入 [-1, 0, 2] 均输出 [0, 0, 2]。恢复候选版后重放旧模型归档通过。未修改用户现有 DSH 配置，未向包仓库发布，未验证在线升级过程中迁移活动会话。

## 收尾审查

归档中的 H20 数据绑定 [upgrade.json](upgrade.json) 记录的候选 wheel。收尾审查后补了两处控制端保护。H13 采集与冷热窗口共用单次派发逻辑，SSH 状态不明时只查询原轮次标记，未确认退出则保留租约至原期限。通用验证在账本已结算、会话已就绪且清理回执尚未落盘时拒绝新派发，取得匹配的退出证明后才允许继续。

这两处改动通过 Python 3.12 本地故障注入与定向回归。原始 NCU、NSYS 数据和模型窗口可复算。审查后没有重新构建 wheel 或重跑 H20，归档摘要仍指向实测工件。发布新包需按新工件重新验收。

## 复验入口

控制端和远端均使用 Python 3.12。CONTROL 为安装候选 wheel 的控制端解释器，GPU_PYTHON 为算子环境，MODEL_PYTHON 为模型环境。输出目录应使用新路径。H12 的超时探针会实际占用 GPU，执行前应确认使用窗口。

```sh
python3.12 -m benchmarks.experiments.v014.recovery --host h20 --gpu 2 \
  --root "$RUN/recovery" --control "$CONTROL" --python "$GPU_PYTHON"
python3.12 -m benchmarks.experiments.v014.profile_pair --host h20 --remote "$REMOTE" \
  --python "$MODEL_PYTHON" --model "$MODEL" --wheel "$WHEEL" \
  --plan docs/v013/policy/plan.json --capture "$CASES/swiglu-4096-prefill.bf16" --output "$RUN/h13"
python3.12 -m benchmarks.experiments.v014.trace_summary "$RUN/h13"
OPERATOR_AGENT_QWEN_CASES="$CASES" "$CONTROL" -I benchmarks/experiments/v014/compatibility.py \
  --plugin "$UNPACKED_PLUGIN" --previous "$OLD_RELU" --swiglu "$SWIGLU_RUN" --protocol 32
```

各次安装后分别运行兼容性检查，旧组合传 31。OLD_RELU 为旧版已通过第一轮 mock L2 的 ReLU 目录，SWIGLU_RUN 为通用任务声明和合约所在目录。模型冷热采集命令见 [P1 复验步骤](../installed/README.md)，每个窗口都要绑定当前工件。
