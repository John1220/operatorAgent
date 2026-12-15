# GPU 候选执行方式

**2026-11-27 决定：DSH 沿用 KernelAgent 的进程执行方式，封存逐候选容器沙箱。** 算子的编译、正确性验证和性能测量在已授权的 GPU 执行环境中运行。插件负责调度 runner、处理超时和记录结果。宿主账号能访问哪些文件、网络和 GPU 设备，由部署环境决定。

## 日常执行

| 环节 | DSH 采用的方式 |
|---|---|
| 编译与验证 | 通过已配置的 SSH 后端运行 Python runner。一次性调用启动远端进程，常驻模式复用 runner 和 CUDA 上下文。候选继承 runner 的执行身份。 |
| 工作目录与生命周期 | 工作目录用于保存代码、日志和产物。按任务记录退出状态、超时和取消结果。远端清理无法核实时记为未知。不同目录本身不限制同一账号能读取的文件。默认落在 `/data3/operator-work`（`uv` 缓存同目录），因为一次 torch 安装是 5 G 量级。 |
| 环境身份 | 判定缓存（L1/L2）按环境指纹命中：GPU 型号/cc、`torch_version`、`triton_version` **以及构建身份** `torch_git`、`torch_cuda`、`numpy_version`。版本号相同不等于同一份构建。 |
| L2 与 L3 | L2 按契约比较参考输出和误差，L3 按既有配对计时与测量有效性规则判断加速。测试成功不代表候选与判卷进程隔离 —— 这条进产物：每条结果带 `execution_model` / `judge_isolated=false`，报告开头有「执行方式与可信边界」一节。 |
| NCU | 需要硬件计数器时单独调用 `operator_profile`，使用执行环境已经授予的权限。取不到计数器时记录具体原因，相关指标标为未采集。L2、L3 仍各自执行和判定。 |

KernelAgent 在 Triton 基准中使用子进程、超时和独立编译缓存来处理候选崩溃及并发干扰。DSH 借鉴这一执行方式。账号由部署方选择；以 root 启动时，候选也获得该账号的权限。共享主机上直接运行候选，意味着部署方信任这些代码。KernelAgent 采集器提供的可选 sudo 属于其自身配置，DSH 的常规 profiling 路径按调用身份启动 NCU。[KernelAgent 基准实现](https://github.com/meta-pytorch/KernelAgent/blob/e0647170da36ef9b059ac0bd3d60103aa4ed378b/triton_kernel_agent/opt_worker_component/benchmarking/benchmark.py#L114) · [KernelAgent 采集器](https://github.com/meta-pytorch/KernelAgent/blob/e0647170da36ef9b059ac0bd3d60103aa4ed378b/kernel_perf_agent/kernel_opt/profiler/ncu_profiler.py#L168) · [DSH 远端执行器](../../operator_agent/execute/remote_executor.py)

## 已有部署与封存范围

常规 SSH 路径对应 `OPERATOR_AGENT_SANDBOX=off`，也是开关未设置时的代码默认值。**没有任何产品代码读取这个开关** —— 读它的 `client.py` 没有导入方，所以不存在「显式配置 `require` 就继续调用容器启动器」的路径；2026-12-05 事故里 `remote_executor` 的沙箱接线已丢失，2026-12-07 起整簇代码移出发行包（见下）。绑定强制命令的沙箱任务密钥只能访问该启动器，常规 SSH runner 使用部署方已授权的普通执行入口。[开关实现](../../benchmarks/sandbox/client.py) · [远程工作目录](../testing/remote-workdir.md)

容器启动器、执行前自检回执、探针和真机记录一并保留。H20 已跑通过容器内 Triton 编译与配对计时；非特权候选读计数器时得到 `ERR_NVGPUCTRPERM`，容器 NCU 的控制端派发和报告取回也未完成。这些工作随该方案封存。日常执行的发布验收以实际使用的 runner 和评测结果为准。原设计 §1–§15（含 §7.4 测试守卫）及实验结果见[容器沙箱封存记录](archive/candidate-sandbox.md)。

**代码位置（2026-12-07 起）**：整簇移到 `benchmarks/sandbox/`（`client.py`、`framing.py`、`profile.py`、`selfcheck.py`、`sandbox_launch.py`、`sandbox_entry.py`）。`benchmarks/` 既不进 wheel 也不进 sdist，发行包里不再有沙箱代码；仓库树内仍可复盘。停放的沙箱测试已删除。
