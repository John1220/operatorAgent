# H20 性能采集实测记录

2026-12-12 · 本地代码 `d4bb696` · [返回 v0.10 方案](README.md)

## 结论和适用范围

通过当前 SSH 会话在同一块 NVIDIA H20 上依次运行 NCU、NSYS 及项目的 Python 宿主入口。两种工具均取得了可读的 GPU 数据。项目完成 MatMul 验证与采样，随后在构造优化上下文时失败。未运行 DSH 模型会话，未验证普通账号、其他卡或其他驱动环境。

| 环境项 | 现场结果 |
| --- | --- |
| 设备 | GPU 2，按物理 UUID 固定，用项目机器级租约串行执行。采集前已有 31,856 MiB 显存占用，未假定独占 |
| 版本 | 驱动 580.105.08，CUDA Toolkit 13.0，Torch 2.14.0+cu130，Triton 3.8.0 |
| 工具 | NCU 2025.3.0.0，NSYS 2025.3.2，SSH 非交互 PATH 未含 CUDA bin，实际使用 /usr/local/cuda/bin 下的绝对路径 |
| 权限 | 驱动 RmProfilingAdminOnly=1，nsys status -e 显示 Root privilege enabled，perf_event_paranoid=4。未变更权限、驱动、时钟或系统参数 |
| 范围 | NCU 读取指定硬件指标。NSYS 仅采集自己启动进程的 CUDA 与 NVTX，禁用 CPU 采样和上下文切换。未验证 NSYS 全机采样或 GPU Metrics |

环境检查仅供解释。通过标准要求报告能导出、解析并归属到预期内核。共享卡上的短探针仅验证采集能力。

## 1. Triton Attention 探针

复用 [noise_preflight.probe_source](../../operator_agent/decide/noise_preflight.py) 的 attention 源码，FP16、非因果、1×4×1024×128，seed 42。输入生成与预热在范围外，NVTX candidate 内执行一次。输出与预热结果一致，仅为冒烟检查。NCU 与 NSYS 在独立进程分开运行。

| 检查 | 基础探针 | 扩展探针 |
| --- | --- | --- |
| NCU 采集、报告复导出 | 均退出 0，18/18 列可转为数值 | 均退出 0，23/23 列可转为数值 |
| 项目解析器核对 | 1 次目标启动，范围正确，复导出匹配 | 原有字段匹配，额外 5 列由独立脚本读原始 CSV |
| NSYS 采集、SQLite 导出、stats | 均退出 0 | 均退出 0 |
| 全程活动记录 | 77 条 CUDA API，7 个 kernel，1 条 memcpy | 89 条 CUDA API，10 个 kernel，1 条 memcpy |
| NVTX 归属 | candidate 下仅 1 个 _probe_attention | candidate 下 1 个 _probe_attention，dy_copy 下 1 个 elementwise_kernel |

**观察一**　基础探针返回 64 个 CTA、78 个 SM、每线程 168 个寄存器、每块共享内存 82,944 字节。共享内存和寄存器分别允许每 SM 驻留 2 和 3 个块。网格本身少于 SM 数，不能仅凭活跃 warp 比例 6.25% 推断寄存器瓶颈。原始 L2 hit 为 100.19%，复导出也能匹配。应保留异常值并禁止用它推断缓存效率，原因尚未确定。

**观察二**　扩展探针额外创建 FP32 形状 [2,64,384] 的张量，切取最后一维前 128 个元素，得到 stride [24576,384,1] 的非连续视图。在 dy_copy 范围内执行连续化，归属到一次 elementwise_kernel。这个合成探针复用了 Conv1d 案例的布局，未运行 FLA 反向。有效拷贝可能由内核实现。当前 NCU 汇总按名称判定干扰内核，接入真实拷贝时需要专门做正反例。

| 扩展指标 | 原始读数 | 可用范围 |
| --- | ---: | --- |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` | 52.76% | SM 吞吐 |
| `dram__throughput.avg.pct_of_peak_sustained_elapsed` | 0.15% | 此次回放的显存吞吐 |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed` | 13.19% | Tensor 管线活跃度，不能直接解释成 FLOPS 达成率 |
| `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` | 0 | local load 扇区 |
| `l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum` | 0 | local store 扇区 |

NSYS 原始报告中，基础探针 candidate 对应的 GPU 投影为 27,040 ns，CPU 范围为 567,660 ns。NCU 另一次回放为 28,320 ns。三者计量对象和采样条件不同，不用于计算加速比。NCU 明确警告缓存和时钟未受控。

## 2. 项目真实入口

新建有预算的宿主任务，固定 H20 GPU 2，使用 FP16 4096³ Triton MatMul。由 Python 直接调用 hitl_tools.verify、hitl_tools.profile 和 host_workflow.context。

1. 第 1 轮 L1、L2、L3 全部通过。该结果针对本次契约。
2. 第 1 次 profile 完成，耗时约 26.61 秒。回执仅包含一个 _matmul_kernel，范围正确，未混入范围外干扰内核，复导出匹配。设备 UUID 与 runner 一致。每线程 198 个寄存器，每块共享内存 99,328 字节，两者各限制到每 SM 两块。此时无法单独归因于寄存器。
3. 同轮 optimize 上下文失败，返回 context_too_large。已保存 profile 产物，未生成该次上下文和实验计划。

用相同回执重新触发拒绝，从异常帧取出待序列化对象，按生产逻辑计算字符数。只在内存副本上比较表示方式，未修改生产限制或证据。

| 表示 | 字符数 | 结论 |
| --- | ---: | --- |
| 现实现 | 49,417 | 超过 48,000 上限 1,417 字符 |
| 仅把 experiment.observed_result 换成 profile_id 引用 | 45,873 | 离线估计，单份 profile 约 3,563 字符 |
| 两处都置空 | 42,295 | 估算已有上下文开销 |

单份引用对本例有效。两次采样、多次启动、长历史仍可能超限，需同时考虑摘要和按需读取。

## 3. 复核方法

在独立输出目录中使用下面的命令形态。PY 指向目标环境 Python，PROBE 为探针路径，METRICS 取 [NCU 指标元组](../../operator_agent/execute/profiling/ncu_profile.py) 逗号拼接，可另加上表五项。先固定设备并持有该卡租约。

```bash
/usr/local/cuda/bin/ncu --target-processes all --nvtx --nvtx-include candidate/ \
  --metrics "$METRICS" --cache-control none --clock-control none \
  -o report --csv --page raw "$PY" "$PROBE" > raw.csv
/usr/local/cuda/bin/ncu --import report.ncu-rep --csv --page raw > reexport.csv
/usr/local/cuda/bin/nsys profile --sample=none --cpuctxsw=none \
  --trace=cuda,nvtx --output=trace "$PY" "$PROBE"
/usr/local/cuda/bin/nsys export --type=sqlite --output=trace.sqlite trace.nsys-rep
/usr/local/cuda/bin/nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_gpu_proj_sum \
  --format csv trace.sqlite
```

SQLite 关联先取 NVTX 范围内同一线程的 CUDA API，再按进程与 correlationId 匹配 GPU 活动，最后用 StringIds 解出内核名。与 nvtx_gpu_proj_sum 交叉核对。本次只验证单进程简单范围，多线程、嵌套和图回放仍需验收。

本机未入库的原始材料位于 `debug/v010-h20/`。其中 out 和 plus/out 保存报告、命令和导出，probe.py 与 plus/probe.py 保存探针，host/profile-1 保存项目回执，host.log 保存上下文失败，context_size.json 保存分项计数，audit.json 保存指标、事件及报告 SHA-256。仓库根目录执行 `PYTHONPATH=. .venv/bin/python debug/v010-h20/audit.py` 可重新读取本机报告。另运行 tests/unit/profile，44 项通过。
