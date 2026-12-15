# v0.14 P1 · 通用 Operator Agent 的 SwiGLU 验收

2026-12-13 · [安装态整模验证](../installed/README.md) · [验证清单](../h20-matrix.csv)

## 接入范围

- MCP 工具协议 32。通过标准 `operator_prepare`、`operator_context`、`operator_verify`，模型直接提交完整 Python/Triton 源码。保留宿主预算、GPU UUID 租约、静态检查、执行防护、输入回读、独立终评和终评后关闭开发。无需调用之前的表达式工具或搬运回执。
- 声明使用 `request=qwen3-swiglu-bf16-v1`、`operator=swiglu`、`precision=bf16`、`hardware=h20`、`dsl=triton` 和 `required_caps=["real_device"]`。一次选一个 Prefill 计时形状。BF16 仍仅接受登记过的 Qwen3 工作负载。
- 接口为 `kernel(gate, up)`，两份同形连续 BF16 张量，形状为 [1, M, 6144]。先在 FP32 计算 SiLU，再舍入 BF16，然后与 up 相乘，输出同形同设备 BF16。契约冻结 atol=0、rtol=0、rho=1。L2 对六组 Prefill/Decode 输入全量比较，并核对重复输出。L3 同窗计时仅覆盖 [1,4096,6144]，不能推导其他形状或整模收益。
- 六组开发输入来自原先 Qwen3-1.7B 第 1 层真实投影输出。每个文件按 gate、up 顺序保存两份 BF16 原始位，控制端以 int16 无损搬运。设备端在执行前回读两份输入。相同 Decode 形状保留独立内容摘要。所用输入不允许回退到随机 seed。
- 独立复验更换文本与层。128、1024、4096 分别使用第 5、13、26 层，各含 Prefill 和首个 Decode。与开发集同形，考察输入分布变化。DSH 会话只得到开发目录，定版后另开工作目录和进程绑定终评源码，校验摘要并做 L2，未将留出结果用于选版。独立复验的预算状态停在单次 L2，不冒充又一轮 L3 终评。

## H20 结果

[通用工具回执摘要](evidence.json) · [固定源码](../../../remote_scripts/qwen/kernel.py) · [DSH 从零提交的完整源码](dsh_candidate.py) · [独立输入清单](fresh.json)

Python 3.12.16 控制端安装 wheel，远端 Python 3.12.14、Torch 2.14.0+cu130、Triton 3.8.0。控制端开发 wheel SHA256 为 `3677bc8c61ebc5fd1a704bce01f201bc67181ee76cc4abef6638d1ac97de1725`。输入由 Qwen3 模型环境采集，算子复验使用通用工具的受信运行栈。

| 终评项 | 固定候选 | DSH 自主候选 |
|---|---:|---:|
| L1、完整 L2、L3 | 通过 | 通过 |
| 开发 / 留出 | 6/6、6/6 | 6/6、6/6 |
| PyTorch eager 中位时间 | 91.840 µs | 91.456 µs |
| 候选中位时间 | 49.664 µs | 49.472 µs |
| 加速比 | 1.8492× | 1.8486× |
| 基线 / 候选额外峰值显存 | 96 / 48 MiB | 96 / 48 MiB |
| 任务账本计时 | 83.53 s | 115.51 s |

两条主任务均到达 final_complete。DSH 共 5 个模型步骤，首次 prepare 绑定预算，之后账本记录 4 次已回答的模型调用。探索和终评各一次，共使用 2/4 次验证预算。探索首版即通过，未发生自动修复。两次验证的源码摘要一致，终评重新测量。没有手工复制回执。两组所有开发及留出输出摘要逐一相同。

共享 H20 上两个终评的启动地板均为 20.24 µs。读数属于 degraded，允许本轮判定，禁止持久化为性能知识。两个候选分开运行，不能由微小差值认定某个候选更快。没有将新候选替换到整模，保留此前的 1024 选用、128 和 4096 回退结论。

## 如何复验

在仓库中用 Python 3.12 构建 wheel，安装到独立控制端环境。通用 MCP 和 CLI 从安装环境加载，实验驱动使用源码树。沿用上一轮的捕获目录和已封存 captures.json 摘要，在采集机的空目录执行 [export_swiglu.py](../../../benchmarks/experiments/v014/export_swiglu.py) 并将六个 bf16 文件传回控制机。使用 [session.py](../../../benchmarks/experiments/v014/session.py) 的 fresh 模式另采六个样本，输出目录为 RUN/fresh。DSH 需要可用的本地 headless 模型配置。以下命令固定使用 H20 设备 2，GPU 填该设备的完整 UUID。

```bash
common=(--control "$CONTROL" --python "$GPU_PYTHON" --gpu "$GPU")
agent=(python3.12 -m benchmarks.experiments.v014.general)
"${agent[@]}" "${common[@]}" --cases "$DEV" --output "$RUN/fixed32" --source remote_scripts/qwen/kernel.py
"${agent[@]}" "${common[@]}" --cases "$DEV" --output "$RUN/dsh32"
for arm in fixed32 dsh32; do
  "${agent[@]}" "${common[@]}" --cases "$RUN/fresh" --output "$RUN/$arm-check" \
    --source "$RUN/$arm/session/run/verify-2/candidate.py" --recheck
done
python3.12 -m benchmarks.experiments.v014.audit "$RUN"
```

上述复算针对本轮首版通过、第二轮终评的两组轨迹。若新会话出现修复轮次，应根据终评账本定位实际源码，不能把第二轮直接当作终评。完整原始日志与张量留在本地 debug，归档只含去路径的关键证据。复算程序会核对证据成员摘要、任务预算、六个输入、确定性重复、输出摘要、设备、工具顺序和留出分离。

## 反例

从固定候选移除 SiLU 结果转 BF16 再转回 FP32 的一行，使其直接与 up 相乘。独立任务 negative32 通过 L1，主输入 L2 匹配率仅 73.68%，首个错误元素为索引 3，最大绝对误差 0.03125。流程在 L2 拒绝该候选，未运行后续套件、L3 或终评。工具调用本身返回成功，因此验收必须检查 levels 和账本终态。
