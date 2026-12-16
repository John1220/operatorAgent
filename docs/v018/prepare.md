# v0.18 · 契约 35 的任务准备与本地回归

[逐请求回放结果](prepare.json) · [离线回放程序](../../benchmarks/experiments/v018/prepare.py) · [契约 34 原始实验](natural34.md) · [本地用例](../../tests/unit/v018/test_prepare.py)

**契约 35 修复了融合默认语义误拒、无效起点被封存、仅验正确性时意外执行 L3 三个问题。** 2026-12-16 在本地回放上轮三组 24 个会话中的 41 次准备尝试，40 次实际送达 MCP。另一次被 DSH 拦截，未进入 Python 工作流。

## 回放结果

| 契约 34 的记录 | 次数 | 契约 35 用原参数重放 |
|---|---:|---|
| 融合残差 LayerNorm 被拒 | 13 | 12 次直接通过。另 1 次准确指出起点误填文件路径 |
| 原来已成功准备 | 20 | 19 次通过且判据哈希一致。另 1 次拦下 Softmax 的 `empty` |
| 未知参数 | 7 | 全部仍拒绝，包括误传 `backend`、`host` 和拼写错误 |
| 宿主拒绝变更目录 | 1 | 保留原记录，不绕过宿主重放 |

**起点纠正。** 两条起点错误都没有写入任务契约、种子或预算。各自只删掉 `seed_source`，在同一临时目录重试均通过。重试单列，不计入原始 40 次。13 条融合请求均核对了与标准声明相同的契约哈希及全部 32 个 L2 用例，其中 1 条在重试时核对。

**停止条件。** 上轮 10 个实际执行过 L3 的会话涉及 10 次探索和 7 次独立终评。按原声明重新准备后，10 个任务的持久策略及回包均为 `stop_after=L2`。本地 fake 后端另测了数值失败、修复、恢复、显式源码终评与封存源码终评，确认未生成 L3 判定，独立终评重新执行。

回放更换了临时目录，沿用原实验传输层预算。逐条独立处理重试，避免前一条成功后改变后续输入。回放不运行历史候选，也不重建模型后续决策。未新增真实模型请求或 GPU 执行，不能从这些次数推算 Token 节省、修复轮数或终评成功率。

## 使用方式

只验正确性的任务建议在 `operator_prepare` 顶层显式传入 `stop_after`。下面是修复原稿的声明示例。

```json
{
  "operator": "fused_layernorm_residual",
  "request": "修复融合残差加法与 LayerNorm，eps=1e-5，无 affine。只做正确性到 L2，不做性能测量。",
  "precision": "fp16",
  "shapes": [[32, 6144]],
  "dsl": "triton",
  "hardware": "h20",
  "run_dir": "/tmp/operator-fused-repair",
  "stop_after": "L2"
}
```

- **融合语义。** [参考检查](../../operator_agent/decide/correctness_profiles.py)仅对已注册的融合残差 LayerNorm 识别明确的默认值。非默认或冲突的 eps、启用 affine、改轴等声明仍拒绝。保留原文、参考、容差和套件。
- **起点源码。** [准备入口](../../operator_agent/app/hitl_tools.py)在冻结前检查占位符、误填路径和空实现。已有正确源码、需要建立 L3 性能基线时才传 `seed_source`，内容按原字节封存。从零实现或修复错误时省略。要复现原稿，使用 `operator_verify` 的 `code_file` 或 `code` 提交，后续照常修复和独立终评。
- **验证上限。** [宿主预算](../../operator_agent/execute/host_task_budget.py)把上限保存在 `host-task-policy.json`，由 `host_task.stop_after` 回显。L2 任务可显式做 L1 编译探索，越级 L3 或 L1 终评会在预留前被拒绝。L3 允许性能测量。显式 L2 与性能基线、速度目标、L3 清单、噪声预检、Attention 性能实验或框架验收冲突时，先核对声明。
- **兼容性。** 省略上限时，仅在新宿主任务中识别明确的中英文仅验 L2 指令。单独提及 L2、备注、开放式任务和结构化性能目标不触发这一默认值。已有任务保留原策略。DSH 仍检查任务、插件与 Python 的契约版本，旧任务用原配套版本继续。

## 本地复验

| 验证范围 | 结果 |
|---|---|
| Python 默认测试集，按 serial 标记分开运行 | 非串行 5,545 通过、3 跳过，串行 31 通过 |
| 独立安装验证 | 离线构建 wheel 和 npm 包，在新 Python 3.12 环境补跑安装验收通过。合并后 Python 5,577 通过，剩余 2 项依赖 CUDA 或 Triton |
| DSH 插件 | 238 项通过。用打包后的插件与 wheel 再测同目录纠错、跨会话恢复，两项均通过 |
| 历史报告 | 契约 33、34 的 17 份 JSON 均与原始记录复算一致 |

第一条回放命令需要原始会话目录、Node 和 zstd。核对回放时单独检查实际工具版本。契约 37 另检查新 Attention 套件的完整九例，并重建旧八例核对原始哈希。单元测试和 DSH 脚本模型测试不依赖原始会话。DSH 测试使用本机安装的 DSH、隔离的临时配置和本地 HTTP 服务。

```bash
set -eo pipefail
py="$PWD/.venv/bin/python3.12"
"$py" -m benchmarks.experiments.v018.prepare debug/v018/regression | "$py" -c '
import json, sys
old, new = json.load(open("docs/v018/prepare.json")), json.load(sys.stdin)
assert old.pop("tool_version") == 35 and new.pop("tool_version") in (35, 36, 37) and old == new'
"$py" -m pytest -q tests/unit/v018 tests/unit/host tests/unit/test_host_task_budget.py tests/unit/test_hitl_tools.py tests/unit/test_mcp_server.py tests/hygiene
export OPERATOR_AGENT_PYTHON="$py"
cd integrations/dsh-operator
OPERATOR_AGENT_TEST_DSH_HOST_BUDGET=1 OPERATOR_AGENT_TEST_DSH_MODEL_RELAY=1 \
  node --test --test-concurrency=2 test/*.test.mjs
```
