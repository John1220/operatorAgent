# v0.18 · 终评、固定清单与恢复

该轮开发使用工具契约 34，沿用 15 个宿主工具。Python 和 DSH 插件需要用同一份工作树构建。P1–P5 的实测数据来自契约 33。本轮验证使用本地脚本模型和历史 H20 证据，未新增 SCNet 请求。

## 已落实的改动

**终评可以直接使用封存的候选。** [P2](p2.md) 专用模式的 5 次无效调用中，4 次因为模型只声明了 final，未重复提交源码。现在可直接调用 operator_verify，示例如下。

```json
{
  "run_dir": "/tmp/operator-task",
  "backend": "ssh",
  "host": "h20",
  "verification_purpose": "final"
}
```

保留原任务使用的 SSH 目标和所需连接参数。宿主优先读取账本最快合格候选，缺少合格性能记录时取最近完整通过 L2 的源码。按证据目录读取并核验封印、契约、源码、后端及已固定的 GPU 目标。独立终评仍占用预留额度并重新执行。没有可用源码或证据被改动时拒绝执行。显式换版仍要传源码和 override_reason。探索仍需 code 或 code_file 恰选一个。SSH 漏填 host 和非法 stop_after 在预留前拒绝。

**固定清单按源码身份推进。** 仅在明确要求全部测完一组已备好的文件时，向 operator_prepare 的原任务声明增加以下参数。普通开放式优化不传 candidate_plan。

```json
{
  "candidate_plan": {
    "level": "L3",
    "files": ["/tmp/kernels/01.py", "/tmp/kernels/02.py"]
  },
  "host_budget": {"max_verifications": 4}
}
```

- 需要不同源码的普通 UTF-8 Python 文件和绝对路径。顺序和内容哈希与预算同时冻结。起点和独立终评各单独留出一次额度。示例为 2 个文件、1 次起点和 1 次终评，起点源码另传 seed_source。若还需失败重试，应另留验证额度。
- 验证回执与恢复结果中的 host_task.candidate_progress 含完成数、剩余数、上次完成的文件和实际轮号，以及下一项路径和哈希。恢复时按 next_context 取下一项并补齐目标参数。清单不会自动运行候选。
- L2 清单要求完整正确性。L3 清单还要求有效且可留存的测量，未达到速度目标的有效测量也算覆盖。未通过或已撤销的结果不算完成。跳号、换稿、并行抢占同一清单、提前终评会在预留前被拒绝。已经派发的失败不退款。清单未完成且探索额度耗尽时以 candidate_plan_incomplete 结束。
- 这是严格的固定文件实验。若某个文件确有错误，原清单无法用不同源码代替它。需要边测边改的任务应沿用普通探索流程。

**恢复回包只保留一份候选摘要。** MCP 返回最近 20 条，附 candidates_total 和 candidates_truncated。保留完整最佳候选、所选版本、终评判定和证据路径。Python 仍可读取全部候选，原始测量保存在任务目录。为清单追加的提示明确给出下一项字段，提醒模型无需每轮重复读取 optimize。

## 回归验证

使用 [P5 覆盖实验](p5-guarded.json) 两条已完成账本。对起点和 10 个探索结果逐个截取历史前缀，用新版逻辑计算下一份源码。两组全部吻合。再用同一快照重建旧版恢复回包与新版 MCP 投影，按工具使用的 UTF-16 长度计量。墙钟字段的位数会引入少量波动。

| 原账本 | 旧回包 | 新回包 | 长度减少 | 自动选版与历史终评 |
|---|---:|---:|---:|---|
| 标准 | 约 60,730 | 约 20,150 | 66.8% | 同一哈希，第 11 轮 |
| 专用 | 约 60,730 | 约 20,160 | 66.8% | 同一哈希，第 5 轮 |

两条旧回包重建后均超过 48,000 的内联上限，新版均可容纳。这里没有重跑 GPU，也没有在两条终态账本上实际派发终评。缩减比例只代表单次恢复回包，端到端 Token 收益与成功率待测。

本轮选取的 Python 测试 415 项、Node 测试 15 项通过。真实 DSH 进程配合本地脚本模型与 fake 后端验证了独立终评、拒绝提前提交后继续按序测试及预算不丢失。离线核验也重新比对了 11 份历史 JSON。

```bash
py=.venv/bin/python3.12
"$py" -m benchmarks.experiments.v018.replay debug/v018/guarded
"$py" -m benchmarks.experiments.v018.check debug/v018
"$py" -m pytest -q tests/unit/test_host_task_budget.py tests/unit/test_host_resume.py \
  tests/unit/host tests/unit/test_host_workflow.py tests/hygiene tests/unit/v018 \
  tests/unit/v017 tests/unit/test_mcp_server.py
OPERATOR_AGENT_PYTHON="$PWD/$py" OPERATOR_AGENT_TEST_DSH_HOST_BUDGET=1 \
node --test integrations/dsh-operator/test/operator-preset.test.mjs \
  integrations/dsh-operator/test/host-lifecycle-host.test.mjs
```

## 后续实测

已用精简插件作基线，完成[增量回执的 H20 真实对照](incremental.md)。另一个值得独立验证的方向是 P4 异步验证的轮询次数和终评前模型预算保留。
