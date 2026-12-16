# v0.18 · 固定清单的 generate 上下文对照

[逐轮核验数据](generate.json) · [实验与审计代码](../../benchmarks/experiments/v018/generate.py) · [专用预设](../../integrations/dsh-operator/operator-preset.mjs) · [前一轮增量验证回执](incremental.md)

**两组均按序实测十个候选，独立终评各通过 15/15 个正确性用例。精简 generate 后，总用量从 479,393 降至 348,174 Token，减少 131,219 Token（27.37%）。** 精简组有一次参数错误，模型调用多了 1 次，重试已计入总量。两组均未达到冻结的 1.2× 速度目标。

## 本轮只改变生成材料的展示

2026-12-15，两组都使用 DSH headless 专用 Harness、工具契约 34、相同的 15 个工具、增量验证回执和 SCNet DeepSeek-V4.1-Flash-1017-Event，思考强度 low。上一轮的 H20 GPU 6 在本轮启动时繁忙，因此两组均改用 GPU 3，先完整组后精简组，独立目录、独立预检、串行执行。每组一条轨迹，使用同一套 FP16 4096³ MatMul 起点和[十个候选](../../benchmarks/experiments/v018/sweep.py)。两组提示均要求恢复任务后读取一次 generate。每组上限 48 次绑定后模型请求、12 次验证（起点、十次探索、一次终评）和 5,400 秒。

实验在启动前复制两份插件。完整组只关闭 generate 精简逻辑。离线核验比对两份插件、设备 UUID、起始源码、冻结契约、候选顺序及完整上下文哈希。两份完整上下文的 SHA-256 相同，均为 `367375af63e44a03af839912e4d6d40a2eca8e51f8fe43dbffa1ccfb759f8e00`。

固定清单已可执行时，预设在首次显式读取 generate 后向模型提供 `view=plan_generate`，保留任务、完整契约、输入、接口、硬件和后端限制、测试意图、用例总数、反作弊规则、预算、下一项路径和源码哈希。逐例数据、代码生成规约和模板存在原始证据中。相同 Agent、任务和后端再次读取可获得完整材料。开放式开发、待验证起点、验证进行中、绑定异常或材料不完整时，仍提供原回包。Python 继续生成和检查完整材料，原始回包大小限制仍生效。

## 模型用量

| 指标 | 完整 generate | 精简 generate |
|---|---:|---:|
| 实发请求 / 绑定后请求 | 14 / 13 | 15 / 14 |
| 非缓存输入 Token | 160,412 | 34,731 |
| 缓存读取 Token | 314,368 | 309,248 |
| 缓存写入 Token | 0 | 0 |
| 输出 Token | 4,613 | 4,195 |
| **总 Token** | **479,393** | **348,174** |
| 峰值输入 Token，含缓存 | 48,801 | 36,505 |
| 看到成功回包前的总 Token | 25,929 | 41,752 |
| 从首次看到成功回包到结束的总 Token | 453,464 | 306,422 |
| 无效工具调用 / 重复读取验证证据 | 0 / 0 | 1 / 0 |

精简组第一次调用 generate 时多传了只适用于 profile_detail 的 limit，宿主返回 profile_page_invalid。模型自行更正，未占用 GPU 验证额度，也未生成多余的上下文文件。完整组第 3 次请求看到了生成材料，精简组第 4 次才看到。两组从这一请求起各有 12 次请求，这段用量相差 147,042 Token（32.43%）。端到端结论采用包含前序请求和失败成本的 **27.37%**。实测后补充了 offset 和 limit 的工具参数说明，已用本地测试核验拒绝及恢复行为，尚未用 SCNet 复测说明对误用率的影响。

### 成功回包及后续重放

| 指标 | 完整 generate | 精简 generate |
|---|---:|---:|
| 首次发给模型的 generate 正文，B | 45,983 | 5,925 |
| 后续 11 次历史重放，B | 505,813 | 65,175 |
| 读到回包时输入净增长，Token | 14,256 | 1,927 |
| 所有工具历史重放，B | 835,904 | 412,805 |

generate 的正文和重放字节数均减少 **87.11%**。额外的错误回包为 112 B，它的 1,344 B 历史重放计入精简组所有工具的重放量。字节按模型请求中的工具结果以 UTF-8 计量，输入净增长取相邻请求的输入 Token 差，包含其他历史。全部 29 次请求都有 API 用量，27 次绑定后的请求与宿主账本逐条一致。缓存命中情况和服务端价格会影响费用，不能将 Token 降幅直接视为费用降幅。

## 独立终评

| 指标 | 完整 generate | 精简 generate |
|---|---:|---:|
| 按序完成 / 有效测量 | 10/10 | 10/10 |
| 修复轮数 / 提前终评次数 | 0 / 0 | 0 / 0 |
| 独立终评正确性 | 15/15 | 15/15 |
| 账本选版 | 第 5 轮，04.py | 第 11 轮，10.py |
| 起点 → 独立终评，ms | 1.034304 → 0.986528 | 1.032352 → 0.984224 |
| 终评相对 PyTorch 参考 | 1.0515× | 1.0540× |
| L3 测量有效 / 达到 1.2× 目标 | 是 / 否 | 是 / 否 |

两组都省略了终评源码参数，宿主在第 12 轮独立重跑账本推荐版。完整组第 11 轮相对当前最佳降低延迟 0.2967%，落在 0.576549% 噪声带内，账本保留第 5 轮。精简组第 11 轮降低 0.6704%，超过 0.1% 噪声带，账本更新了选版。两次终评使用的源码不同，无法据此归因内核加速。每组仅一次，共享卡、缓存命中和模型行为都会波动，结论限于本轮固定清单。

本轮精简组 resume 重放 190,619 B，占所有工具历史重放的 46.2%。后续[恢复回包对照](resume-context.md)单独核验了恢复后的选版、下一份文件和剩余预算。

## 复验

在仓库根目录用本机原始记录离线重建，不发模型请求或 GPU 任务。

```bash
py=.venv/bin/python3.12
"$py" -m benchmarks.experiments.v018.generate debug/v018/generate > /tmp/v018-generate.json
cmp /tmp/v018-generate.json docs/v018/generate.json
"$py" -m pytest -q tests/unit/v018
OPERATOR_AGENT_PYTHON="$PWD/$py" OPERATOR_AGENT_TEST_DSH_HOST_BUDGET=1 \
node --test integrations/dsh-operator/test/operator-preset.test.mjs \
  integrations/dsh-operator/test/host-lifecycle-host.test.mjs
```

如需新一轮实测，使用已配置的 DSH、SCNet 和 SSH 别名 h20，指定全新输出根及空闲 GPU 编号。该命令会消耗模型和 GPU 资源。

```bash
.venv/bin/python3.12 -m benchmarks.experiments.v018.generate debug/v018-new/generate --execute 3
```
