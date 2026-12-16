# v0.18 · 契约 36 的错误分类和修复证据

[契约 35 实测](natural35.md) · [逐轮离线回放](repair36-replay.json) · [契约 36 真实模型回归](natural36.md) · [回放与审计代码](../../benchmarks/experiments/v018/natural36.py)

2026-12-16。契约 35 留下 10 条失败探索记录，其中 2 条在实际输入首次启动时发生 JIT 编译错误。原来的路由将这 2 条和另外 8 条数值失败都归为 `numeric`。契约 36 对相同源码、相同验证记录重新分类，得到 **2 条 compile、8 条 numeric**。回放只读取原始封存文件，不执行候选、不调用模型、不改变历史成绩。

## 编译发生在哪一步

L1 通过后，Triton 仍可能在 L2 首次启动或针对特定用例特化时失败。[路由](../../operator_agent/decide/failure_route.py)复用[编译器证据校验器](../../operator_agent/decide/compile_evidence.py)，核对原始源码哈希、JIT 函数、语法树节点及其位置。候选设备、输入保真度和传输结果必须支持该判断。参考身份不明或传输结果未知时，保留暂停路径。

| 契约 35 的真实失败轮 | 原路由 | 新路由 | 完整候选位置 | 未执行用例 |
|---|---|---|---|---:|
| 专用组 MatMul 第二轮 | numeric / debug_fix | compile / fix | 第 61 行，列 4–69 | 15 |
| 精简组 Attention 第二轮 | numeric / debug_fix | compile / fix | 第 65 行，列 16–58 | 8 |

行号从 1 开始，列号按 UTF-8 字节从 0 开始，结束列不含在内。编译器片段中的相对行号可能与完整文件不同。MatMul 的定位点是写回操作，其输入地址的列索引维度有误。位置只说明编译器在哪个节点遇到问题，修复还需要检查该节点的输入。原有 L1、L2 判定、验证预算、独立终评及参考标准均保持不变。

## 如何读数值证据

三个模式都能在 `operator_context(phase=repair)` 的 `feedback.repair_evidence` 读取[结构化事实](../../operator_agent/generate/diagnostics/repair.py)。[专用预设](../../integrations/dsh-operator/operator-preset.mjs)自动请求同轮上下文，将有限的计数、坐标和示例放进原有 4,096 字符上限内。原始日志、候选代码和任意错误描述不进入新增摘要。缺失证据时允许显式读取材料。

| 融合任务回放 | 连续布局 | 非连续布局 | 非连续失败且同输入连续通过 |
|---|---:|---:|---:|
| 原稿，6 个会话各自复现 | 17 过、5 败 | 5 过、5 败 | 3 例 |
| 首修未完全通过，2 个会话 | 22 过、0 败 | 5 过、5 败 | 5 例 |

- 根据冻结套件逐项核对 case ID、形状、dtype、布局和模式。仅在完整且数值可比较时汇总。没有执行的用例不能证明算错。
- 按输入定义、种子、标量与取值模式匹配对照。首修后两份候选的失败都集中在 8×33 的非连续输入。由此建议优先核对列步长。此提示是待验证的假设。
- 同任务的相邻验证若满足契约、执行目标、实现和证据完整性要求，按用例身份汇总变化。两次均为 5 例修好、5 例仍失败、22 例持续通过、0 例新失败。前一轮文件缺失或不匹配时省略变化。
- 上轮的融合公式常量解析问题仍在准备阶段单独跟踪。本次保持已有声明、参考和容差语义。

## 本地验证

| 范围 | 结果 |
|---|---|
| Python 默认非串行测试 | 5,579 通过，3 跳过 |
| 串行测试 | 31 通过 |
| 另建 Python 3.12 虚拟环境，离线安装新 wheel 及打包插件 | 补跑安装验收通过。合计 5,611 通过，剩余两项依赖本机 CUDA 或 Triton |
| DSH 插件，含真实宿主和脚本模型测试 | 240 通过 |
| 旧实验 | 19 份 JSON 逐字节复算一致。另 1 份 prepare 回放只有工具版本号 35 → 36 不同 |

测试中出现多线程进程使用 `fork()` 的弃用警告和非有限值测试的浮点警告。离线回放不能衡量模型修复成功率或 Token 收益。下列命令在原始会话目录完整的本机运行。

```bash
set -eo pipefail
py="$PWD/.venv/bin/python3.12"
"$py" -m benchmarks.experiments.v018.natural36 debug/v018/natural35 --replay | cmp - docs/v018/repair36-replay.json
"$py" -m pytest -n 6 -m "not serial" -q
"$py" -m pytest -m serial -q
export OPERATOR_AGENT_PYTHON="$py"
cd integrations/dsh-operator
OPERATOR_AGENT_TEST_DSH_HOST_BUDGET=1 OPERATOR_AGENT_TEST_DSH_MODEL_RELAY=1 \
  node --test --test-concurrency=2 test/*.test.mjs
```
