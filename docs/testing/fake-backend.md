# 无 GPU 的组件功能检查

`FakeBackend` 是显式选择的离线后端，不检查本机 CUDA、不连接 SSH，也不根据本机是否有 GPU 切换路径。它实现现有 `Backend` 接口，接入正常的输入回读、验证、预算、归档、状态流程。

> **2026-12-08 起本文换了口径**：旧内层循环（`operator_run` / `operator_repair` / `operator_bench`）
> 与 `legacy` 工作流模式一并退役，写核回到外层模型。所以「跑一次」不再是「让本包自己生成、
> 自己修复、自己跑完一整段」，而是**你自己写核**，本包负责冻结契约、判定、执行与记账。
> 决策与影响面见[旧内层循环退役记录](../architecture/legacy-loop-retirement-20261208.md)。

脚本模型支持 **ReLU、matmul**；候选使用 CPU Python/NumPy，不能用它检查 Triton/CUDA 编译或 GPU 数值正确性。

## 运行一次

使用项目的 Python 环境（需安装 NumPy），把运行目录放在仓库外：

```sh
FAKE_RUN_ROOT=$(mktemp -d /tmp/operator-agent-fake.XXXXXX)
python -m operator_agent prepare \
  --dsl python --request relu --shapes 8,16 \
  --run-dir "$FAKE_RUN_ROOT/run"

cat > "$FAKE_RUN_ROOT/cand.py" <<'PY'
import numpy as np
def kernel(X):
    return np.maximum(X, 0)
PY

python -m operator_agent verify \
  --run-dir "$FAKE_RUN_ROOT/run" --code-file "$FAKE_RUN_ROOT/cand.py" --backend fake

python -m operator_agent status --run-dir "$FAKE_RUN_ROOT/run"
```

`prepare` 建一个**有界**的 host 任务（额度用 `--max-verifications` / `--wall-clock-s` 改），
`verify` 判定你给的那份源码，`status` 读回任务账本。**本包不产生模型调用** —— 写核在你那边，
所以不需要模型地址或密钥，不读取密钥文件、不发送 API 请求；已有 LLM 环境变量也不会让这条流程变成真实调用。

`verify` 的预期结果（实测）：

```json
{
  "ok": true,
  "levels": {"L1": true, "L2": true, "L3": false},
  "execution_context": {"mode": "fake", "test_only": true, "gpu_acceptance": false}
}
```

这里 L1/L2 表示 **CPU 候选**通过了现有语法、接口和完整正确性套件；L3 明确不具备 GPU 验收资格。
`status` 的 `phase` 是 `awaiting_host`（还有探索额度），`host_task.latest_verification` 之外的那格
`latest_verification.full_l2_passed` 为 `true` 表示账本确实记着一次完整 L2 通过。

**不能据此声称 GPU 算子交付成功**：L3 的 `FAILED` 与 `validity=uninformative` 是预期行为 ——
fake 读数没有 GPU 验收资格。

### 独立终评

同一个任务里再验一次同一份源码、但标成独立终评，走的是另一条预算预留：

```sh
python -m operator_agent verify \
  --run-dir "$FAKE_RUN_ROOT/run" --code-file "$FAKE_RUN_ROOT/cand.py" --backend fake \
  --verification-purpose final
```

终评完成后 `status` 的 `phase` 变成 `final_complete`，`host_task.terminal` 为 `true`。
终评要求**同一份源码**已完整通过 L2 —— 换源码就不是终评了。

## 场景与硬件规格

`FakeBackend` 的场景注入（`compile-repair` / `correctness-repair` / `timeout` 等）原本服务于
旧内层循环的「生成 → 判 → 修」闭环：它要有一份**模型生成的**源码才能注入编译失败或数值错误。
那条闭环退役后，产品面不再暴露场景开关 —— 现在 `backend=fake` 走的是默认场景
（`success`）。这些场景仍是 `FakeBackend` 内部的能力（测试用），但**没有产品入口**。

`--fake-profile small|large|unknown` 同理：它提供声明式规格（`small`/`large` 的每 SM 共享内存
为 48/228 KiB，`unknown` 缺失这项信息），不对应真实卡型，不伪造 GPU UUID、驱动或真实性能。
换 profile 会改变后端指纹。

## 取消

前台长工具（`verify`）走**受监督的 worker**，所以它有 `invocation_id`，也就有取消入口：

```sh
python -m operator_agent cancel --run-dir "$FAKE_RUN_ROOT/run" --invocation-id <调用返回的ID>
python -m operator_agent status --run-dir "$FAKE_RUN_ROOT/run" --invocation-id <调用返回的ID>
```

核对终态 `cancelled` 与 `cleanup.worker_reaped`；清理无法证明的字段仍保留 unknown。

注意与旧流程的区别：旧流程里被取消的是一整段无人值守运行（`autonomous.json`），
现在被取消的是**一次调用**；host 任务本身有墙钟上限，跑不完自己到期。

## Fake GPU 配真实模型

**这条在退役后没有了**：真实模型调用只发生在旧内层循环（自己生成、自己修复）里，
产品面不再有任何工具会调模型 —— 写核在外层模型那边，本包只冻结契约、给材料、判定、执行。

`FakeBackend` 内部仍保留 `llm=live` 这档配置（给测试用），但没有产品入口。

## MCP 的对应调用

`operator_verify` 同样可选 `backend=fake`：

```json
{
  "code": "import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0)\n",
  "backend": "fake",
  "run_dir": "/tmp/operator-agent-fake-example"
}
```

（`run_dir` 必须先由 `operator_prepare` 建成一个有界的 host 任务。）
`operator_verify` 的回包刻意**不带整本账本**：账本每轮长一条，整本塞进回包会让回包随轮次线性长大，
而外层模型是直接读这个 JSON 的。逐条回执在 `verify-N/`，账本在 `journal.jsonl`。

## 结果隔离与租卡前后的分工

host 任务目录保存 `declaration.json`、`contract.json`、`host-task-policy.json`、`journal.jsonl`、
`verify-N/`（候选、报告、证据）、`tool-calls/` 与 `output/` 内的产物。报告开头显示
`FAKE / test_only`；启动、运行、异常、超时、取消和完成结果均保留 `execution_context`。

性能读数不能获得验收、调优、进度或生产入库资格，即使固定加速比达到门槛，也不把 L3 判为通过。
正向语料不会因这次 fake 运行入库。

建议日常先跑 fake 后端，检查组件功能；租到 GPU 后再用 `ssh` 后端读取实际硬件/运行时、检查资源限制，
验证 Triton/CUDA 编译、GPU 正确性和同卡性能。不同卡型的成绩按各自设备身份留存，fake 数值不能补齐
一期对照实验或真机验收。

相关实现回归为 `tests/unit/fake_backend/`，覆盖实际候选执行、证据标记、隔离、墙钟、取消，
以及传输/硬件失败。

## 本次验证记录

- 2026-12-08（退役后）：实跑 CLI `prepare → verify --backend fake → status`，
  `verify` 回包 `levels={L1:True,L2:True,L3:False}`、`execution_context.test_only=true`、
  `gpu_acceptance=false`，回包 8968 字节（模型直接读得完）；`status` 的 `phase=awaiting_host`、
  `latest_verification.full_l2_passed=true`。这些记录只证明源码树的离线组件检查，
  不是发布工件或真机 GPU 验收。
- 2026-11-02（退役前）：`python -B -m pytest tests/unit tests/hygiene tests/acceptance/fake_backend -q`
  **5718 passed、1 skipped**，其中 fake 专项 52 项；当时还通过实际 CLI 启动 ReLU 任务并查询终态：
  `done`，L1/L2 通过、L3 不通过，`validity=uninformative`、`test_only=true`。这条记录保留原身份，
  不代表当前接口还能跑出同样的 `phase=done`（内层循环已退役）。
