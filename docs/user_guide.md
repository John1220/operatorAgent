# Operator Agent 用户使用文档

> **v0.7.2 DSH 用户请先看 [自助试跑指南](testing/v072-quickstart.md)。**
>
> ⚠️ **2026-12-08**：旧内层循环（v0.5 的独立 agent 工作流）**整体退役** ——
> `Conductor` / `Router` / `Planner` / `DesignerAgent` / `CoderAgent` / `FixerAgent` /
> `SearchAgent` 与工具面 `operator_run` / `operator_repair` / `operator_bench` 都已
> **物理删除**。本文现在描述的是**宿主路径**（prepare → verify → status），
> 写核由**外层模型**负责。退役清单与覆盖缺口见
> [旧内层循环退役记录](architecture/legacy-loop-retirement-20261208.md)。

## 目录

1. [项目简介与核心功能概述](#1-项目简介与核心功能概述)
2. [安装部署与环境配置](#2-安装部署与环境配置)
3. [基础功能使用指南与操作示例](#3-基础功能使用指南与操作示例)
4. [高级配置参数说明](#4-高级配置参数说明)
5. [常见问题与故障排查指引](#5-常见问题与故障排查指引)
6. [验证链路上的门与判决档位](#6-验证链路上的门与判决档位)

---

## 1. 项目简介与核心功能概述

### 1.1 项目简介

**Operator Agent** 是一个基于大语言模型（LLM）驱动的 GPU 算子自动开发框架，支持 Triton DSL 生成高性能矩阵乘法、Softmax、Attention 等 GPU 算子。

**版本**: v0.5.0

### 1.2 核心功能

| 功能模块 | 说明 |
|---------|------|
| **宿主路径驱动** | 外层（DSH / 人 / 脚本）写核，本仓提供**冻结回合**（prepare）、**判定**（verify）与**状态查询**（status）。判定层不生成、不修复、不搜索 —— 生成/修复/搜索原来住在旧内层循环里，2026-12-08 已物理删除 |
| **三级验证体系** | L1 编译验证（含静态接口契约门）、L2 功能验证 + 反作弊、L3 交错 A/B 性能验证；L3 读数先分「测量有效性」档位再决定它能驱动哪些决策 |
| **远程执行支持** | 支持 SSH/HTTP/Local 三种模式远程执行代码；共享 GPU 机器上可固定卡号（见 4.2） |
| **运行留痕** | 每轮判定的进度输出写进**运行目录**的 `verify-N.log`，完整明细在 `report.md` / `verify-N.json`；产物快照落在 `output/`（`OPERATOR_AGENT_OUTPUT_DIR` 可改址） |
| **两级跨运行记忆** | 正样本 `KernelDatabase` 与负样本 `FailureDatabase`，都是追加式本机 JSONL；写入要过入库门，负样本还要过复发门与类别门（见 6.5、6.6）。**检索方现在是宿主** —— 内层的 Designer/Coder/Fixer 检索随旧内层循环退役 |

### 1.3 架构设计

```
宿主（DSH / 人 / 脚本）
    ↓  声明：显式字段，不做关键词推断
IntentParser / declaration_from_request  (只产提案，不改写冻结后的契约)
    ↓
prepare —— 冻结成「回合」：契约 + 契约自带的输入 + 可复算的身份
    ↓
外层模型写核  ← 写核不在本仓里（2026-12-08：写核回到外层）
    ↓
verify —— 判定层（不生成、不修复、不搜索）
    ├── L1: 接口契约门 (静态, 不占 GPU) → 语法 → 远程编译
    ├── L2: 功能验证 + 反作弊          ← 绝对/相对 AND 容差, 按精度分档
    └── L3: 交错 A/B 性能 + Roofline   ← 输出先过「测量有效性」分档
    ↓  两格必须**一起读**：route（处方）与 eligibility（五位资格）
status / report.md / verify-N.json
    ↓
ArtifactStore (产物快照) → output/<kernel_type>/<hardware>/<时间戳>_<id>/
    ↓
入库门 persist_decision() → 只有「可信 + 出处对 + 未污染 + 真的加速」才写进跨运行经验库
```

四条读图要点：

1. **通过 ≠ 生效**。每轮的性能读数先被分档（`valid / degraded / uninformative`），
   档位决定它有没有资格去禁用配方、累计停滞、或写进经验库 —— 详见第 6 章。
2. **两级记忆**。正样本（成功且可信的核）与负样本（失败签名）都是本机 JSONL 文件，
   默认落在 `output/` 下且不进仓库；**谁来检索由宿主决定**（旧内层循环退役后，
   内层的检索方没有了）。
3. **候选代码的每次执行都在反作弊屏蔽区内**（静态 AST 审计 + 运行时 `shield_torch` 两层），
   见 6.8。
4. **远端失败的原因不带连接信息**。传输层异常（超时、scp 失败）的原文里其实**就是整条命令**，
   含 `-p <端口>`、`-i <密钥路径>` 与 `<用户>@<主机>`；这些文本会进 `result.json` 与失败签名，
   所以落盘前先过一道掩码（`measurement.safe_error_text`）：保留「是哪一类失败、
   哪一步、超时多久」，摘掉地址类信息。**候选代码自己的报错原样保留** —— 那是被修对象的信息。

英文/源码视角的同一张图见设计规范 [`docs/design/autonomous-operator-agent-design.md`](design/autonomous-operator-agent-design.md) §2.1（一次运行的流水线）与 §2.2（五平面目标架构）；当前实现状态与守卫见 [`docs/status/autonomous-operator-agent-status.md`](status/autonomous-operator-agent-status.md)。

### 1.4 支持的硬件与 DSL

| 硬件 | 支持的 DSL |
|------|-----------|
| nvidia_gpu | triton, cuda_c, python |
| mock_gpu | python, triton |
| ascend | python |

---

## 2. 安装部署与环境配置

### 2.1 环境要求

- Python >= 3.9
- NVIDIA GPU（远程验证时）或 MockGPU（本地测试）
- SSH 访问权限（远程执行时）

### 2.2 安装步骤

```bash
# 克隆项目
git clone <repository-url>
cd operatorAgent

# 安装依赖 —— 本仓库**没有 requirements.txt**（依赖极少，直接装）
pip install numpy            # 必需：参考实现 / MockGPU
pip install torch triton     # 真机执行才需要（跑 MockGPU 与单测不需要）
```

**开发与自测**（都不需要 GPU / LLM）：

```bash
# 全部单元测试（~2000 条，一分钟内）
python -m pytest tests/ -q

# 单个文件 / 单个用例
python -m pytest tests/unit/test_run_contract.py -v

# 真机端到端（需要 GPU 与 SSH）
# ⚠️ 2026-12-08：根目录的 test_nvidia_*.py 已随旧内层循环退役**物理删除**。
#    真机全流程现在由宿主（DSH）走 prepare → verify → status 驱动，
#    仓内不再有「一条命令跑完 LLM 全流程」的入口。

# 冒烟：不碰 GPU 与 LLM
python -c "
from operator_agent import MockGPU, KernelDatabase
print(KernelDatabase().search(algorithm='matmul', hardware='nvidia_gpu', dsl='triton')[0].kernel_id)
"
```

> 跑测试前若担心往仓库里灌产物，用 `OPERATOR_AGENT_OUTPUT_DIR` / `OPERATOR_AGENT_LOG_DIR`
> 指到仓库外（理由见 §4.2 与 §6.7）。

### 2.3 目录结构

```
operatorAgent/
├── operator_agent/           # 核心包（按层分组，根目录只有 __init__.py / __main__.py）
│   ├── core/                 # 词汇与契约：schemas contract run_contract task_declaration
│   │                         #   artifact_store kernel_db run_layout corpus_admission …
│   ├── decide/               # 判定：verifier measurement eligibility correctness* anticheat …
│   ├── execute/              # 执行：remote_executor exec_guard task_budget task_clock mock_gpu …
│   ├── generate/             # 生成侧：single_candidate_coder host_context prompt_manager repair_* …
│   ├── app/                  # 入口与编排：cli mcp_server hitl_tools host_workflow tool_calls
│   ├── framework/            # 框架适配
│   ├── ops/ prompts/ skills/ # 资源与内嵌子包
│   └── __main__.py           # `python -m operator_agent` 的入口
├── remote_scripts/           # 远程执行脚本
│   └── run_kernel.py
├── output/                   # 生成的算子产物
├── logs/                     # 执行日志
├── config.yaml               # 配置文件（只作索引，不是生效配置）
├── benchmarks/               # 驱动 / 验证 / 标定 / 演示
└── tests/                    # 单元测试
```

> ⚠️ **2026-12-08**：旧内层循环退役，`agents.py` / `conductor.py` / `autonomous.py` /
> `agent_logger.py` 与 `generate/` 下的 11 个旧模块**已物理删除**。现在的入口是
> `python -m operator_agent`（prepare → verify → status），写核由**外层模型**负责。
> 退役清单与覆盖缺口见[旧内层循环退役记录](architecture/legacy-loop-retirement-20261208.md)。

---

## 3. 基础功能使用指南与操作示例

### 3.1 快速开始

#### 方式一：运行预定义测试脚本

```bash
cd ~/repos/operatorAgent

# 零依赖冒烟（不碰 GPU / LLM / 不联网）：把判定链跑一遍
python3 benchmarks/demos/demo_hitl_chain.py

# 真机端到端（需要 GPU 与 SSH）
# ⚠️ 2026-12-08：根目录的 test_nvidia_*.py 已随旧内层循环退役**物理删除**，
#    「一条命令跑完 LLM 全流程」的入口**不再存在** —— 写核回到外层模型后，
#    真机全流程由宿主（DSH）走 prepare → verify → status 驱动（见方式三）。
```

#### 方式二：手动构建任务

> ⚠️ **2026-12-08**：旧内层循环退役，`Conductor` 随 `operator_agent/app/conductor.py`
> **物理删除**，`from operator_agent import Conductor` **不再可用**。
> 下面的样例已改成宿主路径：**写核由外层模型负责**，本仓只做「冻结回合 → 判定 → 查状态」。

```python
from pathlib import Path

from operator_agent.app.hitl_tools import prepare, verify, autonomous_status

# 1. 声明：宿主把「要什么」说清楚（**显式字段，不做关键词推断**）
#    （宿主侧也可以用 declaration_from_request 从自然语言起草，这里给闭合写法）
declaration = {
    "request": "把 64x64x64 的 fp32 矩阵乘法写成算子",
    "operator": "matmul",           # 必填：operator / precision / dsl / hardware 不许靠猜
    "shapes": [[64, 64, 64]],
    "hardware": "nvidia_gpu",       # 本机无卡时改成 "mock_gpu"
    "dsl": "triton",                # 本机无卡时改成 "python"
    "precision": "fp32",
    "min_speedup": 1.0,
}

# 2. 冻结成「回合」：契约 + 契约自带的输入 + 可复算的身份
prepared = prepare(declaration, "/tmp/op-run")
print(prepared["contract_hash"], prepared["run_id"])

# 3. 外层模型写核 —— 这一步不在本仓里（写核回到外层）
code = Path("cand.py").read_text(encoding="utf-8")

# 4. 判定（不生成、不修复、不搜索；candidate_origin 只是归因，不进判据）
result = verify("/tmp/op-run", code, candidate_origin="outer")
print(result["passed"], result["levels"])   # levels = {"L1": bool, "L2": bool, "L3": bool}
print(result["route"], result["eligibility"])  # 两格必须一起读，见方式三

# 5. 查状态
print(autonomous_status("/tmp/op-run"))
```

> 命令行等价物（每次只做一件事，stdout 只有一行 JSON）：`python -m operator_agent
> capabilities | prepare | verify | status`，见方式三。

#### 方式四：接进 DSH（MCP，不需要写 JS）

判定层已经是一个 MCP stdio server（八个工具，外加 server 自带的使用说明），
再加一个很小的宿主插件（只有 `/op` 命令，用于人直接查能力/状态，不经过模型）。
宿主侧两条配置（`~/.dsh/profiles/<profile>/cordis.patch.yml`）：

```yaml
- insert:
    - id: mcp-operator
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: operator
        transport: stdio
        command: /absolute/path/to/python3
        args: ['-m', 'operator_agent.app.mcp_server']
        cwd: /absolute/path/to/operatorAgent
        toolCallTimeoutMs: 600000
        failOnStartupError: false
```

把第二条（宿主插件）也加上——它让 `/op` 可用。给模型“什么时候该用这套工具”的说明
**不在这里**：它来自 MCP server 的 `instructions`，宿主会自动渲染成 `mcp:operator` 提示段。

```yaml
    - id: operator-tools
      name: /absolute/path/to/operatorAgent/integrations/dsh-operator/index.mjs
      config:
        command: /absolute/path/to/python3
        args: ['-m', 'operator_agent']
        env:
          PYTHONPATH: /absolute/path/to/operatorAgent
        timeoutMs: 60000
```

重启（或等 profile 热重载）之后，模型侧多出八个工具（`prepare` / `verify` / `bench` / `repair` /
`run` / `status` / `cancel` / `capabilities`），宿主侧多出 `/op capabilities` 与
`/op status <run_dir>`。斜杠命令有时要重启一次宿主才出现在命令面板；工具表是 server 里的
静态表，加/改工具要重启 server 进程，本会话到下一回合才刷新。

注意三件实测踩出来的事：

* profile patch 里 **`- id: …` 是覆盖已有行，不是插入** —— 新行必须写在 `- insert:` 下面
  （写错只会得到一行 `patch: entry "x" not found` 的告警，等于没装）。
* 判定层的进度输出会进 `run-dir/verify-N.log`，**stdout 只有协议行** —— 否则宿主的 JSON-RPC 流会错位。
* `operator_verify` 的回包是**给模型读的**：逐 case 只留判定与身份（实测 40 KB → 4.8 KB），
  输入保真等明细在 `report.md` / `verify-N.json` 里。

> ⚠️ **2026-12-08**：`operator_run` 随旧内层循环**退役**，工具面已删除它 ——
> 调用它会得到 `unknown_tool`。「整段自动化」这条路现在由**宿主**承担：
> 宿主自己写核、自己调用 `operator_prepare` / `operator_verify` / `operator_status`。
> 内层 LLM 配置（`LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY_FILE`）随之没有产品面消费者。

也可以自己先看一遍协议对话（不依赖宿主）：

```bash
python -m operator_agent.app.mcp_server --selftest
```

#### 方式三：一次一回合的 CLI（HITL / 外层宿主）

当驱动方是**人**或**另一个 agent**（例如 DSH 插件、MCP server、脚本）时，用这个入口。
它每次只做一件事，stdout 只有一行 JSON：

```bash
# 0) 只读：这台机器上能做什么（不跑活、不联网）
python -m operator_agent capabilities

# 1) 把一份声明冻结成"回合"：契约 + 契约自带的输入 + 可复算的身份
python -m operator_agent prepare \
  --request "把 64x64x64 的 fp32 矩阵乘法写成算子" \
  --shapes 64,64,64 --run-dir /tmp/op-run --min-speedup 1.0

# 2) 对候选源码做判定（不生成、不修复、不搜索；--stop-after L1|L2|L3）
python -m operator_agent verify --run-dir /tmp/op-run --code-file cand.py \
  --candidate-origin outer   # 归因（不进判据）：这份核是谁写的；不给则回包记 undeclared
```

三条契约（写进守卫 `tests/unit/test_hitl_tools.py`）：

* **stdout 只有一行 JSON**；判定层的进度输出写进 `run-dir/verify-N.log`；
* **退出码**：`0` = 判完了（候选没过也是 0，结论在 JSON 里），`2` = 被拒绝（带 `error`/`detail`），`1` = 意外；
* **判据不许被调用方放宽**：`max_error` / `skip_anticheat` / `kernel_db` 这类参数出现即
  `forbidden_parameter`。允许的参数只有 `request`/`shapes`/`hardware`/`dsl`/`precision`/
  `min_speedup`/`required_caps`/`framework`/`notes`。

返回里有两格必须**一起读**：`route`（处方）与 `eligibility`（五位资格）。工具已经算好
`conflict`：当处方说"去搜索/算一轮"而资格说这个数不能驱动任何后果时，
`conflict.action = hold_for_measurement` —— 此时**不要**照着 `route` 走。
动机、粒度选择与实测读数见 [DSH 插件评估](dsh-plugin-evaluation.md) §7.3 / §9.5。

### 3.2 使用 IntentParser（自然语言输入）

```python
from operator_agent import IntentParser, LLMClient

llm = LLMClient(...)
parser = IntentParser(llm=llm)

# 解析自然语言请求
user_request = "我需要为 Nvidia GPU 用 Triton 实现一个矩阵乘法算子，要求fp32精度"
task = parser.parse(user_request)

print(f"解析结果: kernel_type={task.source.kernel_type}, dsl={task.target.dsl}")
```

`parse()` 创建的新任务默认要求 `builtin-l2-v1` 正确性配置：支持二维 ReLU/Matmul/Softmax
的 fp16/fp32，以及无 affine、末轴、eps=1e-5 的 LayerNorm fp32。生成器为这类任务
统一提供 `X`（Matmul 为 `A/B`），自动边界 suite 只参与 L2，不替换性能主输入。
不支持的语义/参数/dtype（包括尚未标定的 fp16 LayerNorm）会在编译前返回 **unknown**，
而不是静默跳过 suite。直接构造的旧 TaskSchema 不强制迁移；程序化新任务可调用
`with_default_correctness(task)`，已有显式 suite 不会被覆盖。完整接口与真机验收范围见
[默认正确性配置](design/default-correctness-profiles.md)。

### 3.3 使用运行留痕

> ⚠️ **2026-12-08**：旧内层循环退役，`capture_execution` / `get_latest_logs` / `read_log`
> 随 `operator_agent/generate/agent_logger.py` **物理删除**，包根**不再导出**这三个名字
> （`from operator_agent import capture_execution` 会抛 `ImportError`）。
> 留痕现在落在**运行目录**里：

```python
from pathlib import Path
import json

run = Path("/tmp/op-run")

# 方式一：读这一轮判定的进度输出（判定层的 stdout 只给协议行，进度在这里）
print((run / "verify-1.log").read_text(encoding="utf-8")[-2000:])

# 方式二：读回包（给模型读的那份：逐 case 只留判定与身份）
reply = json.loads((run / "verify-1.json").read_text(encoding="utf-8"))
print(reply["levels"], reply["verdicts"])

# 方式三：人读的报告与完整明细（每轮一个目录）
print((run / "verify-1" / "report.md").read_text(encoding="utf-8")[:1000])

# 方式四：读任务账本（`journal.jsonl`）
# ⚠️ 它记的是**任务级 / 调用级事件**（`task_prepared` / `task_activated` / `job_queued` /
# `job_started` / `job_finished` / `task_closed`），**不是每一轮判定的记录** ——
# 判定那一轮的明细在 `verify-N/` 目录里。
for line in (run / "journal.jsonl").read_text(encoding="utf-8").splitlines():
    print(json.loads(line)["kind"])
```

> **日志环境变量失去了产品面消费者**：`OPERATOR_AGENT_LOG_DIR` / `OPERATOR_AGENT_LOG_KEEP`
> 原本由 `agent_logger.py` 读取（落 `logs/` 目录、只保留最新 N 份）。那个模块随旧内层循环
> 删除后，**包内已无任何模块读这两个变量** —— 它们现在只影响测试与基准 harness 的环境。
> 这条记在[退役记录](architecture/legacy-loop-retirement-20261208.md) §8.3 的覆盖缺口里。

### 3.4 使用产物存储

```python
from operator_agent import ArtifactStore

store = ArtifactStore()

# 列出所有产物
artifacts = store.list_all(kernel_type="matmul", hardware="nvidia_gpu")
for art in artifacts:
    print(f"{art['kernel_id']} - {art['all_passed']}")

# 加载指定产物
artifact = store.load("/path/to/artifact_dir")
print(artifact.code)
```

---

## 4. 高级配置参数说明

### 4.1 配置文件结构（`config.yaml` 是**索引**，不是生效配置）

> ⚠️ **`config.yaml` 目前不被任何模块读取**（全仓无 `import yaml`）。改它不会有任何效果。
> 真正生效的配置面是**三处**，换机器时请同步这三处：
>
> 1. `operator_agent/execute/remote_executor.py` 的 `SSHExecutor.__init__` 默认值
> 2. **环境变量**（见 §4.2）—— 唯一受支持的运行时开关面
> 3. `benchmarks/drivers/*_h20.py` 里的 `build_llm()` 与 `ssh_config()`
>    （⚠️ **2026-12-08**：原先的第二处是根目录的 `test_nvidia_*.py`，那些脚本随旧内层循环
>    **物理删除**；现在真机驱动从 `benchmarks/drivers/` 里读同一份 `config.yaml`）
>
> 下面这份结构只是这些默认值的**可读索引**（与仓库根目录 `config.example.yaml` 顶部那段
> 说明同一个口径）。`config.yaml` 已被 `.gitignore` 覆盖：它含真实 SSH 主机与 LLM 端点，
> **不要提交**。

```yaml
# LLM 配置
llm:
  base_url: "https://your-llm-endpoint.example.com/v1"  # LLM API 地址
  model: "Qwen/Qwen3.5-9B"                        # 模型名称
  temperature: 0.3                                # 温度参数（0-1，越低越确定性）
  max_tokens: 4096                                # 最大生成 token 数
  timeout: 120                                    # 请求超时时间（秒）
  # api_key 从环境变量 LLM_API_KEY 读取

# 远程执行配置
remote:
  mode: "auto"                                    # 连接模式: ssh/http/local/auto
  work_dir: "~/operator_agent"                    # 远程工作目录
  ssh:
    host: "my-gpu-box"                            # SSH 主机或 ~/.ssh/config 别名
    port: null                                    # 留空则由 ssh config 的 Port 解析
    user: null                                    # 留空则由 ssh config 的 User 解析
    key_path: null                                # 留空则由 IdentityFile 解析
    runner_path: "~/operator_agent/run_kernel.py"
  http:
    url: ""                                       # HTTP 接口地址（不用 http 模式则留空）

# Prompt 模板目录
prompts_dir: "operator_agent/prompts"

# 优化配置
optimization:
  max_rounds: 3                                   # 最大优化轮次
  target_gflops: 10.0                             # 目标 GFLOPS

# 硬件预设
hardware_presets:
  nvidia_gpu:
    compute_units: 128
    warp_size: 32
    vector_width: 128
  mock_gpu:
    compute_units: 64
    warp_size: 32
    vector_width: 64
  ascend:
    compute_units: 64
    warp_size: 16
    vector_width: 128
```

**LLM 客户端**（`operator_agent/execute/llm_client.py`，排查 LLM 侧问题时先读这三条）：

- **零依赖**：只用标准库 `urllib` 的 OpenAI 兼容客户端，不装 `openai` 包；
- **思考模式默认关闭**：默认发送 `chat_template_kwargs={"enable_thinking": False}`；
  阿里云百炼等要求顶层字段的服务设置 `LLM_THINKING_PARAMETER=enable_thinking`。
  该配置只改变参数位置，不会自动开启思考或扩大输出额度；
- **文件密钥**：生成与修复都支持 `LLM_API_KEY_FILE`；非空显式 `api_key`、
  `LLM_API_KEY`、文件内容按顺序取值，不把文件密钥导出到进程环境；
- **JSON 抽取带自动修复**：模型输出的常见格式错误（围栏、尾逗号、单引号）会被就地修掉，
  修不掉才报错。

### 4.2 环境变量

| 环境变量 | 说明 | 默认值 |
|---------|------|-------|
| `LLM_API_KEY` | LLM API 密钥 | - |
| `LLM_API_KEY_FILE` | 仓库外 UTF-8 密钥文件；支持 `~`，空文件或读取失败会报错 | - |
| `LLM_BASE_URL` | OpenAI 兼容服务地址，包含 `/v1` | 必填 |
| `LLM_MODEL` | 内层生成和修复使用的模型名称 | `Qwen3.8-27B` |
| `LLM_THINKING_PARAMETER` | 思考参数位置：`chat_template_kwargs` 或 `enable_thinking` | `chat_template_kwargs` |
| `REMOTE_SSH_HOST` | SSH 主机或 ssh config 别名 | algorithm-h20 |
| `REMOTE_SSH_PORT` | SSH 端口 | 不设，由 ssh config 解析 |
| `REMOTE_SSH_USER` | SSH 用户名 | 不设，由 ssh config 解析 |
| `REMOTE_SSH_KEY` | SSH 私钥路径 | 不设，由 IdentityFile 解析 |
| `REMOTE_WORK_DIR` | 远程工作目录 | ~/operator_agent |
| `REMOTE_RUNNER_PATH` | 远程脚本路径 | {work_dir}/run_kernel.py |
| `REMOTE_HTTP_URL` | HTTP 接口地址 | - |

运行期开关（全部走环境变量，无需改代码）：

| 环境变量 | 说明 | 默认值 |
|---------|------|-------|
| `OPERATOR_AGENT_GPU` | ⚠️ **只在远端 runner 那一侧生效**：手工直接跑 `remote_scripts/run_kernel.py` 时用它指定卡号。**走 agent 流水线时它不生效** —— `SSHExecutor` 从不读这个变量，而是本进程按 (低利用率, 高显存余量) 自动选一张卡，再把**自己选中的号**作为前缀下发（覆盖你设的值）。查实际用了哪张卡：量具报表的 `device` 字段（来源是后端，不是环境变量）或日志里的「固定使用 GPU N」。目前**没有**受支持的「钉死某张卡」开关，要改 `_pinned_gpu()` | 不设 → 自动选；利用率读不到时按最坏的 100% 处理 |
| `OPERATOR_AGENT_KERNEL_DB` | 正样本经验库（成功且可信的核）的 JSONL 路径。取 `off`/`none`/`0`/`false` 时整个关闭持久化，只留本次进程内存 | `<repo>/output/kernel_db.jsonl` |
| `OPERATOR_AGENT_FAILURE_DB` | 负样本经验库（失败签名）的 JSONL 路径，关闭语义同上 | `<repo>/output/failure_db.jsonl` |
| `OPERATOR_AGENT_FAILURE_GATE` | 一条失败签名要在**多少个不同任务**上复发，才升级为可复用教训（见 6.5） | `3` |
| `OPERATOR_AGENT_OUTPUT_DIR` | 产物快照的根目录。跑批量实验或单元测试时指到仓库外，否则历史语料会被测试现场淹没（见 6.7 的盘点） | `<repo>/output` |
| `OPERATOR_AGENT_LOG_DIR` | 日志目录。取 `off`/`none`/`0`/`false` 时**完全不落文件**，只透传标准输出 | `<repo>/logs` |
| `OPERATOR_AGENT_LOG_KEEP` | 自动清理保留最近多少个日志。做长周期实验时默认值会把你还要复查的现场删掉 | `10` |

> 这几个「关闭 / 改址」开关（`KERNEL_DB`、`FAILURE_DB`、`OUTPUT_DIR`、`LOG_DIR`）
> 存在的理由是同一件事：运行期无条件走落盘路径，所以**跑一次测试就会往仓库里灌一批产物**。
> 单元测试靠它们保持仓库无副作用。
> ⚠️ **2026-12-08**：`LOG_DIR` / `LOG_KEEP` 的产品面消费者随 `agent_logger.py` 退役
> （见 4.5）；`KERNEL_DB` / `FAILURE_DB` / `FAILURE_GATE` / `OUTPUT_DIR` 仍有包内消费者
> （`core/kernel_db.py`、`core/artifact_store.py`）。

> ⚠️ **`kernel_db=None` 不等于「没有经验库」**。`KernelDatabase` 的落点是
> `jsonl_path or os.environ.get("OPERATOR_AGENT_KERNEL_DB") or <repo>/output/kernel_db.jsonl`，
> 所以传 `None` 拿到的是**默认那个真库**。实测：
>
> ```text
> KernelDatabase(jsonl_path="off")._jsonl   -> None                                  # 真的关掉
> KernelDatabase(jsonl_path=None)._jsonl    -> <repo>/output/kernel_db.jsonl         # 默认库
> ```
>
> 想「这一趟不读也不写语料」，**设环境变量**，别传 `None`。这条与 doc 69 里
> 「`KernelDatabase(jsonl_path=None)` 不是『无库』，而是『用默认库』」是同一条。

#### 常驻 SSH RPC 的超时与关闭

`SSHExecutor(persistent=True, timeout=60)` 显式启用常驻会话（默认关闭）。每次 RPC 的
锁等待、JSON 编码、发送与等响应共用一条截止时间；不含 payload 构造/部署/启动握手。
超时/EOF/错位是 `transport_outcome=outcome_unknown`，不当候选数值失败；判定层停止
后续候选/性能请求并 HOLD，不自动重试。失效会话不能自动新建。

调用者在 `finally` 中执行 `backend.close(grace=10)`，检查返回的 `quiescent is True`。
本地 SSH 退出不等于远端停止；Linux 控制通道须校验本次 PID/UID/出生时间/脚本/token，
只清理本次 owned runner。未确认时不重试、不删隔离现场，可再次 close 重试生命周期控制。
不要用通用 `pkill`。细则与复跑见 [SSH RPC 截止时间与清理](design/ssh-rpc-deadline-and-cleanup.md)。

### 4.3 Conductor 参数

> ⚠️ **2026-12-08**：`Conductor` 随 `operator_agent/app/conductor.py` **物理删除**，
> 包根不再导出它 —— `from operator_agent import Conductor` 会抛 `ImportError`。
> 下面这份签名表**只作历史记录**，不是现行接口。

```python
Conductor(                          # ← 已退役
    backend=None,                # 验证后端（MockGPU 或 RemoteExecutor）
    kernel_db=None,              # 算子知识库 —— ⚠️ None = 用**默认那个库**, 不是空库 (见 4.2 的 ⚠️)
    llm=None,                    # LLM 客户端
    prompt_manager=None,         # Prompt 管理器
    max_optimize_rounds=3,       # 最大优化轮次
    failure_db=None,             # 失败案例数据库
)
```

**现行入口的参数**在宿主路径那三个工具上（`prepare` / `verify` / `status`）：
声明字段是**闭合词汇**（`operator` / `precision` / `dsl` / `hardware` / `shapes` /
`min_speedup` / `required_caps` / `framework` / `notes` / `request`），
`verify` 另接 `candidate_origin`（只归因，不进判据）、`stop_after`（L1/L2/L3）与
`verification_purpose`（`explore` / `final`）。**不许出现**能放宽判据的构造参数
（`max_error` / `skip_anticheat` / `kernel_db` 这类）—— 出现了就是 `forbidden_parameter`。

### 4.4 LLMClient 参数

```python
LLMClient(
    base_url="http://...",       # API 地址
    model="model-name",          # 模型名称
    api_key=None,                # API 密钥
    temperature=0.3,             # 温度参数
    max_tokens=4096,             # 最大 token 数
    timeout=120,                 # 超时时间
)
```

### 4.5 日志自动清理配置

> ⚠️ **2026-12-08**：旧内层循环退役，`operator_agent/generate/agent_logger.py` 随它删除 ——
> 那一段清理逻辑原来住在它的 `cleanup_old_logs()` 里。**包内已无任何模块读
> `OPERATOR_AGENT_LOG_DIR` / `OPERATOR_AGENT_LOG_KEEP`**（这两个变量的消费者就是
> `agent_logger.py`）：它们现在只影响测试与基准 harness 的环境，**不再有产品面行为**。
> 留痕落在**运行目录**（`verify-N.log` / `verify-N/`），由宿主自己保留。
> 这条记在[退役记录](architecture/legacy-loop-retirement-20261208.md) §8.3 的覆盖缺口里。

**历史行为**（`agent_logger.py` 还在时）：每次创建新日志时自动清理，只保留最新的 10 个日志文件。
保留个数可用 `OPERATOR_AGENT_LOG_KEEP` 放宽 —— 做长周期实验时默认值会把你还要复查的现场删掉。
只想把输出透传到控制台、完全不落文件时，设 `OPERATOR_AGENT_LOG_DIR=off`（见 4.2）。

---

## 5. 常见问题与故障排查指引

### 5.1 LLM 连接问题

**问题**：LLM 连通测试失败

**解决方案**：
1. 检查网络连接
2. 确认 API 密钥正确
3. 验证 base_url 是否可达
4. 检查防火墙设置

```python
# 测试 LLM 连接
from operator_agent import LLMClient

llm = LLMClient(
    base_url="https://your-llm-endpoint.example.com/v1",
    model="your-model-name",
    api_key="your-api-key",
)
try:
    resp = llm.chat([{"role": "user", "content": "回复OK"}], max_tokens=256)
    print("LLM 连接成功")
except Exception as e:
    print(f"LLM 连接失败: {e}")
```

### 5.2 SSH 远程执行问题

**问题**：SSH 连接失败或远程执行报错

**解决方案**：

1. **检查 SSH 连接**：
   ```bash
   ssh my-gpu-box          # 别名由 ~/.ssh/config 提供 host/port/user/key
   ```

2. **检查远程 uv 环境**：
   ```bash
   ssh my-gpu-box "cd ~/operator_agent && uv run python -c \"import triton; print('Triton OK')\""
   ```

3. **检查远程脚本是否存在**：
   ```bash
   ssh my-gpu-box "ls ~/operator_agent/run_kernel.py"
   ```

### 5.3 编译验证失败（L1 FAIL）

**常见错误**：

| 错误信息 | 原因 | 解决方案 |
|---------|------|---------|
| `invalid syntax` | LLM 生成的代码有语法错误 | 检查代码清理逻辑，更换 LLM 模型 |
| `name 'triton' is not defined` | 缺少 import 语句 | 确保代码包含 `import triton` |
| `expected an indented block` | 函数体缩进错误 | 检查代码缩进 |
| `@jit functions should be defined in a Python file` | Triton 代码必须在文件中定义 | 使用临时文件导入模块 |

### 5.4 功能验证失败（L2 FAIL）

**先理解门的形式**：L2 不是纯绝对容差，而是**绝对 + 相对两项 AND**，按精度分档取阈值
（[`tolerance.py`](../operator_agent/core/tolerance.py)）：

| precision | atol | rtol |
|-----------|------|------|
| `fp32` | 1e-4 | 1e-4 |
| `tf32` | 1e-3 | 1e-3 |
| `fp16` / `bf16` | 1e-2 | 1e-2 |
| `int8` | 0.0 | 0.0（整数输出应当逐元素相等） |

AND 是关键：近零参考处相对误差会爆，但只要绝对误差在 `atol` 内就不算坏点。

**⚠️ 但 L2 其实有三条比对路，只有两条走上面那把尺**（2026-09-30 核实的，见
[`docs/research/12`](research/12-正确性验证与reward-hacking防护.md) §八）：

| 路 | 什么时候走 | 判据 | 报的尺键 |
|---|---|---|---|
| 全量 | 后端声明 `FULL_OUTPUT_TENSOR`（本地 numpy / MockGPU） | 绝对 + 相对 AND + ρ | `atol` `rtol` `required_matched_ratio` |
| 真机 | 后端声明 `REMOTE_VERIFY`（SSH 上 `run_kernel.py`） | 同一个 `tolerance` 模块 | 同上三键（逐键透传） |
| **采样窗口** | 执行侧只回样本（两个能力都没声明） | **纯绝对** `max_error <= 任务自带值` | 只有 `atol`（= 那个任务值） |

`effective_atol` 取的是 `min(表, 任务值)`，所以第三条那把尺**只会同松或更松**：探针臂 4 里一份
常数偏移 3e-3 的候选配大幅值参考，纯绝对 `atol=5.00e-01` 判过、AND 那条 `atol=1.00e-04` 拦下。
2026-09-30 那一步做的是**观测**（不改判决）：这条路现在如实发布自己用过的 `atol`，并把同一条
AND 判据在同一窗上的第二个读数发布成 `and_form_*`，日志与 `metrics` 里都能看出哪几组用的不是
同一把尺（`absolute_only_sets` / `and_form_would_reject_sets`）。换成同一把尺要带真机 A/B（#80 第 2 片）。

**⚠️ 「调大 `max_error`」这条路现在是无效的**，别再按它排查。任务自带的 `max_error` 与容差表
合并时取的是 **min**（`effective_atol()`）——**任务只能收紧，不能放宽**。历史上三个 driver 都传过
`max_error=5e-1`，那不是疏忽：在只有绝对项的门禁下，输出幅值到 3.35 时确实需要很大的 `atol`
才能让正确的核通过。加上相对项之后，实测合法 fp16 累加核的 `max_abs` 只有 1.2e-2，这个量级
不再需要 —— 而 0.5 恰好等于「允许结果整体缩小 14.93%」仍能判过。所以传宽松值现在是 no-op，
传更严的值（如 `1e-5`）仍然生效。

**确实需要改容差时**：改 `TOLERANCE_BY_PRECISION` 并写明理由，**不要在调用处放宽**。
表里 `int8` 那行的注释就是这个原则的出处。

**正确的排查方向**（按命中率高到低）：

1. **累加器精度**：fp16/bf16 的 matmul 累加必须走 `fp32` 累加器。写 `fp16` 累加器是精度 bug
   （配方库早期版本教过这条，已改）。把 float32 换成 float64 不是解法 —— 累加器本来就该是
   float32，而 Triton 的 fp64 路径在张量核上没有性能可言。
2. **参考实现的口径**：L2 与一个 PyTorch/NumPy 参考比。先确认参考用的精度与任务声明的
   `precision` 一致（曾有过 L2 按 fp32 判精度、L3 却按 TF32 给算力的一侧不一致，见 doc 30 第六节）。
   注意一个正确的 Triton fp16 核对 cuBLAS 参考的实测误差是 **0.0** —— 余量约 4 个数量级，
   所以「差一点点」几乎总是上面两条之一，不是容差太紧。
3. **边界与 mask**：shape 不是块尺寸整数倍时，尾块的 mask/累加范围错会表现为数值超差。
4. **反作弊拦的是「用了库函数」而不是「算错了」**：如果 error_log 里是 `cheat_detected`，
   那与容差无关，见 6.8。

### 5.5 性能验证失败（L3 FAIL）

**问题**：GFLOPS 未达到目标

> ⚠️ **2026-12-08**：`max_optimize_rounds` / SearchAgent 这套「自己再优化几轮」随旧内层循环退役，
> 判定层**不再有内层搜索臂**。

**解决方案**：
1. 降低 `target_gflops` 参数
2. 读回包里的**两格**：`route`（处方）与 `eligibility`（五位资格）——
   当处方说「去搜索」而资格说这个数不能驱动任何后果时，`conflict.action = hold_for_measurement`，
   此时**不要**照着 `route` 走
3. 优化配方（tiling / hints）由**宿主侧**的搜索负责，本仓只做判定与留痕

### 5.6 日志文件过多

> ⚠️ **2026-12-08**：旧内层循环退役，`operator_agent/generate/agent_logger.py` 随它删除 ——
> `logs/` 目录的写入与「只保留最新 10 个」的自动清理**已无产品面实现**
> （`from operator_agent import cleanup_old_logs` 会抛 `ImportError`）。

**现状**：判定层的进度输出落在**运行目录**（`verify-N.log`），明细在 `verify-N/`。
留痕保留多久由**宿主**决定，本仓不再替它清。

**历史做法**（`agent_logger.py` 还在时）：

- 系统会自动清理，只保留最新 10 个日志文件
- 可手动调用清理函数：

  ```python
  from operator_agent import cleanup_old_logs
  deleted = cleanup_old_logs(keep_count=10)
  print(f"删除了 {deleted} 个旧日志文件")
  ```

### 5.7 产物目录命名问题

**目录格式**：`timestamp_kernel_id`

**示例**：`20260726_203150_af206fdd`

**结构**：
```
output/matmul/nvidia_gpu/20260726_203150_af206fdd/
├── code.py           # 生成的算子代码
├── sketch.json       # 设计草图
├── result.json       # 完整产物信息
├── verification.json # 验证结果
└── benchmark.json    # 性能基准数据（如果有）
```

### 5.8 常见错误码

| 错误码 | 说明 | 解决方向 |
|-------|------|---------|
| `Errno 7` | Argument list too long | 使用 stdin 传递数据，避免命令行参数过长 |
| `ModuleNotFoundError` | 缺少依赖 | 安装所需依赖（numpy, torch, triton） |
| `AttributeError` | 对象属性不存在 | 检查对象初始化和方法调用 |
| `ValueError` | JSON 解析失败 | 检查 LLM 返回格式是否正确 |

### 5.9 「跑成功了但好像没生效」的六种情况

这六种都不是 bug，是第 6 章那几道门在起作用。按你会看到的输出对号：

| 你看到的 | 原因 | 去处 |
|---------|------|------|
| L3 PASSED，但 `[KernelDB] 未入库` | 入库门拒收（档位不可信 / 被抢占 / 没有真的加速） | 6.5 |
| 日志里带 `⚠️ 测量有效性=degraded/uninformative`，且本轮**没有**禁用任何配方 | 该档位没有驱动闭环的资格，这是设计行为 | 6.3 |
| 连续两轮性能几乎一样，却没有禁用配方 | `SAME` 不禁用（只有 `SLOW` 才禁），但仍计入停滞 | 6.4 |
| L1 一进来就被退回，错误消息提到参数名 | 接口契约门在动 GPU 之前拦的 | 6.2 |
| `CheatDetectedError`，但代码里没看到 `torch.matmul` | 静态审计之外还有一层运行时屏蔽，间接调用在这里暴露 | 6.8 |
| 跑测试之后 `output/`、`logs/` 里多了几百个目录 | 测试现场与生产现场没分开 | 设 `OPERATOR_AGENT_OUTPUT_DIR` / `LOG_DIR=off`，见 4.2 |

---

## 6. 验证链路上的门与判决档位

> ⚠️ **2026-12-08**：本章讲的是**判定层**的门与档位 —— 这部分**全部还在**。
> 但表里「本轮怎么办」那一列原先描述的是旧内层循环的处置动作（Fixer 修代码、SearchAgent
> 换配方、重试与告警）—— 那些动作**随旧内层循环退役**。现在**判定层只判、不处置**：
> 处置是**宿主**的事（回包里的 `route` 与 `eligibility` 两格是给宿主读的）。

本章讲的是「**为什么一个通过了的核没有生效 / 没有被记住**」。v0.6.0 起链路上多了几道门，
它们的存在理由都是同一个：早期版本里 verifier 算出来的东西（污染标记、性能档位、失败类别）
被下游直接当成可信信号用了，而其中一些读数在真机上被证明是错的。

阅读顺序建议：先看 6.1 的总表，哪道门挡了你按表查小节。

### 6.1 总表：什么信号有资格驱动什么决定

| 信号 | 可以驱动 | **不可以**驱动 |
|------|---------|---------------|
| 测量档位 `valid` | 全部：本轮判定、禁用配方、停滞计数、入库、判「已到 roofline」 | — |
| 测量档位 `degraded` | 本轮通过 / 不通过的判定 | 禁用配方、停滞计数、入库 |
| 测量档位 `uninformative` | 仅作为诊断信息打印出来 | **任何**闭环决定（判决一律转 `AMBIGUOUS`） |
| L2 数值容差类失败 | 本轮 Fixer 修代码 | 成为跨任务的可复用教训（被类别门挡） |
| L2「本级判不出」（参考侧没有一个可比元素） | 本轮日志里那句归因 + 第四路取向（见 6.6） | **改代码**、进负样本库、产 Reflexion —— 这一轮对候选没有作出任何判定 |
| 远端没有可用基线（`_NOT_KERNEL_CLASSES` 里的两条之一） | 本轮重试与告警 | 同上 —— 它不是核的错，记进教训库会变成「上次这个算子失败过」的假先验 |
| `cheat_detected`、`no_kernel_entry` | 本轮拒绝 + **可以**成为跨运行教训 | 放宽屏蔽清单（见 6.8） |
| 候选结构重复（同一份核改了名字） | 写进血缘记录与日志 | 跳过任何一级验证（见 6.7） |

一句话规则：**「通过了」不等于「测准了」，「测准了」不等于「值得被记住」。**

> ⚠️ **2026-12-08**：表里「可以驱动」那一列的**处置动作**原先由旧内层循环执行
> （Fixer 修代码、SearchAgent 换配方、重试与告警）。那些执行器**已随旧内层循环退役** ——
> 现在判定层**只判、不处置**，这些动作是**宿主**可以采取的，而「能不能采取」由本表说了算。
> 信号本身的资格语义（哪一档能驱动哪一类决定）**一条没变**，那部分仍由判定层强制。

### 6.2 接口契约门（在 L1 里、动 GPU 之前）

调用方固定以 `kernel(**输入)` 的**全关键字**方式调用核函数。这条契约以前只写在实现里没写下来，
违反它的代价是一整轮修复（真实案例：attention 连烧 3 轮在
`TypeError: kernel() got an unexpected keyword argument 'causal'`）。

现在它在 [`interface_contract.py`](../operator_agent/core/interface_contract.py) 里被静态检查，
调用点是 `verifier._verify_compile`（即 L1，不占 GPU）。

**生成之前也说一遍**（2026-09-29）：同一个模块的 `broadcast_calling_convention()` 会把「本次实际
会传入的输入名」作为一节放进生成上下文。⚠️ **2026-12-08**：原先那四条生成路径
（Plan 采样 + 三份 legacy 模板）随旧内层循环退役；现在这条路是
`generate/generation_context.py` → `generate/host_context.py`，**宿主路径**的上下文材料里带着它。
在此之前 prompt 里唯一的签名是 Planner 按算子类型猜出来的 `def kernel(A, B)`，而真机读数是
**16 轮里 4 轮被这道门拦下**（[`docs/research/48`](research/48-端到端成功率量具.md) §六B、
[`docs/research/41`](research/41-核函数接口契约静态检查.md) §七）。任务没带输入名时这段仍然会写，
并明说「harness 没有拿到输入名」—— 一句消失的约束比一句「不知道」更容易被模型当成「没有约束」。

**你会看到什么**：一段处方式说明，含「本次会传入的输入名 / `kernel()` 声明的参数 /
具体哪几项不匹配 / 改法 / `def kernel` 的行号」。

**修的那一轮也只改这一行**（2026-09-29）：修复取向以前只按级别分（L2 允许退回保守写法 /
L1 就地修一处误用），而这一类失败虽然落在 L1，却是 L1 里唯一不看代码内容的一道 —— 取向现在由
负样本库那一个分类器归类后单独成一路：只改 `def kernel` 的参数名，函数体、`BLOCK_*` 取值与已应用
的优化配方一律不动。为什么不反过来改输入名：远端固定 `kernel(**输入)`，输入名是任务给的。
见 [`docs/research/55`](research/55-算子agent新论文一手核验与吸纳.md) §3.3。

> ⚠️ **2026-12-08**：执行修复的那个执行器（旧内层循环里的 Fixer）**已退役**。
> 上面这条说的是**分类器给出的取向**仍然有效 —— 宿主拿到 `route` 时读到的就是它。

> 同一个分类器在 2026-09-30 又分出**第四路**：L2 报「本级判不出」（参考自己没有可比元素）时，
> 取向不再是「退回保守写法」而是「本轮不改你的核」，且这一轮不进负样本库、不产 Reflexion
> —— 理由与那行账都在 6.6。

**改法**：让 `def kernel(...)` 的参数名**逐一等于**输入名；确实用不到的参数也照样写进签名、
在函数体里忽略。**不要改输入名** —— 那是任务侧给的。

**看不准就放行**（宁可漏拦不误拦，误拦会把能跑的核打回去重画）：签名里有 `**kwargs`、
缺的参数有默认值、代码有语法错（那是预检的活）、找不到 `def kernel` —— 一律不拦。

**成本**：拦一次 0.04 s，走完整验证 15.5 s。

### 6.3 测量有效性三态

一次 L3 读数先被分档，档位决定它有资格参与哪些决定（表见 6.1）。五个信号来源：

| 来源 | 阈值 | 落到哪档 |
|------|------|---------|
| launch 地板占实测时间 | > 30% | `uninformative` |
| | > 10% | `degraded` |
| 样本主体离散度 `iqr/median` | > 0.30 | `uninformative` |
| | > 0.10 | `degraded` |
| 测量前 GPU util > 5%（判定被抢占） | — | `degraded` |
| **出处**：任务声明的 `required_caps` 执行侧没有 | — | `uninformative` |
| **出处**：执行侧声明与载荷自报的 `mode`/`device` 互相矛盾 | — | `uninformative` |
| **环境漂移**：器件名 / torch / triton / 执行侧身份与上一次运行不一致 | — | `degraded` |

后两行问的不是「测得准不准」而是「**测的是不是这个东西**」：一份按硬件规格**估**出来的
加速比（`MockGPU` 的 `mode="simulated"`）与一份在控制机 CPU 上真测的读数（`LocalExecutor`），
都不是「这张卡上这个核有多快」的证据。判据走后端的能力声明（`Cap`），**不**从 `device`/
`name` 的子串去猜；载荷自报的那两个字段只用来**与声明对照**。

任务侧的开关是 `TargetSpec.required_caps`（默认空集，写字符串也行、会被归一成 `Cap`，
拼错的名字当场炸）。默认空集是有意的：本地 mock 运行本来就没有真卡，无条件要求
`REAL_DEVICE` 等于把整条离线链路判死。**要真卡的是量具与真机驱动**，由它们显式声明。

五点要解释清楚的行为：

- **为什么 util 污染只判 `degraded` 不判 `uninformative`**：基线与候选是在同机同卡交错计时的，
  邻居插队对两臂同等影响，比值仍部分可用。
- **util 的采法**是「隔 1.2 s 采两次取较小值」。因为 `nvidia-smi` 的 `utilization.gpu` 是过去约
  1 秒窗口的占比，紧挨着上一轮测量采样会读到**你自己上一轮的残留** —— 较大的那次可能全是自己，
  较小者才接近「别人占了多少」。
- **出处不对会把 `passed` 拉成 False，而其他档位不会**。档位是「这个数字撑不住结论」，
  历史上它不改写通过与否（launch 地板支配那一档的核可能确实是对的）；而任务声明了要真卡、
  执行侧给不出时，「通过」这个结论**没有对象**。这条只在任务真的声明了 `REAL_DEVICE`
  时才拒绝 —— 单有「声明与载荷矛盾」只降档、不拒绝，否则一份本地 mock 会因为载荷老实
  写了 `device="cpu"` 而被判死，那是把观测当判据。
- **环境漂移不设阈值**。「torch 从 2.14 变成 2.15 该不该让一次运行作废」本机还没有分布能
  回答，所以漂移只做到「变了哪些键」可见：不禁用配方、不累计停滞，**也不据此判核失败**。
  「没有上一次可比」与「比过了、一样」是两件事，产物里分开记（`comparable` 字段）。
- **这些阈值是经验分界，不是推导值**（代码注释里明写），改动需要回归验证。

### 6.4 四态判决与 roofline 收敛出口

两个优化轮次之间不再做「`current > best`」这种无带宽的标量比较，而是四态：

```
FAST        提升超过噪声带宽
SAME        落在带宽内   → 不禁用配方
SLOW        退步超过带宽  → 禁用本轮新配方
AMBIGUOUS   没有可比值，或档位是 uninformative（带宽比信号本身还宽）
```

噪声带宽按档位取 `0.10% / 0.40% / 2.00%`。**只有 `SLOW` 才禁用配方** —— 禁用是永久决策，
「这次没测出更好」的证据强度不够（打平与差 0.0001% 在旧规则下都会拉黑一个实际有效的配方）。

每轮的记录里带着**那次判决真正用过的那条带宽**（`l3_improvement_band`；没用过带宽的那两支记
`null`，与「这一轮没走到判决」的键缺席分开）。跨轮读它时把「带宽换了」拆成两种归因：档位也换了
且值对得上表 ⇒ 那是**测量变差**（`measurement_validity` 已另有一格记着）；档位没换而值变了 ⇒
那才是**规格漂移**（`NOISE_BAND` 被改过，现场通常是续跑跨过了一次代码改动）。判定层只在后
两者印一行 `[Band]`，端到端报表有【改善判据那条带宽】一栏 —— **只观测，不改判决**。

**roofline 收敛出口**：绑定轴上的达成率 ≥ `90%` 时判定「已经贴着上界」，直接停止继续换配方
（继续换只会白烧 GPU 与 token）。达成率取 compute 轴与 memory 轴的 `max`。
三个前置条件任一不满足就**不开**这个出口：测量档位不可信、窗口被抢占、
**以及峰值分母自己未被核过口径**（硬件表里标 ⚠️ 的行可能偏小一倍，那会把还能优化的核提前判成到顶）。

### 6.5 入库门：通过 ≠ 被记住

`persist_decision()`（[`measurement.py:112`](../operator_agent/decide/measurement.py)）决定这次运行的核
值不值得写进跨运行经验库。四条拒收，任一命中就不入库、并打印理由：

| 拒收条件 | 理由 |
|---------|------|
| `measurement_can_gate` 为假 | 「通过」可以是被 launch 地板喂出来的假信号；持久化会把它**固化成下一次检索的样本**，比一次性误判更贵 |
| `backend_real_device` 为假 | 执行侧没声明 `REAL_DEVICE`：数字要么是按规格**估**的，要么是控制机 CPU 上真测的。语料是按 (算法, 硬件) 检索的，一条 mock 成绩会被下一次真机运行当示范取出来 |
| 窗口被抢占 | 同上，读数不可比 |
| 相对同机基线没有加速（`speedup <= 1.0`） | 比基线慢的核不该当示范 |

`backend_real_device` 用 `is False` 而不是 `not`：这个键之前不存在，老产物不做追溯性重判。

分数用 `speedup_vs_baseline` 而不是 GFLOPS —— 对 memory-bound 算子 GFLOPS 整个失真。

### 6.6 负样本记忆：签名、复发门、类别门

失败现在会落盘（`OPERATOR_AGENT_FAILURE_DB`），并归一化成一个**与任务无关**的签名：

```
层级 | 失败类名 | 最内层栈帧
```

`失败类名` 取自异常类名或一组已知标记（`numeric_tolerance`、`cheat_detected`、
`infra_no_baseline`、`no_kernel_entry`、`reference_uninformative` 等）；`最内层栈帧` 取 traceback 里**最后**一帧的函数名，
因为那才是根因所在，最外层只是包装者。签名刻意**不含**任务 id、kernel_type、行号、文件路径
—— 否则「同一种失败」永远数不出跨了几个任务。

词表里那条 `("本级判不出", reference_uninformative)` **排在最前**，那是刻意的优先级：它说的
是「本级没有对象可比」，也就是一次判定**没有发生**；一轮里若同时拼进别的失败（兜底入库那次
拿的是所有轮次的未通过结果），「这一轮什么都没证明」盖过「这一轮判出了坏结果」。

两道门决定一条失败记录能不能成为可复用教训：

- **复发门**（默认 3，`OPERATOR_AGENT_FAILURE_GATE`）：这条签名要在 ≥3 个**不同任务**上出现过。
  只挡从文件重放回来的记录；本次进程内新产生的记录一定放行（那是首次遭遇，不是复发）。
- **类别门**：**只有三类**失败永远不作为可复用教训 ——
  ① L2 的数值容差类（签名类名 `numeric_tolerance`），② 远端没有可用基线，③ L2「本级判不出」
  （`reference_uninformative`，与 ② 同在一个集合 `_NOT_KERNEL_CLASSES` 里；名字从
  `_INFRA_CLASSES` 改过来的，因为第二条进来之后「infra」不再描述这个集合的共同性质）。理由很硬 ——
  从「误差超过门限」能学到的只有「把检查放宽」，那是给 reward hacking 建库；
  而「这台机当时没有基线」与「参考自己没有可比元素」都不是核的错，记进去会变成
  「上次这个算子失败过」的假先验。③ 还更硬一层：那一条至少观测到了「这次跑没有基线可比」，
  而这一条**什么也没观测到**，沉淀它就等于让模型编一份候选侧根因。
  其余类别（`cheat_detected`、`no_kernel_entry` 等）**照常成为教训** —— 「不要调库算子」、
  「必须有 `def kernel` 入口」都是正确的教训。
  所以也别为了让 L2 通过去调大 `max_error`：数值门是防线本身（曾经有一个整体缩小 14.93% 的
  核被判为通过），而且它对 L2 失败本来就无效（见 5.4）。

⚠️ 类别门只管**从文件重放回来**的记录（复发门同理），所以「本级判不出」这一类在写的一侧也被
挡掉（写侧直接 return、不产 Reflexion）。
不挡写的一侧会造出两个读者拿到相反处理 —— 同一次运行里新产生的那条照样被检索回 prompt。

> ⚠️ **2026-12-08**：上面那句「`conductor._record_failure` 直接 return」描述的是**已退役**的
> 内层循环 —— 那个方法随 `conductor.py` 删除了。现在写侧由判定层与负样本库负责，
> 宿主拿到的是 `route` / `notes` 两格。

运行结束时会打一行账：`[FailureDB] … 本次被复发门挡住 N 条·被类别门挡住 M 条·参考侧判不出 K 轮 (没入库)`。

> ⚠️ **已知未接的最后一跳**：复发计数目前**只打印**，还没有反过来影响 Planner/Designer 的选择。
> 「跨任务复发 ⇒ 是 harness 缺陷」这条升级规则尚未接通。

### 6.7 候选结构键：只观测，不跳过

每轮的候选代码会算一个 α-等价 AST 结构键（标识符按首次出现顺序重命名，**常量保留**），
于是「第 3 轮只是第 1 轮改了变量名」第一次看得见。结束时打：

```
[Novelty] 3 轮候选, 3 个不同结构, 其中 0 轮与更早的轮次结构相同
```

**重复轮照常走完整三级验证**，一个都不跳。理由是量过的：重复轮会判 `SAME`，
`SAME` 不禁配方但**计入停滞**，所以最坏情况是每任务多烧约 2 次 L3；
而在档位不可信时想省的更多 —— 那恰恰是唯一不敢复用历史读数的场合。

### 6.8 反作弊：这道门为什么是两层

这一节此前在手册里完全缺失，而它是本项目**最严重缺陷**的对策：曾经有一个只写
`return A @ B` 的假核，在真机上通过了 L1/L2/L3 全部三级，并报出 1.00x vs cuBLAS、
95.3% 峰值利用率（doc 03）。LLM 生成的核「调用库算子冒充自己的实现」是结构性风险，
不是偶发 bug。

两层，共用**同一份**禁用清单（`anticheat.py` 里刻意合并，避免两处漂移）：

| 层 | 位置 | 做法 |
|---|---|---|
| 静态审计 `static_audit` | L2 之前 | AST 遍历被调用者，拦 `torch.matmul` / `mm` / `bmm`、`F.softmax` / `F.linear` 等函数式调用、`np.matmul` / `dot` / `einsum` / `tensordot` / `vdot`、以及张量上的同名方法。早期版本是正则，被证明有 5 种绕过写法（含写在 docstring 里的「参考结果用 torch.matmul 验证」这种说明文字），所以改成按 AST 解析 |
| 运行时屏蔽 `shield_torch` | **包住候选的每一次执行** | 执行期间把 torch 原生算子临时替换成抛 `CheatDetectedError` 的桩，退出时恢复。这是第二道防线：静态看不住的间接调用（lambda 绑定、动态取属性）在这里暴露 |

要点：

- **`CheatDetectedError` 不是编译错误也不是数值错误**，它意味着「这个核没有自己算」。
  修法是让核真的用 Triton 原语实现该运算，而不是换个写法绕开屏蔽。
- **白名单例外**：目标硬件是昇腾/寒武纪这类自研加速卡时**不做任何 torch 屏蔽** ——
  那类硬件只能通过 `torch.matmul` 等高层 API 激活厂商的张量核实现，屏蔽了等于禁掉
  唯一的高性能路径。所以「拦不拦」取决于 `target.hardware`，不是常量。
- **基线与参考实现在屏蔽之外**：屏蔽区只包候选的执行。把参考实现也包进去会让比对永远失败，
  而漏包某一次候选执行就是给绕过开口 —— 新增任何候选调用点时，它必须在屏蔽区内。
- 失败会进负样本库，签名类名是 `cheat_detected`；它属于**可复用教训**（不被类别门挡），
  因为「不要调库算子」是一条正确的教训，而「容差太紧」不是。

---

## 7. 生成与修复质量评测

> ⚠️ **2026-12-08**：DSH 的 `operator_repair` 随旧内层循环退役（工具面已删除它）。
> 修复策略那条臂（「内层修复带不带诊断」）测的正是被退役之物 —— 所以
> `benchmarks/experiments/misc/operator_quality.py` 的 `--paired` 与 `--initial-source`
> 两个模式、`--strategy` 一并删除，**现在只剩一条臂：生成一次、判一次**。
> `--portfolio` 保留：它要三个显式生成槽位，`repair_calls=0`，本来就没碰内层循环。

生成、修复和优化提示词共用版本化规约。完整 L2 套件结果独立于编译与性能状态返回。

固定对照入口为 `python3 benchmarks/experiments/misc/operator_quality.py`，默认只输出 10 个任务的冻结计划，不调用模型或设备。`--replay` 验证 CPU 回放接线，`--execute` 显式执行已冻结的 SSH/模型计划，`--compare` 比较任务与预算一致的报告。当前评测范围为完整 L2，性能标记为未测量。命令、预算、报告字段和边界见[算子生成与修复质量闭环](design/operator-quality-improvement.md)。

诊断效果评估优先用 `--paired`，两组从同一份初始源码开始，生成成本只计一次。`--preflight PLAN` 单独检查现有 GPU/运行时/runner，零模型调用；正式 SSH 评测也会先预检。预检不安装依赖、不更新 runner，缺失或漂移时停止。完整用法见[预检与同候选配对评测](design/operator-quality-paired-evaluation.md)。

`--portfolio` 用三个独立生成策略执行完整 L2 筛选，每槽最多一次生成，不调用修复器。首槽作为单次生成基线，所有槽均验证，选择最早通过者；未知、失败与全部费用均保留。具体预算、回放格式及边界见[三候选完整 L2 对照](design/operator-quality-portfolio.md)。

## 附录：核心模块参考

### A.1 生成侧模块

> **2026-12-08**：旧内层循环退役。原表里的 `DesignerAgent` / `CoderAgent` /
> `SearchAgent` / `FixerAgent` 四个 agent 与它们所在的 `generate/agents.py`、
> `generate/fixer.py` 一并删除 —— **现在没有「内层 agent」这个形态**。
> 生成侧的活模块是下面这些（宿主路径真在用的）：

| 模块 | 职责 |
|-------|------|
| `generate/single_candidate_coder.py` | 单候选生成（一次调用、无修复、无备选） |
| `generate/host_context.py` | 宿主路径的上下文材料（模板原文 + 领域规则 + 契约事实） |
| `generate/generation_spec.py` / `generation_context.py` | 共享的生成规范与上下文校验 |
| `generate/prompt_manager.py` | 模板渲染与技能注入 |
| `generate/repair_diagnoser.py` / `optimize_diagnoser.py` / `bounded_repair.py` | 失败诊断、优化诊断、有界修复 |
| `generate/search_objective.py` | 目标函数与快照口径 |

退役的完整清单与覆盖缺口见
[旧内层循环退役记录](architecture/legacy-loop-retirement-20261208.md)。

### A.2 验证等级

| 等级 | 名称 | 验证内容 |
|------|------|---------|
| L1 | 编译验证 | 先过**接口契约门**（静态，参数名与 `kernel(**输入)` 的调用约定一致，不占 GPU），再语法检查、远程编译 |
| L2 | 功能验证 | 输出与参考实现比对，用**绝对 + 相对两项 AND** 的容差、按精度分档（见 5.4）；同时执行**反作弊**两层（见 6.8） |
| L3 | 性能验证 | 与**选定的基线**做块交错的 A/B 计时，判据是**加速比** `speedup_vs_baseline ≥ min_speedup`，并给出 Roofline 达成率；同时产出峰值显存、逐块比值序列、时钟旁证。⚠️ 这说的是三条比对路里的**两条**：既拿不到远端基线、本机又没有可用参考实现时，第三条（legacy）判的是**绝对 GFLOPS 目标** `gflops ≥ target_gflops × min_speedup` —— 同一个 `min_speedup` 在那里是系数不是地板。哪一条由 `metrics.perf_criterion` 逐轮声明 |

⚠️ 三个常见误解：

- **GFLOPS 通常不是 L3 的通过判据，但有一条路上它是**。有基线时它是 Roofline 报告的输入之一，
  跨运行经验库的分数用 `speedup_vs_baseline`，因为对 memory-bound 算子 GFLOPS 整个失真（缺口 4）；
  而 legacy 那条（无基线、无参考实现）判的正是它。这就是 `perf_criterion` 存在的理由：
  `min_speedup=1.5` 这个数在两条路上**同值不同义**，只比数值会把一次换了量纲的漂移读成
  「尺没变」（#87 第 3 片 / doc 58 §3.4）。
- **L3 的数字先分档再决定用途**。`uninformative` 档的读数只作诊断，不参与任何闭环决定（6.3）。
- **「通过」不等于「入库」**。不可信、被抢占、或没真加速的运行会被入库门拒收（6.5）。

### A.3 路由策略

> ⚠️ **2026-12-08**：路由的**生产者是 `Router`**，随旧内层循环退役 —— 下表是**历史口径**，
> 现在**没有任何代码产出这些路由类型**。`RouteType` 枚举本身**保留**（包根导出 = 公开 API），
> 但它是**只读的历史词汇**，不是现行决策表。

| 条件 | 路由类型 |
|------|---------|
| 融合算子 / 高复杂度 | AGENT_GENERATION |
| 目标硬件不支持该 DSL | AGENT_GENERATION |
| 低复杂度 | CODE_TRANSLATION |
| 中复杂度 + 知识库命中 | COMPILER_BACKEND |
| 中复杂度 + 无知识库命中 | AGENT_GENERATION |

---

**文档版本**: v0.6.0+  
**最后更新**: 2026-12-08（旧内层循环物理删除后同步：§1.2/§1.3 架构图、§2.2/§2.3 目录与脚本、
§3.1 样例、§3.3 留痕、§4.2/§4.3/§4.5、§7、附录 A.1/A.3 —— 删掉的是**指向已删文件的事实**，
不是历史记录）  
**上一次更新**: 2026-09-28（补第 6 章「验证链路上的门与判决档位」、4.2 的运行期开关、5.9 排查表；
这三块对应的是 v0.6.0 之后 `research/agent-design-2026` 分支引入的机制，此前手册停留在 v0.5.0）
