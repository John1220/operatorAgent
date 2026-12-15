# v0.15 P0 · Mini-5 宿主控制评测

从仓库根目录使用 Python 3.12。默认读取相邻的 ../AI-infra-notes/labs/KernelBench，也可指定 --kernelbench。要求上游版本 423217d9fda91e0c2d67e4a43bf62f96f6d104f1，逐题核对原始文件摘要。每次指定全新输出目录。

## 免费预检

```bash
.venv/bin/python3.12 -m benchmarks.kernelbench.run \
  --tasks 1,8,19,23,24 --check-profile --output debug/mini5-preflight
```

只运行 MCP prepare 和 generate context，检查冻结契约。--check-profile 额外读取本地模型声明。prepared 仅代表接入检查通过，不计为原题通过。

## 实验入口

下例中 TOTAL 和 PER_TASK 由实验预算决定。--execute 会连接 SSH、使用 GPU 并发起付费模型请求。

```bash
.venv/bin/python3.12 -m benchmarks.kernelbench.run \
  --execute --host h20 --tasks 8,24 --output debug/mini5-low \
  --provider scnet --model DeepSeek-V4.1-Flash-1017-Event \
  --reasoning-effort low --max-output 32768 --max-repairs 2 \
  --token-budget "$TOTAL" --task-budget "$PER_TASK"
```

复用 H20 的 GPU 2，按 UUID 校验，远端沿用 /data3/operator-work 和 qwenimage Python 3.12。按题隔离远程目录和知识库。DSH 使用本地 Desktop 安装，模型只生成源码。宿主在进程内调用 MCP 工具处理函数，使用精简回执。首次 L2 通过后直接用落盘原文件发起 final，即使 L3 未达标也不追加探索。核验终评封存文件及探索源码一致性后追加 ModelNew 包装，调用上游评分器，正确性 5 次、CUDA Event 100 次。独立评分通过才标记 passed。上游生成客户端沿用试跑时的占位处理。未启用性能搜索。

每次生成启动独立会话，最多发出一次 OpenAI 兼容请求。gate.cjs 在 fetch 发送前核对模型、推理档位和输出上限。用请求体 UTF-8 字节数加 1024 余量和输出上限预估用量，单题和全局取较小余额。该预估不能保证服务端计费。用 step_end 的总数结算，含缓存。发出请求后缺少有效用量回执时按预留额记账。失败调用不自动重发。修复时只提供契约、上一版源码和验证摘要。默认最低 low，具体档位须由所选模型声明。

## 结果与验证边界

summary.json 汇总各题状态、修复次数、加速比、确认用量与未确认预留。每题 run/ 保留契约和验证证据，call-N/ 保存 prompt、events、request.json 和 usage.json，独立评分见 score.json。出错时看 failure.log 和 stderr。调试目录可能包含模型输出和本地路径，勿整体发布。

本地五题 prepared。使用 DSH Desktop 和回环模拟服务确认实际请求含 reasoning_effort=low、max_tokens=8192。4,111 Token 预算下两题均在 SSH 前停止。SCNet 的 Responses 接口使用 reasoning.effort 和 max_output_tokens。基于两题实测，将默认输出上限调为 32,768，含思考用量。详见 [P1 联调](p1-low.md)。
