# 2026-12-05 事故后停放的测试

这些文件**不是**被废弃的设计，是**测不到东西**的测试：它们断言的行为随 2026-12-05 的
一次 `git reset --hard` 一起丢失了（为清索引误用了 `--hard`，丢弃了全部未提交的
tracked 改动）。原件是 untracked 的测试，目标实现却不在树里，于是它们每次全量运行都会红
—— 而红点**不指向任何缺陷**，会掩盖真实回归。所以先挪到这里，保留证据与意图。

停放 = 可以在需要时恢复成用例；**不是**"这件事已经做完"。

| 文件 | 它断言的是什么 | 现在为什么跑不了 |
| --- | --- | --- |
| `test_host_cli_entry.py` | 默认工作流是 `host`；CLI 的 prepare 默认冻结预算账；`--selftest` 报的是 host 九工具；legacy 启动要自报家门 | 树里 `DEFAULT_WORKFLOW = 'legacy'`，那条改动丢了 |
| ~~`test_context_budget.py`~~ | ✅ 2026-12-07 已恢复 | — |
| ~~`test_experiment_baseline.py`~~ | ✅ 2026-12-07 已恢复 | — |
| ~~`test_sandbox_probes.py`~~、~~`tests-unit-sandbox/`~~ | 逐候选容器沙箱：profile、帧、自检、启动器、逃逸探针 | **2026-12-07 已删除**：`remote_executor` 里那 ~392 行接线在事故里丢了，沙箱按产品路线 §7.3 本已封存；整簇代码移出发行包到 `benchmarks/sandbox/`，停放测试不再保留 |

**已恢复**：
- `test_contract_tolerance_freeze.py` → `tests/unit/`（容差冻结片：`contract.tolerance` 进
  `as_dict` 不进 hash、`verifier._ruler` 优先冻结值、verify 入口 `judge_tolerance_drift` 拒判）。
- `test_l3_protocol_identity.py` → `tests/unit/`（L3 协议身份片：`verifier._tag_timing` /
  `_remote_inputs_identity` + 输入身份词表、`run_kernel.timing_policy` 与共享 schema、
  `report._timing_policy_text` 词表对照，本地/mock L3 回执带 `timing_policy` + `inputs_identity`）。

- `test_experiment_baseline.py` → `tests/unit/host/`、`test_context_budget.py` →
  `tests/unit/host/`（2026-12-07 恢复：实验对照 `_experiment_history` /
  `_record_experiment_verification`、`_profile_comparison`、`_actual_source_change`、
  `_context_budget` 与 `context_too_large` 一起补回）。

本目录不再留这几份副本，避免两份漂移。

恢复顺序建议：容差与 L3 协议身份优先（它们是判据面，影响所有回执）；沙箱最后 ——
按产品路线 §7.3，逐候选容器沙箱本就已封存，改由 runner 进程 + 部署环境负责隔离。
2026-12-07：沙箱停放测试已删除（不再保留恢复的可能），代码整簇移到 `benchmarks/sandbox/`。
