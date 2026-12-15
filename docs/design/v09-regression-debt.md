# v0.9 既有测试债：可认领清单

> **2026-12-09 提示**：本文按**当时**的形态写，文中引用的 `operator_agent/decide/escalation.py`、
> `operator_agent/decide/exhaustion.py`（§10.3 升级门与 §10.4 覆盖判据）已随旧内层循环退役
> **物理删除**（见[退役记录](../architecture/legacy-loop-retirement-20261208.md)）。本文作为**历史记录**保留，不按新形态改写。


数据来源：H20、`tests/unit`（排除依赖 `output/` 产物的 v08）、4 分片并行、`--tb=line`。
复跑命令：

```bash
ssh h20 'cd /data3/v09-src && python3 -m pytest tests/unit -q -p no:cacheprovider \
  --ignore=tests/unit/v08 -n 4 --tb=line'
```

**总量 63 项 / 34 个文件**（修前 74；已修 11：`test_conductor_stagnation` 9 项清零、
`test_exhaustion` 5→2、`test_search_belief_gate` 4→3）。

## 按文件

| 文件 | 失败数 |
| --- | --- |
| `test_case_ledger.py` | 4 |
| `test_exec_guard.py` | 4 |
| `test_improvement_band_drift.py` | 4 |
| `test_bench_cases.py` | 3 |
| `test_cross_round_ruler.py` | 3 |
| `test_demo_exec_guard.py` | 3 |
| `test_escalation.py` | 3 |
| `test_hitl_tools.py` | 3 |
| `test_run_layout.py` | 3 |
| `test_search_belief_gate.py` | 3 |
| `test_case_evidence.py` | 2 |
| `test_demo_hitl_chain.py` | 2 |
| `test_demo_run_layout.py` | 2 |
| `test_environment_drift.py` | 2 |
| `test_exhaustion.py` | 2 |
| `test_transport_outcome_cell.py` | 2 |
| `test_autonomous.py` | 1 |
| `host/test_host_multishape.py` | 1 |
| `host/test_host_seed_resume.py` | 1 |
| `phase1/test_study_materials.py` | 1 |
| `test_budget_gate.py` | 1 |
| ~~`sandbox/test_sandbox_entry.py`~~ | 1 | 2026-12-07：沙箱封存，测试已删除 |
| `test_guard_applicability.py` | 1 |
| `test_golden_tier.py` | 1 |
| `test_m1_hardening.py` | 1 |
| `test_measurement_validity.py` | 1 |
| `test_proxy_prune.py` | 1 |
| `test_report_deliverable.py` | 1 |
| `test_run_provenance.py` | 1 |
| `test_stage1_acceptance.py` | 1 |
| `test_stop_reason.py` | 1 |
| `test_llm_action_producer.py` | 1 |
| `test_task_budget_runtime.py` | 1 |
| `test_p0_3.py` | 1 |

## 认领协议（每一簇按这个顺序做，避免重复归因）

1. **先跑单文件**：`pytest <file> -q --tb=line`，取首条的 `E` 行；
2. **对照 HEAD**：把同一个文件在 `git archive HEAD` 的快照上跑一遍。HEAD 也红 ⇒ 既有债；
   只有工作区红 ⇒ 本轮改动引入，优先修；
3. **分类**：设备/声明类（照 `test_conductor_stagnation` 的改法）｜契约完整性（声明 `shapes`）｜
   状态分类学（`crashed` vs `limit_exceeded` 这类词表）｜守卫归属（AST 归到哪个文件）；
4. **记录**：修完在本文档把该文件划掉，并在验收记录 §8 更新"已归因"数。

## 已知的两条边界

- **不能靠加声明蒙**：`shapes` 在 `test_search_belief_gate` 只救回 1 项，在
  `test_improvement_band_drift` 完全无效（已回退）。声明要对上该文件真实使用的输入形状。
- **不要动产品语义去变绿**：资格层「契约没声明 ⇒ 未确立」是有意设计
  （`core/contract.py:139`）。要变的是测试任务，不是判据。

## 归因进展（逐簇追加）

### `test_case_ledger.py`（4 项，HEAD 同样红）

报告原文里能直接看到根因：

```
出处自相矛盾: 声明了 real_device, 载荷却自报 device='cpu' (这一轮在 CPU 上测的)
  → 档位 uninformative → 资格位全 False → 目标函数/case 回退都「未确立」
```

四条失败的两种形态：

| 断言 | 形态 |
| --- | --- |
| `False is not None`（:315、:348） | 资格/目标函数在 uninformative 下变成 False/None |
| `float - None`（:330） | 目标函数值未确立（None），测试仍做减法 |
| `'独立确认与入库 score' not found`（:357） | 报告文案已改（现为「独立确认与入库仍走原门槛」） |

**判定**：这一簇与 `test_conductor_stagnation` 同源 —— 后端声明 `REAL_DEVICE` 而 python
路径载荷写 `cpu`。但这里是**产品级**冲突（测试没有自定义假后端），修法只能在
`MockGPU.capabilities` 的语义上做决定（是否该在 python 路径上声明 REAL_DEVICE），
不是改测试能解决的。文案那一条可单独更新。

⇒ 本簇**阻塞在一个产品语义决定**上，不适合由认领者自行改产品。

### `test_hitl_tools.py`（3 项，HEAD 同样红）

首条断言取样：

| 断言 | 形态 |
| --- | --- |
| `{'L1': True, 'L2': True, 'L3': False} != {'L1': True, 'L2': True, 'L3': True}` | L3 未通过 |
| `False != True` | 某布尔位翻转 |
| `None not found in ['base', 'slow']` | 档位名不在期望集合里 |

**判定**：L3 在 uninformative 测量下不判通过 —— 与 `case_ledger` / `belief_gate` **同族**
（资格层收紧的后果），同样阻塞在 `MockGPU` 能力语义的决定上。**未修，等决定。**

## 机械聚类（62 条 E 行）

| 关键词 | 条数 |
| --- | --- |
| 其他 `AssertionError` | 58 |
| `not found in`（看似文案漂移） | 12 |
| `uninformative` / `出处自相矛盾` | 8 |
| `is not None`（三态变 False） | 5 |
| `TypeError` | 2 |
| `IndexError` / `KeyError` | 1 |
| `False != True` | 1 |

### 一个反直觉的发现：「文案漂移」多数也是同一个根

我原以为 `not found in` 那 12 条可以当纯文案修。抽查 `test_case_ledger.py:357`：

```
assertIn("独立确认与入库 score", txt)        # 测试期望
report.py:451  "...独立确认与入库 score 的 workload 口径..."   # 存在于「目标函数已确立」那条分支
report.py:529  "独立确认与入库仍走原门槛，恢复必须重新验证。"     # 本用例走的是这条
```

报告里没有这句话，**不是文案改了，而是这条用例跑的是「目标函数未确立」的分支** ——
而它之所以未确立，正是 `uninformative` 那条链。**所以这 12 条大概率同根。**

### 修正后的判断

63 项里真正独立的可能只有个位数；绝大部分是「资格层收紧 + MockGPU 能力声明不一致」这一个
根因的投影。这意味着：**在 `MockGPU.capabilities` 的语义定下来之前，逐文件修是低效的**
——很多"文案"与"断言"会在那些轮次重新变成 informative 后自己复原。

## 决定所需的数据：不声明 `REAL_DEVICE` 的效果（实验，未改产品）

用一次性插件（`PYTHONPATH=/tmp ... -p noreal`，仅把 `MockGPU.capabilities` 里的
`Cap.REAL_DEVICE` 去掉，**不动产品代码**）跑同一批测试：

| 范围 | 基线 | 去掉 REAL_DEVICE | 变化 |
| --- | --- | --- | --- |
| 五个已抽样的文件 | 16 failed | **4 failed** | −12 |
| `tests/unit` 全量（排除 v08） | 63 failed | **41 failed** | **−22** |

这坐实了：**63 项里有 22 项直接由「MockGPU 在有 CUDA 的机器上声称 REAL_DEVICE、而 python
路径实际在 CPU 上跑」造成**。去掉这条声明后它们自己复原，不需要改任何测试断言。

### 对三个选项的更新

| 选项 | 实测/预计效果 | 代价 |
| --- | --- | --- |
| **不声明 `REAL_DEVICE`** | 63 → 41（实测） | 削弱"triton 在真卡上跑"的表达；可用 `FULL_OUTPUT_TENSOR` + 逐次 payload 弥补 |
| **按 DSL 拆能力** | 预计等同或更好（python 路径同样不声明） | 要改 `capabilities()` 调用约定 |
| 改约 20 项测试期望 | 63 不变，只是变绿口径不同 | 要承认这些轮次本就该 uninformative |

**建议**：先采纳「不声明」这一最小改动（实测 −22，且不改测试），把「按 DSL 拆」作为后续
精度改进。剩余 41 项再按类别处理。

## 第二轮清理后：32 项（2026-12-03）

去掉 `REAL_DEVICE` 声明后 63 → 32。剩余按文件：

| 文件 | 数 | 首条断言 |
| --- | --- | --- |
| `test_improvement_band_drift.py` | 4 | `[] is not true: 构造前提: 这场运行至少调用过一次四态判决` |
| `test_exec_guard.py` | 4 | `PermissionError not raised` |
| `test_run_layout.py` | 3 | 报告文案 |
| `test_demo_exec_guard.py` | 3 | 同上（守卫演示） |
| `test_cross_round_ruler.py` | 3 | `1 not greater than or equal to 2: 跨轮两次验证` |
| `test_transport_outcome_cell.py` | 2 | `IndexError` |
| `test_demo_run_layout.py` | 2 | `'!!' unexpectedly found` |
| 其余 12 个文件 | 各 1 | 分散 |

### 新发现：一部分失败是"以 root 跑测试"造成的

`PermissionError not raised` 这类断言要求**写不进去**，而 root 写得进去。用 `agentbox`
（非 root）复跑 `test_exec_guard` + `test_demo_exec_guard`：7 失败 → **5 失败**。

⇒ 交付前的全量回归应当**以非 root 用户执行**，否则会把环境特权当成产品缺陷。

### 剩余主因（猜测，待证）

`improvement_band` 那 4 条是「四态判决一次都没被调用」——构造前提不成立，与资格层收紧同源；
`cross_round_ruler` 的「跨轮两次验证」同族。这两簇仍指向资格/测量层，需要单独看。

### `test_improvement_band_drift.py`（4 项）：根因换成「launch 地板未知」

去掉 `REAL_DEVICE` 之后，这些轮次的 uninformative 原因**并没有消失**，只是换了：

```
第 N 轮测量有效性=uninformative, 不禁用配方 / 不计入停滞轮次
  - launch 地板未知, 未做地板支配检查
```

链条：MockGPU 不报 launch 地板 ⇒ 无法做地板支配检查 ⇒ 整轮 uninformative ⇒ 四态判决那条分支
根本没走到 ⇒ 测试的构造前提 `这场运行至少调用过一次四态判决` 不成立。

所以这与上一轮同型：**不是测试写错，也不是产品判据放宽，而是 mock 后端报的事实不全**。
两条路：

| 方案 | 做法 |
| --- | --- |
| 测试侧 | 假后端在 benchmark 载荷里补 `launch_floor_us`（与真机载荷同形） |
| 产品侧 | 对 mock/模拟后端，「地板未知」记成「不适用」而不是「不可信」 |

我倾向前者（与「让载荷如实报卡」同一思路：缺什么就补什么，不放宽判据）。

### 更正：`launch_floor_us` 在整个仓里**没有生产者**

我原计划让测试的假后端补 `launch_floor_us`。查过之后发现：

```
operator_agent/decide/measurement.py   —— 只消费这个字段（:1007/:1111/:1144）
remote_scripts/run_kernel.py           —— 不产生
operator_agent/execute/*.py（含 mock_gpu）—— 不产生
```

也就是说，**除真机 CUDA ruler 那条路之外，没有任何执行路径会报 launch 地板**。于是凡是走
mock / CPU 路径的轮次，`地板未知 → 未做地板支配检查 → uninformative` 是**结构性的**，
不是某个测试没写对。

这条比上一轮更深：它不是"mock 载荷漏了一个字段"，而是**量具的一段没有接上生产者**。
要修得二选一：

| 方案 | 影响面 |
| --- | --- |
| 给 mock/CPU 路径接一个地板生产者（模拟值 20µs 之类，并在载荷里标明是模拟） | 改产品，且要防止模拟值被当成真机证据 |
| 对「地板未知」记「不适用」而非「不可信」 | 改判据语义，会放宽一条本来很谨慎的规则 |

这一条**不适合由我单方面决定**：它直接关系到"没有地板证据时，那个加速比能不能用"这个
谨慎设计。已列为待决定项。

### 更正：非 root 不是更好，是更差（同一套代码）

| 以谁跑 | 全量结果 |
| --- | --- |
| root | 32 failed / 6514 passed |
| `agentbox`（非 root，`HOME=/tmp`） | **63 failed / 6483 passed** |

我上一轮说「交付前应以非 root 执行」——**错了**。`PermissionError not raised` 那类在 root 下
确实不成立，但换成非 root 后，另一批需要写测试目录/夹具的用例又红了，净效果更差。

结论：**这套测试对执行身份敏感，两个方向都有失败**（约 10 项属于此类）。因此在报告
「全量回归」时必须同时写明执行身份与 HOME；不能只给一个数字。本仓此前若有过"全绿"的
记录，也应当核对其身份条件。

### 关于「148 项测试通过，另有 8 项子测试」

在仓里搜不到能复现这个数的命令或清单（`docs/**.md` 里没有对应记录）。因此本记录不引用它，
改用自己的两个可复跑口径：

| 口径 | 命令 | 结果 |
| --- | --- | --- |
| 定点（接入相关 5 集合） | 见[摘要](v09-acceptance-summary.md) | **170 passed** |
| 全量 `tests/unit`（排除 v08） | `pytest tests/unit --ignore=tests/unit/v08 -n 4` | 32 failed / 6514 passed（root） |

如果那个 148 是某条特定子集，需要给出命令与执行身份，否则数字不可复核。
