# 阶段 B 证据：真 DSH 会话里的 `operator_training_repro_export`

**结论**：阶段 B 缺的最后一段已补上 —— 训练复现不只跑过 CLI，还在一场**真实的 DSH
会话**里被模型调起、在 H20 上导出、并用独立进程复验通过。相位守卫在这次会话里
**确认生效**（不是靠插件单测推的）。

这份证据用的是**真机采集**的快照（`origin: captured`）：在 H20 的 GPU 5 上跑一个
**缺陷真的活着的** torch 训练步，抓下 5 个 fp16 反向样本，在**同一张卡上**选出
触发样本与对照，写成快照，再由 DSH 会话导出、独立复验。

原始证据：[`evidence/dsh-training-repro-evidence.json`](evidence/dsh-training-repro-evidence.json)
（由 [`benchmarks/delivery/dsh_training_repro.py`](../../benchmarks/delivery/dsh_training_repro.py)
生成，schema `dsh-training-repro-evidence-v1`）。

## 1. 这次跑的是什么

| 维度 | 取值 |
| --- | --- |
| 宿主 | 装好的 DSH Desktop（`@deepseek-ai/dsh`，`--profile headless`） |
| 插件 | 本仓打出的 `dsh-operator-agent` 0.2.13（工具契约 27），`hostModelBudget` 已开 |
| Python 侧 | 本仓打出的 `dsh_operator_agent` 0.7.2 wheel，装进全新 venv（3.12.16 + NumPy 2.5.5） |
| 模型 | 交付夹具 `installed-delivery-fixture`（OpenAI SSE），按脚本发工具调用 |
| 执行端 | `ssh h20` → GPU 5（NVIDIA H20，uuid `0c16a8be…`，CUDA runtime 13.0） |
| 远端 | Python 3.10.12 / torch 2.13.0+cu130 / NumPy 2.2.6 |
| 用例 | `h20-captured-dx` · `model.layers.1.down_proj.backward` · 目标 `sample-002.npz`（batch 6，step 1002） |
| 日期 | 2026-12-10 |

会话里一共发了 8 次工具调用，覆盖相位、目录规则与复验三段。

## 2. 相位

相位是插件的内部状态，有三个出口能看见它：`/op status` 的标签、守卫的拒绝文案、
以及同一个工具在绑定前后的放行差异。

| 观测 | 结果 | 判定来源 |
| --- | --- | --- |
| 未绑定任务时调 `operator_context` | `Prepare or explicitly resume the original host task before using its development tools.` | **插件守卫** |
| `operator_prepare` 绑定任务 | 成功（回执含 `host_task`，`run_dir` 落在本会话的工作目录） | Python 侧 |
| 绑定后再调 `operator_context` | 放行，轮到 Python 侧判：`verification_required`（该任务没有已完成的验证轮次） | **Python 侧** |
| 任务账本事件 | `task_prepared → budget_opened → budget_reserved/budget_settled ×4` | `budget_reserved` 只有 JS 侧会写 |

两条探针的**判定来源不同**，这就是相位差异本身：绑定前被插件挡在门外，绑定后插件放行、
由 Python 接手。`budget_reserved` 出现在账本里，说明 `installHostModelBudget` 确实在
这次会话里装上了并接管了模型预算。

**`/op status` 的相位标签在这次会话里读不到（`op_status_label: null`）**，原因有两层：
其一，`/op status` 是 DSH 的**原生用户命令**，而 headless 的位置参数只进提示词、不进命令层 ——
命令层需要 `command/run` 事件带 `source.kind === "user"`，headless 给不了；
其二，相位是**按会话**记的，探针要拿到绑定后那个会话的标签，就得在**同一个会话里**发这条命令，
而驱动脚本的探针是另起的一场会话。插件的 `/op status` 处理器本身在桌面端是接在原生命令层上的
（**本轮没有跑桌面端会话去实测这一点**，这里只说明为什么 headless 这条路读不到）。
相位证据因此取自守卫文案与放行差异 —— 那是不依赖命令层的观测口。

## 3. run_dir 规则

| 场景 | 结果 | 判定来源 |
| --- | --- | --- |
| 全新绝对目录 | 接受，导出成功（`self_check: passed`，`device: cuda`） | — |
| 同一个目录再用一次 | `training_repro_run_exists` / "Choose a new run_dir for this snapshot export." | Python 侧 |
| 活跃算子任务的目录 | `training_repro_run_exists`（该目录已被算子任务占用） | Python 侧 |
| 活跃算子任务里的**另一个新目录** | `请保留当前任务目录；开始独立的新任务需用户直接输入 /op new。` | **插件守卫** |

最后一条是本轮最关键的一条：**训练复现是独立的一次性任务，不挂在正在跑的算子任务上**。
这条规则此前只有插件单测（`host-model-budget.test.mjs`）覆盖，这次在真会话里复现了。

## 4. 复验

会话产出的回归包交给**另一个进程**（CLI 评测入口），在**同一张卡**上复验：

```
verdict    reproduced
reason_code ok
runs       4（缺陷版 ×2 轮 / 对照 ×2 轮）
reasons    缺陷版 1 个目标用例每轮均为 gate_failure；对照 1 个通过；修复版 2 个用例每轮全过
           各版本重复 2 轮结论一致；每轮比较记录的 impl/reference 哈希与绑定清单一致
```

**同一张卡这件事是断言出来的，不是看出来的**：`replay.card` 与导出的卡 UUID 都是
`0c16a8be-9d4a-61fc-e703-0c659f2544d4`，两侧回执逐轮记的 `cuda_device.uuid` 也是它。
（补这条断言时立刻抓到一次真问题 —— 裸 UUID 被 CUDA 当序号解析，复验静默跑到了 0 号卡。
见评审文档 P18。）

身份链（`identity`）钉住了这份包：`case_sha256` / `inputs_sha256`（两个 `.npz`）/
`reference.sha256` / `gate_sha256` / `tolerance_sha256` / `runner_sha256` /
`submission.sha256` / `versions.defect.sha256` / `versions.fix.sha256`。

## 5. 样本的来路可查

这份证据还能把「采集 → 选样 → 冻结」的**溯源链**对起来：

| 环节 | 记的是什么 |
| --- | --- |
| 采集（`capture.json`） | 每个样本的 `sha256` |
| 选样（`snapshot.json`） | 选中样本的 `sample_sha256`（可选字段，随快照走） |
| 冻结（`evaluator.json` 的 `inputs_sha256`） | 冻结进去那两个 `.npz` 的实际摘要 |

两端的摘要**逐字节相同**：

```
target.npz   5c260e0dfdcd44eb77ea08b1ec064b1470e034a95558f1d95fa2e2175d996a52
control.npz  fd7666fe7eaf5e1f31e9b444088e3db40efefffc1845889a5d4c02f343ce483b
```

采集之后样本被换掉的话，选样那一步就会拒；选样之后被换掉，冻结那一步会拒。

## 6. 这份文件里的断言

证据里的 `observed` 块是**逐条断言**的结果，不是记录：

```
probes_present  unbound_blocks_context_tool  bound_reaches_python
reused_refused  bound_dir_refused  new_dir_blocked_by_guard
export_self_check  replay_reproduced  same_card
```

任何一条不成立，驱动就判**证据不足**并以非零码退出 —— 不会写一份 `passed: true`
却把「探针根本没回包」记成「守卫放行」。

## 7. 怎么复现

```bash
work=$(mktemp -d)
.venv/bin/python benchmarks/delivery/build.py --output "$work/dist" --python .venv/bin/python
/opt/homebrew/bin/python3.12 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install -q "$work/dist/artifacts/"*.whl numpy
"$work/venv/bin/python" benchmarks/delivery/dsh_training_repro.py \
  --python "$work/venv/bin/python" --plugin "$work/dist/plugin/package" --output "$work/evidence" \
  --snapshot <采集目录>/snapshot.json --defect-file <defect.py> \
  --fix-file <fixed.py> --host h20 --gpu 5 --remote-root /data3
```

驱动脚本只用标准库，驱动的是**装好的** DSH 与打包插件，不加载源码树。三处容易踩的坑：

* 快照的 `target` / `control` 是**相对快照目录**的路径 —— 驱动按快照**实际引用**拷样本，
  采集格式的 `sample-*.npz` 也能导进去（早先硬编码拷 `target.npz`/`control.npz` 会导不进去）。
* SSH 要用真实的 `HOME`（否则找不到 `~/.ssh/config`）。
* `--gpu` 可以写序号，也可以写 UUID —— 两种写法都会被归一成 CUDA 认得的 `GPU-<uuid>` 形式。

采集本身在目标卡上跑（选样也在同一张卡上做）：

```bash
ssh h20 'python3 -m pip install -q --no-deps --force-reinstall dsh_operator_agent-*.whl &&
          mkdir -p /data3/h20-case && cd /data3 &&
          CUDA_VISIBLE_DEVICES=5 python3 demo_capture_on_device.py /data3/h20-case'
```

证据 JSON 里的绝对路径指向当次运行的一次性临时目录，临时目录清掉后这些路径即失效；
结论本身（相位、目录规则、断言、复验判据与身份哈希）都在文件里。
