# v0.9 训练复现评审：问题清单与处置

2026-12-09 首轮复核 · 2026-12-10 补跑真 DSH 会话后追加 P10 / P11

这份文档回答两件事：**当前实现有哪些问题**，以及**每个问题按什么处置了**。
结论来自实际执行，不是读代码得来的印象。所有复现命令都能在仓库根目录跑。

## 0. 一句话结论

CPU 闭环是真的通的（fp32/fp16 都验过，缺陷版连续两轮触发、修复版与对照全过），
但**"接真实训练采集"这一步当时会立刻撞墙**，且交接里报的三个测试数字与实测对不上。
本轮已把三个确定性缺陷修掉；剩下的都是需要真机或需要采集端配合的事。

## 1. 复核方法与实测结果

| 项目 | 复核方式 | 实测结果 |
| --- | --- | --- |
| CLI 全链路 fp32 / fp16 | 计划 §6 的命令逐条跑 | `reproduced`，4 轮运行，缺陷版 2× `gate_failure`、对照通过、修复版全过 |
| 缺陷不触发路径 | 用修复版冒充缺陷版 | `self_check: matched`，退出码 2，证据保留，不产生 artifact 目录 |
| 非法快照 | 加一个未知字段 | `training_repro_input_invalid`，退出码 2 |
| Python 测试 | `pytest tests/unit` | 4635 passed, 1 skipped, 594 subtests（280s）—— 本轮改动后为 **4662 passed, 2 skipped**（补跑真会话与复核后新增 13 项） |
| 插件测试 | `node --test test/*.test.mjs` | 206 项 → 199 pass / 7 skip / 0 fail（本轮新增守卫用例后：207 项 → 200 pass / 7 skip / 0 fail；补跑真会话后又加 4 项：211 项 → 204 pass / 7 skip / 0 fail） |
| 安装版 DSH Headless 冒烟 | 构建 wheel → 装独立 venv → `installed_smoke.py --dsh` | `{"passed": true}` —— 但只覆盖**工具发现**，没有真正调用训练复现工具 |
| **H20 真机（`ssh h20`，GPU 5）** | `--device cuda --backend ssh --host h20 --gpu 5 --remote-root /data3` | fp16 与 fp32 两档：导出自检通过，独立 CLI 复验 `reproduced`（缺陷版 2× `gate_failure`、对照通过、修复版全过）；回执记到物理卡 `GPU-0c16a8be…` / H20 96GB / CUDA runtime 13.0，远端临时目录自动清理 |
| **H20 上的真实采集** | 缺陷真的活着的训练步 → 采集适配器 → 选样 → 导出 → 复验 | 抓到 5 个 fp16 反向样本（3 触发 / 2 通过），快照 `origin: captured`，导出与独立复验均 `reproduced`，回执记 `torch 2.13.0+cu130` / `numpy 2.2.6` |
| **H20 上的包内复跑** | 把回归包传到 `/data3` 后直接 `pytest test_repro.py` | 缺陷版 `1 failed, 1 passed`；把 `impl.py` 换成修复版后 `2 passed` |
| **真 DSH 会话（2026-12-10 补跑）** | 装好的 DSH Desktop headless + 本仓打出的插件与 wheel，用交付夹具模型按脚本发工具调用 | 会话内导出成功（backend=ssh / h20 / GPU 5 / device=cuda，用例 `origin: captured`），相位守卫确认生效，独立 CLI 复验 `reproduced`（4 轮），导出与复验同一张物理卡。证据见[阶段 B 证据](dsh-training-repro-evidence.md) |

复现命令：

```bash
work=$(mktemp -d)
python -m benchmarks.demos.demo_training_repro "$work/demo"
python -m operator_agent training-repro \
  --snapshot "$work/demo/snapshot.json" --defect-file "$work/demo/defect.py" \
  --run-dir "$work/run" --json-out "$work/export.json"
case_dir=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["artifact_dir"])' "$work/export.json")
python -m operator_agent.repro.evaluate --case "$case_dir" --fix "$work/demo/fixed.py" \
  --output "$work/evaluation.json" --quiet
```

**一处已知的偶发**　全量回归里 `tests/unit/test_hitl_tools.py` 的
`test_one_reading_under_two_contracts_gets_two_consequences` 在**机器有负载**时失败过一次
（单独跑、跑整个文件、再跑全量都通过）。那条用例断言 L3 为真，而 L3 测的是
64³ matmul 在**本机 CPU** 上的加速比 —— 用例自己的注释就写着"比值在噪声带里"。
本轮改动不碰判定层与 hitl 路径（只动了 `repro/` 与取证驱动），但这条偶发是真的，
记在这里而不是当成没发生。

## 2. 问题清单

### P1 · 快照 schema 是闭集，与计划 §2 冲突 —— 已修

**现象**　`operator_agent/repro/training.py` 用 `snapshot.keys() != SNAPSHOT_FIELDS` 严格相等判定，
任何多余字段都会被拒。实测往快照加一个 `model`：

```
{"error": "training_repro_input_invalid",
 "detail": "Expected training-repro-snapshot-v1 with fields ['call_site', 'case_id', 'control', 'origin', 'rank', 'schema', 'step', 'target']"}
```

**影响**　计划 §2 的表明确要求"记录**模型或层名**、调用点、step、rank、**前向或反向阶段**"，
而 schema 里既没有模型/层名，也没有阶段——`stage='backward'` 是硬编码的。
文档自身两处矛盾：§2 要求记这些，§6 的表只列了闭集的 8 个字段，代码跟的是 §6。
接真实采集时第一个快照就会失败；即便放行，冻结元数据也只保留 5 个字段，其余全丢。

**处置**　显式增加三个可选字段 `model` / `layer` / `stage`，并保留**闭集**性质：

- 必填仍是原来 8 个；可选字段是 `model`、`layer`、`stage`；不在表里的字段仍然拒绝，
  但报错会说清"缺哪些、多了哪些、允许的可选字段是哪些"。
- `stage` 目前只接受 `backward`——前向阶段要的是另一份参考与另一套判据，不能靠改标签糊过去。
  填 `forward` 会得到一句明确的拒绝，而不是一份含义已经变了的用例。
- `model` / `layer` / `stage` 一并写进冻结元数据（`snapshot.json`），导出后可直接查。

### P2 · 训练回归包不是自包含的 —— 已修

**现象**　包内容只有输入、参考、测试和 `evaluator.json`，**没有 `conftest.py`、
`repro_gate.py`、`repro_tolerance.py`、`gate_config.json`**。拿到包直接跑：

```
$ pytest <artifact_dir>/test_repro.py
E   ModuleNotFoundError: No module named 'repro_gate'
```

通用复现包是有的（`binding.build` 会写 `conftest.py` 并下发 gate），只有训练这条路径漏了。

**影响**　计划 §5 的交付物写的是"一份**可交接的**回归包"。CLI 复验路径没问题
（评测器会重新绑定 gate），但维护者拿到这份包跑不了包里那份测试。

**处置**　冻结目录改为自包含：`impl.py`（缺陷版，沿用绑定层的命名）、`conftest.py`、
`repro_gate.py`、`repro_tolerance.py`、`gate_config.json` 一并写入，并全部进 `frozen_files`。
于是"包里的尺子和评测器用的是同一把"是可对账的事实，不是声称。
现在 `pytest test_repro.py` 在包内直接可跑，缺陷版表现为**目标用例失败、对照通过**。

### P3 · fp16 参考溢出时参考自己先炸，报错却归咎缺陷版 —— 已修

**现象**　参考实现把 float64 结果 cast 回 `dY.dtype`，非有限就抛
`ValueError('Linear dX reference contains nonfinite output')`。
用放大到 ref max 71256（> fp16 上限 65504）的输入实测，导出失败并给出：

```
"缺陷版在 test_target 上的结局是 error，不是数值断言失败:
 ValueError: Linear dX reference contains nonfinite output"
```

**影响**　导出本身是安全地拒绝了（没产出坏包），但**归因反了**：是参考装不下，不是缺陷版出错。
真实训练抓到的 fp16 梯度出现这种量级不奇怪，而这种报错会把"补采集"的活儿错记到算子头上。

**处置**　参考实现报出明确的溢出信息（精度、峰值），并新增独立错误码
`training_repro_reference_overflow`，文案直接给出可执行的下一步
（同一 step 改用 fp32 采集，或缩放张量）。参考与缺陷版同为 `error` 的两种情形，
在报告里就此分开。

**没有做的**　没有让参考返回 float64——gate 要求两侧 dtype 相同，否则会判成
`dtype_mismatch`，那反而会被当成数值失败。放宽 dtype 检查会动到通用复现链路的判定口径，
超出本轮范围。

### P4 · 插件测试的解释器探针会挑到没有 numpy 的 python —— 已修

**现象**　`integrations/dsh-operator/test/host-contract.test.mjs` 的 `findPython()`
取第一个能 `import operator_agent` 的解释器，探测时 `cwd: REPO_ROOT`。
仓库根本身就是那个包，所以系统 `python3` 探测通过——但它没有 numpy，
MCP server 一 import 就死，5 个用例收到一句看不懂的 `SdkError: Connection closed`，
而不是一条"环境不具备"的 skip。

**影响**　"199 项插件测试通过"这个数字只在设了 `OPERATOR_AGENT_PYTHON` 时成立；
默认跑是 194 pass / **5 fail**。

**处置**　探针改成 `import operator_agent, numpy`。探针不再误挑缺 numpy 的解释器；
环境里若一个都不具备，就干净地 skip 而不是报一句看不懂的 "Connection closed"。
现在**默认环境跑就是 204 pass / 0 fail**（206 → 211 项，含本轮新增的守卫用例与目录身份用例），
不再依赖 `OPERATOR_AGENT_PYTHON`。skip 文案也改成说清"要能 import 判定层**与 numpy**"。

### P5 · 交接里的三个数字与实测对不上 —— 已在计划文档更正

- "231 项 Python 检查"——实测 `pytest tests/unit` 是 **4635 passed, 1 skipped**；
  `tests/unit/repro` 只有 24 项。231 对不上任何能复现的子集。
- "199 项插件测试"——总数 206（199 pass / 7 skip），且此前依赖环境变量（见 P4，现已不依赖）。
- "DSH Headless 冒烟通过"——复核为真，但它验证的是**工具能被发现**，
  不是阶段 B 要求的"从 DSH 导出并走 CLI 复验"。

### P6 · `operator_training_repro_export` 的 schema 没有插件侧断言 —— 已修

**现象**　`host-contract.test.mjs` 只对 `operator_repro_observe` / `operator_repro_export`
断言了 required 字段、`additionalProperties: false` 和 `wait` 类型。
训练复现工具的 schema 完全不同（没有 `verification_round`、多一个 `device`），
而它在 Python 侧走 `_repro_schema` 的特判——特判的地方没有断言，改坏了只有真机才发现。

**处置**　补上断言：required 恰为 `["run_dir", "snapshot", "defect_file"]`、
`additionalProperties: false`、无 `verification_round`、`device` 枚举为 `["cpu", "cuda"]`。

### P7 · 活跃算子任务里起不了训练复现 —— 已确认，并由插件测试钉住

**现象**　`host-model-budget.mjs` 在 `active` 相位要求 `run === binding.runDir`，
而 `training_repro_tools.py` 要求 run_dir **不存在**。两条在活跃任务里无法同时满足。

**判断**　这是设计使然而非缺陷：训练复现是**独立的一次性任务**，本来就不该挂在
正在跑的算子任务上。计划 §6 写的"在新会话中调用"是正确用法——新会话（phase=initial）
不触发这两条。JS 那条拦截的文案本来就写着"开始独立的新任务需用户直接输入 /op new"，
已经指对了路。因此**不改守卫逻辑**，只把这条边界用测试钉住：
新增插件用例断言活跃任务里 `operator_training_repro_export` 被拦下，且提示里含 `/op new`。

### P8 · CLI 退出码 2 有二义性 —— 已确认，不改

`training_repro_input_invalid`（输入非法）与 `self_check: matched`（缺陷未触发）
都返回 2。JSON 里有 `error` / `self_check` 两个字段可以区分，改退出码会让
已经按 2 分支的脚本行为漂移。**不改代码**，在计划文档写明"退出码 2 = 本次没有产出可复验的包，
用 `error` / `self_check` 区分原因"。

### P9 · 没有采集适配器 —— 已修（`operator_agent/repro/capture.py`）

**原来的现象**　`training.freeze_case` 是**导入**端。代码里没有任何东西从真实 PyTorch 训练步
hook 出 `dY` / `W`——阶段 B 的"捕获小训练块的一次反向输入"只能靠人手工按约定造 npz。

**处置**　新增采集适配器，三段用法：

1. `LinearBackwardCapture(module, layer=...)` —— 在目标 `nn.Linear` 上挂 `register_full_backward_hook`，
   记下每次反向的 `dY`（输出侧梯度）与 `W`（权重）。抓到的就是训练里真正参与 matmul 的那两个量，
   PyTorch 的 `W[out, in]` 布局原样保留，不做翻译。
2. `capture.write(dir, ...)` —— 落成采集目录（`capture.json` + `sample-*.npz`），
   带上 step / rank / batch_size 与 `model` / `layer` / `param_name` / `framework_version`。
3. `select_samples(dir, defect_file)` —— 拿缺陷版逐个试样本，用**与判定层同一把尺子**
   （`|a-e| > atol` 且 `|a-e|/(|e|+eps) > rtol`）挑出**触发**的与**通过**的，
   写成 `snapshot.json` + `target.npz` + `control.npz`。挑不出就如实报错，不硬凑。

**已验证**　在 `ssh h20` 的 GPU 5 上跑了一个**缺陷真的活着的训练步**（Linear 的反向被换成缺陷核算 dX），
抓到 5 个 fp16 反向样本，自动选出 3 个触发样本与 2 个对照样本；这份**真机捕获**的快照走完
导出（device=cuda）→ 独立 CLI 复验，结论 `reproduced`，回执记录物理卡 UUID 与
`torch 2.13.0+cu130` / `numpy 2.2.6`。本地另有 8 项单元测试覆盖捕获、选样、混合精度、
目标元数据、拒绝硬凑与整链复验。

**顺带解决的两个结构问题**

其一，参考实现原本是 `training.py` 里的一段源码字符串，选样那一步靠 `exec` 把它变成模块。
仓库有一条**只减不增**的进程内 `exec` 账本守卫
（`tests/unit/test_exec_guard.py::TestTheInProcessExecInventory`），新增一处会红——
而那条守卫的立场是「新增进程内 exec 必须说清为什么不能走受控执行」。
所以参考实现被提成独立单文件 `operator_agent/repro/shipped/reference.py`：
冻结时按**字节拷**进 case 目录（沿用 `binding` 对 gate 与容差的同一做法），选样时直接 import。
于是两边是同一份字节，既没有新的 exec 站点，也没有两份会漂移的实现。

其二，快照的 `step` / `rank` / `batch_size` 一度取自采集目录的**第一条**样本。
被选中的目标不是第一条时，这份元数据描述的是另一个样本——而快照的作用恰恰是
「把用例接回那一次训练」。现在这三个字段跟着**目标样本**走，并有真机证据：
H20 上让触发落在第三条，快照写的是 `step 1002 / batch_size 6`，与目标样本一致。

### P10 · 相位守卫在真 DSH 会话里**根本没装上** —— 已修（补跑时暴露）

**现象**　首轮真会话取证里，"未绑定任务时 `operator_context` 被挡下"与"活跃任务里换新目录
被挡下"这两条**都没有发生**：调用一路到了 Python 侧。初看像是插件的相位守卫在 headless 下失效。

**真因**　守卫压根没被安装。`integrations/dsh-operator/index.mjs` 的装订条件是：

```js
if (config?.hostModelBudget !== undefined && config.hostModelBudget !== false) {
  ctx.inject(["llm", "tools", "agents", "sessionQuery"], …);
}
```

而**驱动脚本**给 `operator-tools` 写的 patch 配置里没有 `hostModelBudget` 这一项 ——
出货配置（`cordis.patch.yml`）本来带着它，缺的是这份驱动。`hostModelBudget` 缺省即"不装守卫"，
所以会话照样跑得通、工具照样可用，只是**相位这一层整个不存在**。
这也说明"会话能跑通"不等于"守卫在生效"：前者只证明工具面是通的。

**处置**　驱动脚本补上 `hostModelBudget={}`，并把回包按**形态**分类（守卫给纯文本，
Python 侧给 JSON 错误体），使证据能说清"这次拒绝来自哪一层"。
补上之后，三条相位/目录规则在真会话里逐条复现（见[阶段 B 证据](dsh-training-repro-evidence.md)）。

**教训**　相位是插件的内部状态，**会话跑通不构成它生效的证据**；只有拒绝文案与
放行差异能作证。取证脚本必须把"判定来源"记进证据，否则"没被拦"分不清是
"规则不适用"还是"守卫没装"。

### P11 · 目录身份两侧口径不同：软链写法会被判成两个目录 —— 已修

**现象**　守卫装上之后，会话直接被封：`[host_session_binding] A successful prepare/resume
has no authorized, matching task binding.`

**真因**　Python 侧用 `Path(run_dir).resolve()` 写回 `run_dir`，它**解析符号链接**；
JS 侧用 `path.resolve()`，它只做**词法归一**。macOS 上 `/var` 是 `/private/var` 的软链，
于是模型给的 `/var/folders/…` 与回执里的 `/private/var/folders/…` 不是同一个字符串 ——
**同一个目录**被判成两个，绑定被拒。守卫卡在路径字面量上，而不是卡在真正该卡的地方。

**处置**　新增 `canonicalDir` / `sameDirectory`（`host-session-lifecycle.mjs`），
按「解析最深的已存在祖先的符号链接，再接回剩余段」归一 —— 与 Python 的 `Path.resolve()`
同义，路径不存在时也不抛（prepare 的目标目录本来就是在被解析**之前**才创建的）。

**边界**　归一**只用于跨语言比较**（请求里的路径 vs 回执里的路径）；
插件自己的记账（`runDirs` / `oldRunDirs`）仍用词法路径 —— 那是插件自己的口径，
不该被宿主文件系统的软链布局改写。判定规则是**同源比字符串、异源比目录**：
两个路径都来自同一次请求（或都来自同一条回执）时按字符串比；一个来自请求、
一个来自回执时按 `sameDirectory` 比。

这条规则顺带把一处**漏网的松口**收紧：旧任务目录若换个写法（软链）再来一次，
按字符串比会把它当成新目录而放行额度，按目录比则仍然是旧目录 —— 不给新额度。

**顺带确认**　这不是只发生在 macOS 的临时目录：任何路径里有软链（`/home` 挂到别处、
工作区是软链）都会撞上同一条。

### P12 · 取证驱动只**记录**证据，不断言证据 —— 已修

**现象**　`benchmarks/delivery/dsh_training_repro.py` 只 `require(export.ok)` 与
「独立复验退出码为 0」，相位与目录规则**只写进证据文件，从不检查**。回包缺失时
`_source({})` 返回 `'unknown'`，而 `binding_allows_context_tool` 判的是
`'unknown' != 'guard'` —— 于是**"绑定后回包缺失"被记成"守卫放行"**。

**为什么这条要紧**　这份证据的全部价值在于"相位守卫确实生效"。只记录不断言时，
「没被拦」与「探针根本没回包」在文件里长得一模一样 —— 证据就自证不了自己。

**处置**　新增 `observations()`：把这一场会话观察到的事实算成一组布尔量，
逐条断言（探针齐全、绑定前守卫拒、绑定后到 Python、同目录复用被拒、
活跃任务目录被拒、换目录被守卫拒、导出自检通过、复验 `reproduced`、同一张卡）。
任何一条不成立就**判证据不足并以非零码退出**，不再写 `passed=true`。
布尔量与证据文件里的字段同源，不留第二套口径。

### P13 · 取证驱动按固定文件名拷材料，采集格式的快照导不进去 —— 已修

**现象**　驱动只拷 `snapshot.json` / `target.npz` / `control.npz`。采集器产出的快照
引用的是 `sample-002.npz` 这类名字 —— 拷过去后导入端报
`training_repro_input_invalid`（No such file or directory: …/sample-002.npz）。

**后果**　取证驱动喂不进**真实采集**的快照 —— 也就是"接生产故障"这条路的第一道门。

**处置**　新增 `copy_materials()`：读快照，按其中**实际引用**的相对路径拷样本，
名字照原样保留（不改快照内容），缺样本直接报错。

### P14 · 独立复验不继承导出实际选中的卡 —— 已修

**现象**　省略 `--gpu` 时，导出走 `gpu.resolve(None)` 按 UUID 钉一张空闲卡；
复验却收到 `--gpu none` → `resolve` 返回 `(None, "none")` → **不钉卡** →
远端进程用 **device 0**。不是"可能"落到另一张，是确定落到 0 号卡。

**为什么这条要紧**　包是在 `device=cuda` 下冻结的，复验必须跑在**同一张卡**上 ——
否则测的是另一条路径，而回执却不会说这件事。

**处置**　卡片身份取**导出回执里实际用到的那张物理卡**（`runs[].env.cuda_device.uuid`），
复验按它钉卡；两侧的卡 UUID 记进证据并**互相核对**，不一致即判证据不足。

### P15 · 采集时记的摘要没人核对，样本被换掉也照样出用例 —— 已修

**现象**　`capture.write()` 逐样本记了 `sha256`，但 `select_samples` 读档时不核对，
生成的快照也不把摘要带出去。于是链断在 capture.json → snapshot.json 之间：
冻结端的 `inputs_sha256` 是**冻结时**对 `.npz` 算的，与采集时那一份没有任何绑定。
样本在采集之后被换掉，快照仍会顶着原来那次训练的 step / rank / call_site。

**处置**　两处都补上：选样时核对采集摘要（不符即报错）；选中的样本摘要随快照的
新可选字段 `sample_sha256` 流到冻结阶段，冻结时再复核一次
（不符即 `CaseError`）。快照仍是闭集，只是多了一个登记在册的可选字段。

### P16 · 选样只能在 CPU 上做，要求 CUDA 输入的候选进不了算子 —— 已修

**现象**　`select_samples` 只给候选 numpy 数组或 `torch.from_numpy` 造的 **CPU 张量**。
要求 CUDA 输入的训练核在 CPU 上根本跑不起来；而且 CPU 与 GPU 的数值并不相同 ——
"在 CPU 上触发"不等于"在目标卡上触发"。

**说明**　这一条**不会产出错误证据**：CUDA-only 的候选在 CPU 上会报"没有样本触发"，
CPU/GPU 数值不一致会让导出自检判成 `matched`（退出码 2）。所以它是**能力缺口**
而不是错误 —— 但它正好卡住"接生产故障"（生产核多半是 CUDA/Triton 的）。

**处置**　`select_samples` 接受 `device` 参数：指定 `'cuda'` 时，候选与参考都放到
那台设备上比较。指定了设备就**不给退回 CPU 的机会** —— 退回去等于换了一条路径。
参考实现本来就支持 torch 张量（`shipped/reference.py` 走 torch 分支），判定口径
（float32 化后同一条 ruler）与 CPU 路径完全一致。

### P17 · 恢复历史会话时目录身份随文件系统变化 —— **已知限制，本轮不改**

**现象**　同一份事件最初重放成 `active`；把那个别名删掉之后（真实任务目录仍在），
重放变成 `blocked` / `host_session_binding`。原因是目录身份在**重放当下**重新解析，
解析结果依赖当下的文件系统状态。

**为什么不改**　三点：

1. 触发条件窄 —— 要两个路径写法不同**且**其中一个消失；
2. 当前行为是**失败关闭**：身份无法确认就封会话，而不是放行额度。对预算守卫来说，
   这是安全的那一侧；
3. 要修它就得动"重放是纯函数、只吃 DSH 事件"这条设计 —— 把解析出的目录身份
   **持久化**下来再喂回重放。代价与收益不匹配。

**处置**　记为已知限制，写在本文档与插件 CHANGELOG 里。下次真要在这一层做，
先想清楚持久化身份放在哪（插件自己的账本文件？还是任务目录？）。

### P18 · CUDA 把裸 UUID 当序号解析 —— 已修（新增断言自己抓到的）

**现象**　P14 的修复落地后，第一次重跑**被新加的 `same_card` 断言拦下**：导出跑在
`GPU-0c16a8be…`，独立复验却落在 `GPU-e4f8f9cd…`（0 号卡）。两边都不是"同一张卡"，
而复验的回执**不会说这件事** —— 它只报自己跑在哪张卡上。

**真因**　CUDA 认的是**序号**，或者 `GPU-<uuid>`（`nvidia-smi -L` 就是那么打）。
裸 uuid 会被当成**序号**去解析，取前导数字：`0c16a8be-…` 于是悄悄变成 **device 0**，
而且**不报错** —— 跑完了，回执看着也正常，只是跑在别人的卡上。

实测（2026-12-10，H20 GPU 5）：

```
CUDA_VISIBLE_DEVICES=0c16a8be-9d4a-61fc-e703-0c659f2544d4  → 落在 GPU-e4f8f9cd-…（0 号卡）
CUDA_VISIBLE_DEVICES=GPU-0c16a8be-9d4a-61fc-e703-0c659f2544d4 → 落在 GPU-0c16a8be-…（指定那张）
```

**为什么这条是产品级 bug**　CLI 的 `--gpu` 帮助写着"GPU 编号或 UUID"，
自动选卡路径用的是 `nvidia-smi` 给的 `GPU-` 形式（**没问题**），
但**用户手填裸 UUID**就会静默落到 0 号卡。回执里 torch 报的也正是裸 uuid ——
凡是"从回执继承卡片"的地方都会踩到。

**处置**　`gpu.pin_value()` 归一写法：裸 UUID 补上 `GPU-` 前缀，序号与已是前缀的
原样照用。`gpu.resolve()` 走这道，于是 CLI、工具面与驱动三条路都拿到 CUDA 认得的写法。

**顺带说一句**　这条是**断言**抓到的，不是人眼抓到的 —— 回执两边都写着
`NVIDIA H20`，看回执看不出跑错了卡。这就是为什么 P12 要把"只记录"改成"逐条断言"。

### P19 · 自动选卡路径没钉写法，会安静地跑在 0 号卡 —— 已修

**现象**　P18 补了 `gpu.pin_value()`，但只接在**显式**给出的卡上。自动选卡那条路
（`--gpu` 省略时按远端空闲显存挑一张）返回的是 `nvidia-smi` 给的**裸** uuid，
直接进 `CUDA_VISIBLE_DEVICES` —— 于是和 P18 一模一样：CUDA 取前导数字当序号，
`0c16a8be-…` 变成 **device 0**，不报错，回执一切正常。

**为什么它是产品级 bug**　「挑空闲最多的一张」与「跑在那张卡上」是两件事，
自动路径把前一件做对了、后一件悄悄做错了。共享机上 0 号卡往往最挤 ——
选卡的意义整个没了。

**处置**　自动路径也过 `pin_value`：`gpu.resolve()` 现在两条路给出 CUDA 认得的写法。
新增断言（`tests/unit/repro/test_repro_ssh.py`）：自动挑出来的卡必须是 `GPU-<uuid>`。

### P20 · 工具面缺「选样」与「按证据复验」两步 —— 已修

**现象**　2026-12-10 用真模型（Qwen3.8-27B）在装好的 DSH 里开了一场真会话。
Agent 自主调用了 `operator_training_repro_export`、读了回执、定位了根因（batch
行数不是 4 的倍数时清零 dX 最后一行）、写了修复版，并跑出 `reproduced` ——
**但它是用 shell 跑 CLI 评测器做的复验**，因为工具面上没有那条路。

原因有两个，都是能力缺口：

* **选样只在 Python API 里**（`capture.select_samples`）。Agent 拿到的是**采集目录**
  时，自己挑不出触发样本，只能等人先替它选好。
* **没有「用回归包复验候选」的工具**。Agent 想按证据迭代，只能绕过工具面。

**处置**　新增两支工具，契约 **28**：

| 工具 | 做什么 |
| --- | --- |
| `operator_training_repro_select` | 在**目标设备**上从采集目录挑出触发样本与通过对照，产出可导入的快照与选样回执 |
| `operator_training_repro_verify` | 用导出的回归包复验一份候选，回传逐用例的坏点数、最大偏差、首个坏点；补丁与回执落在任务目录里 |

复验的判定走**评测器核心**（`evaluator.evaluate`）—— 与独立终评同一把尺子、
同一个判定函数。Agent 在迭代里看到的结论，终评不会给相反的答案。

**选样的判据只有一份**：`shipped/repro_select.py` 与那把尺子、那份参考**按字节**
下发到目标卡，进程内与远端跑同一段代码。两处各写一遍就会漂，漂了就会出现
「选样说触发、导出说不触发」。

### P21 · 导出即封账，Agent 的迭代无处发生 —— 已修

**现象**　训练复现任务在导出成功后立刻 `task_closed`。账本对已封账的任务**拒绝
任何新事件**（`journal_closed`）—— 于是「导出 → 改候选 → 再复验」这条链在
第一步之后就断了：复验根本起不来。

**处置**　导出**不封账**：训练复现是一条**多步**的链，导出只是第一步。
一次**通过**的复验（`verdict=reproduced`）才把账封上；没通过就留着账，
Agent 还能按证据改了再试。导出**失败**时仍然封账 —— 没有可迭代的东西。

### P22 · 留出案例与冻结案例互斥，两条规则对撞 —— 已修

**现象**　「B 后」要的额外输入是**冻结**的训练案例（自带触发样本、对照与测试）。
但两条既有规则互斥：

* `evaluate.py` 的留出分支**要求**提交测试（`--test`，或 `<case>/test_repro.py`）；
* `evaluator.evaluate` 对冻结案例的提交测试**直接拒**（"A frozen case supplies
  its own regression test"）。

也就是说：留出材料一旦是冻结案例，留出评测**根本跑不起来**。

**处置**　两件事：

* 冻结的留出案例用**它自己的**回归测试（提交物不是它的一部分）；
* 冻结案例的身份不再只能由「导出回执」给出 —— `evaluator.evaluate` 接受
  `expected_case_sha256`：**调用方断言**的 case 摘要。那份断言来自**密封清单**
  （解封时逐文件核对过明文摘要），与导出回执等价 —— 甚至更强，因为它覆盖
  每一个文件，不只是 `evaluator.json`。断言与实际字节对不上，照样拒。

### P23 · 验收驱动解析了解释器的软链 —— 已修（差点测成别的路）

**现象**　第一次跑「B 后」验收驱动，会话**顺利跑完**：Agent 读材料、连上 H20、
在 GPU 上分析样本、自己写了一套回归包与运行器、产出补丁与回执 —— 全程没用任何
算子工具。看起来像「Agent 不爱用工具面」，其实是**工具面根本没接上**：

```
/opt/homebrew/opt/python@3.12/bin/python3.12: Error while finding module
specification for 'operator_agent.app.mcp_server' (ModuleNotFoundError)
mcp-operator (...): Error: mcp-client(operator): initial connection or tool
synchronization failed
```

**真因**　驱动里写了 `Path(args.python).resolve()`。venv 里的 `bin/python` 是指向
基础解释器的**软链**，resolve 之后拿到的是基础解释器 —— 它的 site-packages 里没有
本仓，MCP 服务端起不来。而 DSH 对「一个插件没接上」是**容忍**的：会话照跑，
模型只是看不到那几支工具，于是用 shell 把活全干了。

**为什么这件事比它看起来严重**　它测的是**另一条路**，而且**看起来还挺像样**：
Agent 确实在 GPU 上复现了故障、确实产出了补丁与回执。如果验收只断言「Agent 交付了
补丁与回执」，这一轮会被判成**通过** —— 验的不是工具面。

**处置**　两处：

1. 驱动**不解析**解释器路径（venv 的软链要留着）；
2. 证据里加两条**前置断言**：`mcp_server_connected` 与 `operator_tools_offered` ——
   算子工具得真的摆到模型面前，否则后面那些断言量的不是工具面。

这条与 P12 同一类：**只记录不判断**，等于没测。

### P24 · 留出明文与密钥还在 DSH 够得着的地方 —— 已修（盲测原来不是盲的）

**现象**　验收驱动在启动 DSH 之前，把**留出案例的明文目录**原样留在盘上，又把 0600 的
密钥写进**会话目录的同级路径**。DSH 与验收方是**同一个账号**，而它有本地文件与 shell
工具 —— 它 `cat` 一下就能读到密钥，再解开那 11 个 `.enc`。

**为什么这不是小事**　留出的额外输入里，`target.npz` / `control.npz` 是**输入本身**，
而参考实现随每个导出包一起走（本来就公开）。所以密钥一旦可读，Agent 就能拿额外的输入
去跑参考，把修复**调**到那组输入上 —— 那不叫「在没见过的输入上也成立」，那叫「对着答案
改」。而当时的证据只验了一件事：**不给密钥解不开**。那是机制的一半。

**处置**　三处，都改成可测的：

1. **密钥不落盘**：驱动在内存里生成密钥，只经**环境变量**交给终评子进程
   （`REPRO_HELD_OUT_KEY`），任何文件里都不出现它；
2. **明文开会前消失**：冻结出来的案例与它的**采集原件**都被**消费**掉（采集原件里的
   样本与冻结案例里的 `target.npz` 是同一批字节，光删案例不够）；
3. **盲测可测**：`held_out.blindness()` 按**内容摘要**扫盘（不是按路径），报四件事：
   被消费的路径确实不在了、密钥不出现在任何文件里、盘上没有留出答案的副本、
   不给密钥解不开。

**仍然挡不住的**　同一账号下的进程能读别人的内存与 `/proc`。`held_out.py` 的模块说明
里写着这件事；要真正的隔离得换账号或换机器。本次把「盘上还有没有」这一层做到可核对，
并把剩下的那一层**如实写进证据**，没有假装它被挡住了。

### P25 · 可见复验通过就封账，独立终评的结果进不了交付 —— 已修

**现象**　复验工具一旦判 `reproduced`，任务就在监督者里封成
`completed` / `training_repro_verified`。而两次独立终评是在 **DSH 会话退出之后**由脚本
跑的，结果只进了证据 JSON。于是：**额外输入判失败时，用户拿到的仍然是先前那份交付，
任务也仍然是 `completed`。** 「通过了」与「成立了」被合成了一件事。

**处置**　分工改成三段：

```
可见复验通过  →  只记「候选已提交」（job 事件上带 candidate），账不封
独立终评      →  会话之外：可见包 + 封着的额外输入，各判一次
finalize      →  两份都 reproduced 才封成 training_repro_verified；否则 training_repro_rejected
```

`operator_agent/repro/finalize.py`（新建）做最后一段，并且**核对**：两份回执都在、都判
`reproduced`、判的**源码摘要**与账本里提交的那份候选是同一份 —— 否则会出现「终评判的
是另一份候选」的拼接。最终交付写进 `final-receipt.json`，那才是交付；Agent 在会话里
写的说明只是「它打算交什么」。

### P26 · 每次候选复验都拿一份新的超时额度 —— 已修

**现象**　复验用导出那个目录，失败就留着账让 Agent 再试；但每次复验都按**本次参数**
重新算 deadline。于是 N 次重试就是 N 份完整超时，没有总量，也没有次数上限 —— 外层会话
超时只能截断整场运行。

**处置**　额度在**开局**冻结一次（选样那一步），写在任务目录的
`training-repro-budget.json` 里：`task_timeout`（整条链的总时限）、`max_candidates`
（最多几个候选）、`reserved_final_s`（给会话之外的终评留的）。导出**继承**选样的那一份
（快照就住在选样任务目录里），所以选样花掉的时间也算在总额里；各步共同消耗，候选数
用尽就拒 —— 理由写明是**额度**，不是「你做错了」。

### P27 · 验收可以把不同任务的产物拼成一次通过 —— 已修

**现象**　驱动**分别**取最后一个完成的选样、导出与复验，再用导出的包与复验的补丁去跑
终评。于是不同 `case_id`、不同回归包路径、缺会话完成证据的记录凑在一起，判据照样全过。

**为什么这是验收本身的漏洞**　它量的不是「这是一条链」，而是「每一步各自成功」。把
「不同任务的产物拼起来」判成通过，等于没验。

**处置**　`build_chain()` 把五段串成一条：选样的样本摘要 = 导出快照的样本摘要；
复验的回归包路径 = 导出那份；复验绑定的案例摘要 = 导出的案例摘要；复验判的源码 =
账本里提交的候选 = 补丁文件的字节；两次终评各自绑对它那一份（可见的绑导出包，留出的
绑密封案例）。新加三条**必要条件**：`chain_consistent`、`session_completed`
（退出码 + 会话终态事件）、`final_delivered`（终评判过且已封账）。

### P28 · 提示词写死一张卡，终评却各挑各的 —— 已修

**现象**　自然语言任务里写死「h20 的 5 号卡」，而只有独立终评读命令行的 `--host` /
`--gpu`；省略 `--gpu` 时两次终评还**各自**自动选卡。

**处置**　驱动**先**把目标解析成**一个**具体值（`resolve_target`），提示词用它、两次
终评也用它（`--gpu` 显式钉住）；再把导出自检、复验、两次终评回执里的**物理 GPU UUID**
逐份核对，必须是同一张。

### P29 · 证据里的「被拒过」只认一个错误码 —— 已修

**现象**　驱动的拒绝识别写的是「回包里出现 `training_repro_run_exists` 就算被拒」。
那一轮真模型恰好被工具面拒了一次（把 `backend` 写成 `cuda`，回包是
`invalid_repro_arguments`）—— 证据里的 `refusal_was_loud` 却是 **false**。

**为什么这不只是个措辞问题**　「失败是响亮的、模型能自己恢复」这条性质，恰恰要在
**模型真的撞上拒绝**的时候才验得到。只认一个错误码，等于把其余所有拒绝都不算 ——
探针漏报，性质就没被验。

**还有一个更隐蔽的一半**　DSH 把工具的**错误回包**记成 `Error: {json}` —— 那不是合法
JSON，驱动原来直接 `json.loads` 失败就退化成 `{'raw': ...}`，错误码整个丢了。

**处置**　两处：回包解析先剥掉 `Error: ` 前缀再解析（解析不出来才退化成原文）；
拒绝识别改成「回包里有 `error` 码、且**没有** `verdict`」—— 后半句是必须的：
候选没过（`verdict=patch_fails`）也是 `ok=false`，把它算成「被拒」会把证据读反。

## 3. 本轮改动清单

| 文件 | 改动 |
| --- | --- |
| [`operator_agent/repro/training.py`](../../operator_agent/repro/training.py) | 快照可选字段 `model`/`layer`/`stage`；冻结目录自包含（`impl.py` + gate + 容差 + conftest）；参考溢出信息 |
| [`operator_agent/app/training_repro_tools.py`](../../operator_agent/app/training_repro_tools.py) | 新增 `training_repro_reference_overflow` 错误码 |
| [`operator_agent/repro/capture.py`](../../operator_agent/repro/capture.py) | 新增采集适配器：反向钩子 + 样本落盘 + 自动选样（P9） |
| [`operator_agent/repro/shipped/reference.py`](../../operator_agent/repro/shipped/reference.py) | 参考实现提成独立单文件：冻结时按字节拷进 case 目录，选样时直接 import —— 两边同一份字节 |
| [`benchmarks/demos/demo_training_repro.py`](../../benchmarks/demos/demo_training_repro.py) | 受控用例的快照写出 `model`/`layer`/`stage`，让示例本身演示新契约 |
| [`benchmarks/demos/demo_capture_on_device.py`](../../benchmarks/demos/demo_capture_on_device.py) | 真机采集示例：缺陷活着的训练步 → 抓样本 → 选样 |
| [`tests/unit/repro/test_training_capture.py`](../../tests/unit/repro/test_training_capture.py) | 采集适配器的 5 项检查（无 torch 时 skip） |
| [`integrations/dsh-operator/test/host-contract.test.mjs`](../../integrations/dsh-operator/test/host-contract.test.mjs) | python 探针加 numpy；补训练复现工具的 schema 断言；skip 文案 |
| [`integrations/dsh-operator/test/host-model-budget.test.mjs`](../../integrations/dsh-operator/test/host-model-budget.test.mjs) | 新增用例：活跃算子任务里训练复现被拦下，且提示指向 `/op new`（P7） |
| [`tests/unit/repro/test_training_repro.py`](../../tests/unit/repro/test_training_repro.py) | 补 4 组用例：可选字段、未知字段与未实现阶段、包内独立复跑、溢出错误码 |
| [`docs/v09/training-repro-plan.md`](training-repro-plan.md) | 实测数字、快照字段、包内容、退出码语义、采集适配器立项 |
| [`docs/v09/host-workflow.md`](host-workflow.md) | 补一节训练复现接入的证据状态 |
| [`benchmarks/delivery/dsh_training_repro.py`](../../benchmarks/delivery/dsh_training_repro.py) | 真 DSH 会话驱动：相位、`run_dir` 规则与独立复验的取证（P10 补上 `hostModelBudget`，回包按判定来源分类） |
| [`integrations/dsh-operator/host-session-lifecycle.mjs`](../../integrations/dsh-operator/host-session-lifecycle.mjs) | 新增 `canonicalDir` / `sameDirectory`：目录身份按同一个目录比，不按字符串（P11） |
| [`integrations/dsh-operator/host-model-budget.mjs`](../../integrations/dsh-operator/host-model-budget.mjs) | 三处跨语言目录比较改用 `sameDirectory`（P11） |
| [`integrations/dsh-operator/test/host-session-lifecycle.test.mjs`](../../integrations/dsh-operator/test/host-session-lifecycle.test.mjs) | 新增 3 项：软链写法绑定到同一任务目录；`canonicalDir` 解析最深已存在祖先；旧目录换个写法仍不给新额度 |
| [`integrations/dsh-operator/test/host-model-budget.test.mjs`](../../integrations/dsh-operator/test/host-model-budget.test.mjs) | 新增 1 项：守卫比目录不比写法（P11） |
| [`docs/v09/dsh-training-repro-evidence.md`](dsh-training-repro-evidence.md) | 阶段 B 证据说明（新建） |
| [`docs/v09/evidence/dsh-training-repro-evidence.json`](evidence/dsh-training-repro-evidence.json) | 阶段 B 原始证据（新建） |
| [`operator_agent/repro/capture.py`](../../operator_agent/repro/capture.py) | 选样核对采集摘要；快照带出 `sample_sha256`；`select_samples` 支持 `device`（P15 / P16） |
| [`operator_agent/repro/training.py`](../../operator_agent/repro/training.py) | 快照新增可选字段 `sample_sha256`；冻结阶段复核采集摘要（P15） |
| [`benchmarks/delivery/dsh_training_repro.py`](../../benchmarks/delivery/dsh_training_repro.py) | `copy_materials()` 按快照实际引用拷样本；`observations()` 逐条断言证据；复验继承导出实际选中的卡并核对两侧设备身份（P12 / P13 / P14） |
| [`tests/unit/repro/test_dsh_delivery_driver.py`](../../tests/unit/repro/test_dsh_delivery_driver.py) | 11 项：守卫配置、材料拷贝按实际引用、证据逐条断言、同一张卡（P12 / P13 / P14） |
| [`tests/unit/repro/test_training_capture.py`](../../tests/unit/repro/test_training_capture.py) | 新增 4 项：采集后样本被换掉即拒；摘要流到冻结并复核；显式设备；CUDA-only 候选（无 CUDA 时 skip）（P15 / P16） |
| [`operator_agent/repro/infra/gpu.py`](../../operator_agent/repro/infra/gpu.py) | 新增 `pin_value()`：裸 UUID 归一成 `GPU-<uuid>`，CUDA 才认得（P18） |
| [`tests/unit/repro/test_repro_ssh.py`](../../tests/unit/repro/test_repro_ssh.py) | 新增 1 项：裸 UUID 的钉卡写法（P18） |
| [`operator_agent/repro/infra/gpu.py`](../../operator_agent/repro/infra/gpu.py) | 自动选卡那条路也过 `pin_value`（P19） |
| [`tests/unit/repro/test_repro_ssh.py`](../../tests/unit/repro/test_repro_ssh.py) | 新增 1 项：自动挑出来的卡必须是 `GPU-<uuid>`（P19） |
| [`operator_agent/repro/shipped/repro_select.py`](../../operator_agent/repro/shipped/repro_select.py) | 选样判据提成**一份**：进程内与下发到目标卡跑同一段代码（P20） |
| [`operator_agent/repro/capture.py`](../../operator_agent/repro/capture.py) | 选样委托给那份共享判据；新增远端选样（把判据、尺子、参考按字节带过去）与落盘 |
| [`operator_agent/app/training_repro_tools.py`](../../operator_agent/app/training_repro_tools.py) | 新增 `select` 与 `verify` 两个工具实现；复验走评测器核心（P20） |
| [`operator_agent/app/mcp_server.py`](../../operator_agent/app/mcp_server.py) | 工具面加两支（契约 28）；说明段补上选样与复验两步（P20） |
| [`operator_agent/app/tool_calls.py`](../../operator_agent/app/tool_calls.py) | 两个新工具进监督与账本；导出不再封账，通过的复验才封账（P20 / P21） |
| [`operator_agent/core/task_journal.py`](../../operator_agent/core/task_journal.py) | 账本词表加两个 operation（Python 与 JS 各一份） |
| [`integrations/dsh-operator/journal.mjs`](../../integrations/dsh-operator/journal.mjs) | 同上：账本校验词表跟着 Python 走 |
| [`operator_agent/repro/evaluator.py`](../../operator_agent/repro/evaluator.py) | 冻结案例的身份可由调用方断言（`expected_case_sha256`）（P22） |
| [`operator_agent/repro/evaluate.py`](../../operator_agent/repro/evaluate.py) | 留出分支支持冻结案例：用自己的回归测试，case 身份取自密封清单（P22） |
| [`operator_agent/app/cli.py`](../../operator_agent/app/cli.py) | 新增 `training-repro-select` / `training-repro-verify` 两个子命令 |
| [`benchmarks/delivery/dsh_training_repro_agent.py`](../../benchmarks/delivery/dsh_training_repro_agent.py) | 「B 后」验收驱动：真模型真会话 + 独立终评（可见包 + 封着的额外输入）（新建） |
| [`benchmarks/demos/demo_capture_on_device.py`](../../benchmarks/demos/demo_capture_on_device.py) | 采两组**不相交**的样本（Agent 可见的一组、事先留出的一组） |
| [`tests/unit/repro/test_training_agent_tools.py`](../../tests/unit/repro/test_training_agent_tools.py) | 新建 9 项：选样、共享判据、导出→复验、失败复验留账、封账时机、留出评测、摘要对不上即拒 |
| [`tests/unit/repro/test_dsh_agent_driver.py`](../../tests/unit/repro/test_dsh_agent_driver.py) | 新建 6 项：相位守卫与真模型都接上、必要观察是验收判据而非模型行为、长工具顺着 invocation 走到终态 |
| [`docs/v09/evidence/dsh-training-repro-agent-evidence.json`](evidence/dsh-training-repro-agent-evidence.json) | 「B 后」证据原文（schema `dsh-training-repro-agent-evidence-v1`） |
| [`operator_agent/repro/held_out.py`](../../operator_agent/repro/held_out.py) | 新增 `blindness()`：按**内容摘要**扫盘，测「留出答案还留得下吗」（P24） |
| [`benchmarks/delivery/dsh_training_repro_agent.py`](../../benchmarks/delivery/dsh_training_repro_agent.py) | 密钥只进内存（经环境变量交给终评子进程）；明文开会前被消费；新增 `build_chain()`、`resolve_target()`、会话完成与最终交付的必要条件（P24 / P27 / P28） |
| [`operator_agent/repro/finalize.py`](../../operator_agent/repro/finalize.py) | 新建：独立终评决定任务终态与最终交付；核对两份回执与账本里提交的候选（P25） |
| [`operator_agent/app/tool_calls.py`](../../operator_agent/app/tool_calls.py) | 复验通过只记「候选已提交」，**不封账**；额度在开局冻结、各步共消耗、候选数有上限（P25 / P26） |
| [`operator_agent/app/training_repro_tools.py`](../../operator_agent/app/training_repro_tools.py) | 任务额度（`training-repro-budget.json`）：开局冻结、导出继承选样的那一份；选样回执记**实际钉住**的卡 |
| [`operator_agent/core/task_journal.py`](../../operator_agent/core/task_journal.py) | 投影带上 `candidate`：候选已提交是 Job 的一格事实，不是任务终态（P25） |
| [`operator_agent/app/mcp_server.py`](../../operator_agent/app/mcp_server.py) | 三个训练复现工具加 `task_timeout` / `max_candidates`（契约 29）；说明段写明「复验通过 ≠ 链做完了」与额度是任务级的 |
| [`operator_agent/app/cli.py`](../../operator_agent/app/cli.py) | 新增 `training-repro-finalize` 子命令：人要走同一条链时不必绕开工具面 |
| [`operator_agent/repro/capture.py`](../../operator_agent/repro/capture.py) | 远端选样回传**解析之后**的钉卡值（`5` 与 `GPU-<uuid>` 是同一张卡，不是两个值）（P28） |
| [`tests/unit/repro/test_training_agent_tools.py`](../../tests/unit/repro/test_training_agent_tools.py) | 新增 8 项：终评封账（通过 / 判不过 / 判的不是同一份 / 没有候选）、额度继承与耗尽、盲测四条 |
| [`tests/unit/repro/test_dsh_agent_driver.py`](../../tests/unit/repro/test_dsh_agent_driver.py) | 新增 6 项：自洽链通过；**不同任务的产物拼不成一次通过**；混合终评、盲测、交付、同一张卡各自的必要条件（P27） |

## 4. 仍然未验证的部分

这些**不是**评审能替代的，需要真机或真实训练环境：

- **国产卡**（阶段 C）：整条链路都还没开始。
- **训练步验收**（阶段 D）：明确不在本轮范围。
- **首版 Agent 验收**（阶段 B 后）：**已通过**，见
  [`dsh-training-repro-agent-evidence.md`](dsh-training-repro-agent-evidence.md) ——
  真模型在真会话里自己走完选样 / 导出 / 复验三步，**先失败再按数值证据改对**；
  20 条必要观察全部成立；独立终评在可见包与封着的额外输入上都是 `reproduced`，
  并由终评决定封账与交付；留出答案是盲的（盘上无明文、密钥不落盘）。
  **未覆盖**：Agent 自主性的**上限**只在一个受控用例上验过（缺陷是注入的）；
  额外输入只有一组，检验的是「换一个 batch 还成立」，不是泛化；
  真模型在这条链上是否**稳定**选择工具面而不是绕开它（一次会话的结果不是统计结论）；
  这一轮 Agent 没撞上拒绝，所以「拒绝响亮、模型能自己恢复」不在本证据的判据里；
  **同账号的内存隔离**没做到（见 P24）。
- **选样那个任务不封账**：选样、导出是**两个**任务目录，只有导出那个（复验与候选在
  里面）会被终评封上。选样任务留在 `active` —— 它确实做完了，但账本上没人去封它。
  这是既有的小疏漏，不影响交付判定（本轮未改）。
- **历史真实故障试点**：采集与选样已经是**真机真训练步**（H20 上缺陷活着的 torch 反向，
  选样在同一张卡上做），但那个缺陷是**注入**的 —— 不是生产里那次真实故障。
  拿到真实训练产物后走同一条链路，才算接上。
- **恢复期目录身份随文件系统变化**（P17）：已知限制，失败关闭，本轮不改。
- **`/op status` 的相位标签在 headless 会话里读不到**：它需要 DSH 的原生用户命令，
  headless 的位置参数只进提示词、不进命令层；而且相位是**按会话**记的，
  标签得在绑定后那个会话里才拿得到，而驱动脚本的探针是另起的一场会话。
  插件的 `/op status` 处理器在桌面端接的是原生命令层（本轮**没有**跑桌面端会话实测）。
  相位证据因此取自守卫文案与放行差异。

另外一件**已知但可接受**的事：回归包现在自带一份冻结的 `repro_gate.py` / `repro_tolerance.py`，
而独立评测器用的是**已安装包**里的那两份。同一次导出时两者字节相同；
但包发出去以后如果本仓升级了判定口径，包里那份不会跟着变，两者就会分叉。
回执里的 `gate_sha256` 能让这件事**被查到**，但不能让它不发生。要根治只有两条路：
要么评测器改为优先用包里的 gate，要么在包里记下它对应的包版本。

## 5. 下一步的先后顺序

按[计划文档](training-repro-plan.md)的阶段划分，阶段 B（**H20 技术验收**）与
阶段 B 后（**首版 Agent 验收**）都已通过，接下来是**产品验收**与**常规化**，不是链路打通：

1. **首版 Agent 验收**——从用户自然语言任务出发，让 Agent 自己选样、导出、改候选、
   按证据迭代并提交独立终评。阶段 B 验的是「链路可用」（夹具按脚本发工具调用）；
   这一轮验的是「Agent 自主走完全程」。**已通过**（证据见
   [`dsh-training-repro-agent-evidence.md`](dsh-training-repro-agent-evidence.md)）。
2. **历史真实故障试点**——拿到一条真实故障的原始材料后走同一条链路，
   并与工程师直接用 CLI 排查做对照，记录排障收益。**下一件事**。
3. **把真会话取证纳入常规回归**：当前只有一次性脚本 + 一份证据文件；
   它值得变成一条常规门（至少是"插件配置里 `hostModelBudget` 不能缺"这条 ——
   缺了它会话照样跑通，守卫却整个不在）。
4. **国产卡与训练步验收**（阶段 C / D）。
