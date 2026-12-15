"""真机核对「负样本记账」与「排序轴」 (doc 49 §7.14 / §7.15 / §八 第 13 条)

跑法 (会触发 deploy(), 需要能连到 GPU 机; **不消耗任何 LLM token**):
    python3 benchmarks/verify/verify_corpus_honesty.py

要还的债: §7.14 (失败语料的三处记账) 与 §7.15 (排序轴的先验数) 落地时**只有离线用例**,
而离线用例喂的是我自己写的错误文本。签名 `level|cls|frame` 的三个成分里, `cls` 走关键词表
还是走「最后一个异常名」、`frame` 在远端回传的错误原文里到底是不是恒为 `-`、真实文本能不能
在 JSONL 里逐字往返 —— 都取决于远端那份载荷长什么样, 离线用例回答不了。doc 45 §八 的三条
改判条件 (签名碎成 1:1 / `unknown` 桶占比 >1/3 / 栈帧成分从不发火) 要的是**真实文本的分布**,
而截至本次只有 3 条。

臂之间只差「失败从哪来」—— 六个各有独立根因的真实失败, 全部经**生产函数**
`Conductor._record_failure` / `_save_to_db` 入库, 不是另写一份记账代码:

| 臂 | 注入 | 期望的来源 |
|---|---|---|
| R1 | 模块级 `__import__("…absent…")` | 远端 ModuleNotFoundError |
| R2 | 模块级读一个未定义名 | 远端 NameError |
| R3 | 模块级 `1 // 0` | 远端 ZeroDivisionError |
| R4 | 模块级 `"x" + 7` | 远端 TypeError |
| L1 | 未终结的函数定义 (语法错) | 本地语法预检 |
| L2 | `def kernel(X, weight)` 少一个入参 | 本地接口契约检查 |

为什么「来源」是硬门而不是读数: 一条被本地预检拦掉的失败, 它的错误文本是**我们自己写的**,
拿它算出来的签名分布不代表语料将来收到的是什么样文本; 反过来若一个设计成远端的臂其实在
本地就红了, 说明预检变强、远端那类文本进不了语料。两种都会让读数失去意义, 所以先门后读数。

判据 (方向都口算过, 见文末 `main()` 里的 checks):
  · **注入的两个语料实例就是被写的那两个, 且落点在临时目录** —— 这条是第一版探针缺的,
    它因此把 7 条探针记录写进了仓库语料而自己全绿: `FailureDatabase` 有 `__len__`, 空实例
    是 falsy 的, 而 `Conductor.__init__` 写的是 `failure_db or FailureDatabase()` (已修,
    `is None` 判断 + `tests/unit/test_kernel_db_persistence.py::TestInjectedCorpusIsTheOneWritten`)
  · 每条真实失败落库时 `fixed is False`, id 是 `cx-{task_id}:{签名}` (内容派生, 不是插入序号)
  · 签名里不含 `/` 或 `\\` —— 它是跨运行语料的键, 带路径就等于把那台机器写进仓库
  · 同一条失败以两个 task_id 各记一次 ⇒ `recurrence()` 对该签名数到 **2** (复发门的前提)
  · 一次真实 L3 读数经 `_save_to_db` ⇒ `score` 就是测得的比值; 这条真实记录把 `_perf_weight`
    从 0 抬起, 且严格高于 `KernelDatabase` **自己的** 那批 seed 的权重上界 (口径取模块自身的
    数据算, 不抄数字 —— 以后给 seed 补了实测值, 这条会跟着动)
  · 六个臂里没有两个不同根因被合并成同一个签名 —— 碎分 (签名≈记录) 与过并 (记录>签名)
    是同一道门的两个失效方向, 只盯一个会漏掉另一个
  · `speedup_vs_baseline` 与 `baseline_time_ms / min_time_ms` 一致 (量具自检)
  · 真实错误文本在临时 JSONL 里往返后逐字相等, 每个 id 只回一条
  · `FixerAgent.produce_reflexion()` 在无 LLM 时返回 None —— F1 那个「已沉淀」分支的前提
  · 检索方向: 相似度高的**未修复**那条, 必须排在无关但 `fixed=True` 那条之前 (F3)

读数 (不判对错, 只打分布): 记录数 vs 不同签名数、`unknown` 桶占比、栈帧非 `-` 的条数、
`is_promotable_failure` 的放行率、六个臂里几个到了远端。

⚠️ 只打印派生值 (层级、类名、布尔、计数)。远程错误原文带那台机器的工作目录与用户名,
不进 stdout、不进仓库; 语料写到 `tempfile` 目录, 跑完即弃 —— 本驱动不该在
`output/failure_db.jsonl` 里留下任何一行 (这条也是硬门, 见 J10)。
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from operator_agent.core.backend_caps import Cap  # noqa: E402
from operator_agent.core.kernel_db import (  # noqa: E402
    FailureDatabase, FailureRecord, KernelDatabase, _perf_weight, is_promotable_failure)
from operator_agent.execute.remote_executor import RemoteExecutor  # noqa: E402
from operator_agent.core.schemas import (  # noqa: E402
    ConstraintSpec, KernelArtifact, Precision, SourceSpec, TargetSpec, TaskComplexity,
    TaskSchema, TaskType)
from operator_agent.decide.verifier import Verifier  # noqa: E402

BASE = (Cap.REAL_DEVICE, Cap.SAME_DEVICE_BASELINE)
ROWS, COLS = 16384, 6144
KEYS = {"X", "weight", "bias"}

LN_BODY = '''
@triton.jit
def _ln(x_ptr, w_ptr, b_ptr, y_ptr, n_rows, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / n_cols
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * n_cols + cols,
             (xc * rstd * w + b).to(y_ptr.dtype.element_ty), mask=mask)


def kernel(X, weight, bias):
    n_rows, n_cols = X.shape
    Y = torch.empty_like(X)
    _ln[(n_rows,)](X, weight, bias, Y, n_rows, n_cols, 1e-5,
                   BLOCK=triton.next_power_of_2(n_cols))
    return Y
'''

LN_HEAD = '''
import torch, triton, triton.language as tl

'''

# (标签, 毒在哪一行, 期望来源: "remote" | "local")
FAILING_ARMS = (
    ("R1 模块级导入一个不存在的模块", 'MISSING = __import__("probe_absent_module_x")\n', "remote"),
    ("R2 模块级读未定义名", 'SCALE = UNBOUND_PROBE_NAME + 1\n', "remote"),
    ("R3 模块级除零", 'DENOM = 1 // 0\n', "remote"),
    ("R4 模块级 str + int", 'STAMP = "x" + 7\n', "remote"),
    ("L1 未终结的函数定义 (语法错)", "", "local"),
    ("L2 接口契约少一个入参", "", "local"),
)


def arm_code(label, poison):
    if label.startswith("L1"):
        # 语法错: 截断 kernel() 的定义 —— 本地 compile() 必红, 不该发去远端
        return LN_HEAD + poison + LN_BODY.split("def kernel")[0] + "def kernel(X, weight, bias):\n"
    if label.startswith("L2"):
        body = LN_BODY.replace("def kernel(X, weight, bias):", "def kernel(X, weight):")
        return LN_HEAD + body
    return LN_HEAD + poison + LN_BODY


def make_task(task_id, min_speedup=0.0):
    return TaskSchema(
        task_id=task_id,
        task_type=TaskType.OPERATOR_GENERATION,
        source=SourceSpec(kernel_type="layernorm", complexity=TaskComplexity.MEDIUM),
        target=TargetSpec(hardware="nvidia_gpu", dsl="triton", compute_units=78,
                          warp_size=32, required_caps=BASE),
        constraints=ConstraintSpec(precision=Precision.FP32, min_speedup=min_speedup,
                                   max_error=1e-1),
    )


def inputs():
    rng = np.random.default_rng(29)
    return {"X": rng.standard_normal((ROWS, COLS)).astype(np.float32),
            "weight": np.ones(COLS, dtype=np.float32),
            "bias": np.zeros(COLS, dtype=np.float32)}


def origin_of(result):
    """这条 L1 失败是本地拦的还是远端报的 —— 只从结果里能读到的信号判, 不靠臂名"""
    metrics = result.metrics or {}
    if metrics.get("compile_status") == "interface_mismatch":
        return "local"
    # §22.2 的执行器拦下候选（编译超时 / 撞上限）是**本地**发生的事：`compile_status`
    # 取 `compile_<status>` 那一族（生产者 `verifier._verify_compile`）。漏了这一支，
    # 一次本地超时会被这条探针读成「远端报的」—— 结论方向正好相反。
    if str(metrics.get("compile_status") or "").startswith("compile_"):
        return "local"
    if "本地语法预检失败" in (result.message or ""):
        return "local"
    return "remote"


def repo_lines(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0




