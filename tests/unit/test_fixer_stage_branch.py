"""修复取向按「哪一级报的失败 + 库里怎么归类」分支 —— CUDA-Harness §4.3.1 的两路
加 Fabrica 行 521-522 的第三路 interface repair (docs/research/55 §3.3, 本文件量具见下)

外部一手 (arXiv:2609.00058v1, 逐字核过):
    "The refinement branches based on which validation stage reports the failure.
     ... When the kernel fails functional validation, the agent is instructed to
     retreat to a more conservative implementation, prioritizing correctness
     above all else."
    "When optimization is built on a kernel that looks high-performance but is
     functionally flawed, subsequent refinement typically remains trapped in the
     same faulty pattern."

我方的先决事实 —— **这一段被自己纠正过两次, 两次都错在「只核机制、没核入口」**。
① 原本写「`app/conductor.py:780` 交进来的是 `[r for r in verify_results if not r.passed]`,
   所以 L2 数值失败会**顺带**和 L3『还不够快』同框」。读回 `verifier.verify()`
   (`operator_agent/decide/verifier.py:233-249`) 是: 每一级失败就 `return results` ——
   **fail-fast**, 一份 `verify_results` 里最多只有一个未通过的级别 ⇒ 同轮 L2+L3 不可达。
② 我改口成「跨轮经 `history_cases` 并存, 因为 L3 会被 `app/conductor.py:948-951` 记进库」。
   这句也错: Fixer 那条支路被 `app/conductor.py:763` 的 `l1_l2_failed` 门挡着, 循环外那处
   兜底入库 `:952-955` 明写 `if any(level in (L1, L2))` ⇒ **今天的代码不产 L3 记录**。

结论: `_L2_RETREAT` 末句那句「若错误信息里同时出现性能未达标」今天是**明标的保险**,
不是现行路径的描述。两条通道各由本文件一条结构性守卫钉住
(`TestThePerformanceTextIsDeadProseForNow`), 任一松掉就得重读它。
方向没变 (两条通道都可能带性能文本), **通道变了** —— 这就是 doc 49 §八 第 26 条。

变异标定 (每条只改一处, 逐轮复原 + 复原后逐字节断言。2026-09-29 把**两张表合成一张**跑完。
规格已进仓库 (`benchmarks/mut_specs/fixer_stage_branch.py`, harness 见
`benchmarks/calibration/mutation_calibrate.py`) —— 所以下面每行的**锚点**就是括号里那句改动, 而
「哪条用例为什么红」由脚本自己给, 不再靠这张表的手抄数):
    行为分母 (带 kill witness): 18/18 拦住   结构分母 (只有结构守卫杀得掉): 3/3 拦住
    两个分母必须分开报 —— 合成一个「21/21」会把「今天行为不可区分」那三行算成行为证据。
    M1 `stage_directive` 恒返回 `_L1_INPLACE`      → 7 条红
    M2 恒返回 `_L2_RETREAT`                        → 6 条红
    M3 分支条件 `"L2" in levels` 改成 `"L3"`        → 6 条红 (让性能失败决定取向正是原文
       说的那个陷阱; 注意红名单里**也**有活通道那条 —— 它同样依赖取向由 L2 触发)
    M4 模板删掉 `{{stage_directive}}`               → 9 条红 (含 #67 的装配契约: 值算了没人读)
    M5 模板把它换成死文字                           → 9 条红
       ⚠️ 红名单与 M4 **逐条相同** (9 条) —— 归属复核过: 两行改的是同一处占位符的两种
          失效形态 (删掉 vs 换成死文字), 读者是同一批断言, 不是脚本串了味道。
    M6 模板恢复「在编译 (L1) 或功能 (L2) 验证中失败」 → 2 条红 (装配契约 + 那句被合写的旧话)
    M7 调用处把级别写死成 `{"L1"}`                  → 4 条红
    M8 删掉 `_L2_RETREAT` 的末句「本轮**不要**为此优化」
                                                  → 1 条红 (那条防御性的 L2+L3 优先级用例)
    M9a 上下文检索里滤掉 L3                        → 2 条红
    M9b 合并处滤掉 L3 (两条检索通道一起)             → 同样 2 条红
       ⚠️ 红名单与 M9a **逐条相同** (2 条) —— 复核过: M9b 是 M9a 的超集 (它在合并处把
          两条通道一起滤掉), 到达的是同一批断言; 两行都保留是因为失效点各在一层。
    M11 [结构] 把 `conductor` 那道 `l1_l2_failed` 门放宽到 L3
                                                  → 1 条红 (钉那句保险可达性的那条门守卫)
                                                  隔离理由: 今天没有任何输入能让 L3 单独
                                                  进到这条支路 (上面 ② 那段先决事实), 所以
                                                  行为侧不可区分, 只有那条结构断言杀得掉
    ── 以下 10 行是本片 (第三路 interface repair) 的整条链, 一层一条 ──
    M12 `failure_class` 返回**整条签名** (本片的原始 bug)
                                                  → 3 条红
    M13 调用处漏传第二个参数 ⇒ 第三路成死代码         → 1 条红
    M14 分流条件恒假                               → 2 条红
    M15 分流条件恒真 (一切失败都算接口)              → 12 条红
    M16 [结构] 取向自己正则判文案、不走分类器 (两套口径) → 1 条红 (那条 AST 结构守卫)
                                                  隔离理由: 今天两条通道对同一份门文本给出
                                                  同一个桶名 ⇒ 无输入可观察差异, 它防的是
                                                  「词表一改两者就分家」那次
    M17 `failure_class_of` 取错段 (取层级而非类名)    → 3 条红
    M18 归类词表里那条 marker 删掉                   → 5 条红
    M19 门文案改一个字 (词表与文案脱钩)              → 7 条红
    M20 删掉第三路那句改动范围锁                     → 2 条红 (第一版**逃逸**, 见下)
    M21 [结构] 只改桶名常量的值 (改名)                 → 1 条红 (第一版被我当作「应全绿的对照」)
                                                  隔离理由: 分流键是单点、改名两侧一起动
                                                  ⇒ 今天行为不可区分; 杀它的是把
                                                  `L1|interface_mismatch|-` 整个钉成期望值
                                                  那条 —— 桶名已进已入库记录 id

⚠️ 这张表**第一版不是 10/10**: M9a 当时全绿。原因不在本文件, 而在
`FailureDatabase.search_by_error` 末尾的兜底 —— 零词元重叠/取不出词元时它
`return candidates[:limit]`, 把不相关的历史记录带进 prompt, 而 `generate/fixer.py:423` 按
「在不在这份返回列表里」给它们打上 `[错误相似度命中]`。也就是说: 一条声称「按 Jaccard>0
匹配」的检索, 在没匹配到时**照样返回**, 于是 M9a 滤掉上下文通道后记录从「假命中」那条路
回来了。修掉兜底 (core/kernel_db.py, 用例在 `tests/unit/test_failure_memory.py`) 之后 M9a 才归位。
**这条「逃逸」不是用例写松了, 是被测代码里一只真的「把没找到说成找到了」** —— doc 49 §八
第 26/27 条、CHECKLOG I16/I17。

第一轮跑这张表时**归属是错的**: 脚本只在最后统一复原文件, 于是改模板的 M4/M5/M6
一直留在盘上, 后面两条 fixer 变异的红其实是 M6 的红 (那句把两个占位符一起删掉,
装配契约必然红)。加了逐轮复原 + 复原后逐字节自检才是上面这份: M6 从 4 条红变 2 条,
M7/M8 不再挂着与它们无关的 `test_every_passed_name_appears_in_the_template`。
教训不是「全绿骗人」这一种, 而是**串味道的红会把账记到错的守卫头上** —— 照着它去
加固, 加固的是那条本来不需要加固的 (docs/research/55 §六, 陷阱族第 ㉒ 次)。

本片跑出的两条不在「分流有没有效」那一层, 都在量具自己身上:

- **M20 是这次唯一一条逃逸**。那条用例只朝一个方向查 (「别人的段落里没有我这句取向」), 于是
  把第三路**自己**那句范围锁删掉时, 所有缺席断言全体成立。⇒ 互斥/差集这类判据必须**在场 +
  缺席两个方向都查**; 只写单向时, 「内容被删」正好落在盲区里。这是「判据方向写反」那只的孪生
  (CHECKLOG I18)。
- **M21 我原本设计成「应当全绿的对照组」**, 理由是分流键已经收进 `kernel_db` 那一个常量, 改值
  不该有后果。它红了一条: `tests/unit/test_failure_memory.py:113` 把整串 `"L1|interface_mismatch|-"`
  钉成期望值 —— 桶名是**已入库记录 id 的一部分** (`cx-{task_id}:{signature}`), 改名会让历史
  记录与新归类分家。⇒ 「收成单点」只覆盖**产它的那一半代码**, 名字一旦被写进别的事实就不再是
  自由重构。我这轮又一次**只数了产者、没数读者**, 与 §八 第 26 条同一个错 (CHECKLOG I19)。

⚠️ 上一版在 doc 41 里把这张表写成「13 行、13/13」, 其中 **M10a/M10b 两行的锚点在任何文件里
都查不到** (既不在本文件的表里, 也不在脚本留在文档里的描述里) ⇒ 那个数字不可复现。上面这份是
一次跑出来的, 每行的锚点写在括号里, 下次能照着重建脚本。

运行: python3 -m pytest tests/unit/test_fixer_stage_branch.py -q
"""

import ast
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_FIXER_SRC = os.path.join(_ROOT, "operator_agent", "generate", "fixer.py")
with open(os.path.join(_ROOT, "operator_agent", "decide", "verifier.py"), encoding="utf-8") as _fh:
    _VERIFIER_SRC = _fh.read()


def _early_returns(src: str) -> list:
    """找出 `Verifier.verify()` 里「某级失败就 return」的早退点。

    只认这个形状: `if not <x>.passed: … return …`。它服务的断言是「同一次 verify() 的
    结果列表里最多只有一个未通过的级别」, 所以匹配器自己也要有反空转用例 (见
    `test_that_guard_is_not_a_no_op`)。
    """
    tree = ast.parse(src)
    fn = next((n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "verify"
               and any(a.arg == "kernel_code" for a in n.args.args)), None)
    if fn is None:
        raise AssertionError("找不到带 kernel_code 参数的 Verifier.verify —— 解析面对不上被测代码")
    return [n for n in ast.walk(fn)
            if isinstance(n, ast.If) and isinstance(n.test, ast.UnaryOp)
            and isinstance(n.test.operand, ast.Attribute)
            and n.test.operand.attr == "passed"
            and any(isinstance(s, ast.Return) for s in n.body)]

from operator_agent.core.kernel_db import (  # noqa: E402
    FAILURE_CLASS_INTERFACE, failure_class_of, failure_signature,
)
from operator_agent.core.schemas import (  # noqa: E402
    TaskSchema, SourceSpec, TargetSpec, ConstraintSpec,
    TaskType, TaskComplexity, Precision,
    VerificationResult, VerificationLevel,
)

GOOD = "import numpy as np\n\ndef kernel(A, B):\n    return A @ B\n"
BROKEN = "import numpy as np\n\ndef kernel(A, B:\n    return A @ B\n"


class _LLM:
    """记录每一次 chat 的 prompt; 每次都回一份能通过预检的代码。"""

    def __init__(self):
        self.prompts: list[str] = []

    def chat(self, messages, **kw):
        self.prompts.append(messages[-1]["content"])
        return f"```python\n{GOOD}```"

    def chat_json(self, messages, **kw):
        self.prompts.append(messages[-1]["content"])
        return {}


def _task():
    return TaskSchema(
        task_id="t-stage",
        task_type=TaskType.OPERATOR_GENERATION,
        source=SourceSpec(kernel_type="matmul", complexity=TaskComplexity.LOW),
        target=TargetSpec(hardware="mock_gpu", dsl="python"),
        constraints=ConstraintSpec(precision=Precision.FP32, max_error=1e-5),
    )


def _res(level, msg):
    return VerificationResult(level=level, passed=False, message=msg, error_log=msg)




# 门自己产的那份文本长什么样, 不由本文件规定 —— 夹具必须**调用那道门**。
# 这条核函数与下面那份输入集是 doc 41 §六 里真实拦下的形状 (多一个必填的 BLOCK、
# 少一个调用方会传的 bias)。
_GATE_SRC = ("import triton\nimport triton.language as tl\n\n"
             "@triton.jit\ndef kernel(X, Y, BLOCK: tl.constexpr):\n    return\n")
_GATE_INPUTS = ["X", "Y", "bias"]   # 与 `input_key_sets` 给门的那份同形 (键名列表, 不是 dict)


def _interface_gate_text() -> str:
    from operator_agent.core.interface_contract import check_kernel_interface

    verdict = check_kernel_interface(_GATE_SRC, _GATE_INPUTS)
    text = verdict.problem
    # 夹具自己先过一道: 门哪天不再拦这个形状, 后面所有用例就都在测一份假的错误原文
    assert text is not None, "夹具那份代码不该被门放过 —— 否则下面的用例失去被测对象"
    assert verdict.applicable is True, "夹具是 Python 源码, 这道守卫必须适用"
    assert "签名与之对不上" in text, "门的话改了 ⇒ 归类词表与第三路取向都哑了"
    return text


def _gate_result():
    """**逐字照 `decide/verifier.py:285-292` 的形状**造一条接口契约失败 (message 只有一行,
    完整文本在 error_log; 取向读的是 error_log, 与库里归类同一个口径)。
    """
    text = _interface_gate_text()
    return VerificationResult(
        level=VerificationLevel.L1_COMPILE, passed=False,
        message="编译失败: " + text.split("\n")[0], error_log=text,
        metrics={"compile_status": "interface_mismatch", "backend": "fake"},
    )








if __name__ == "__main__":
    unittest.main(verbosity=2)
