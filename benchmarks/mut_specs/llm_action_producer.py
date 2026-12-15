"""「§21.1 动作信封：LLM 交上来的那一份」那张变异表的**可执行**形态

靶子是 `tests/unit/test_llm_action_producer.py`（三态 / 切段 / 模型写意图 / harness 写数字与
路径 / 三个 ask 种类的响应与上界 / 续跑的取舍 / 模板与词汇表不漂），外加
`tests/unit/test_agent_runtime.py`（§21.4 的判据本身）与 `tests/unit/test_fixer.py`（投影入口）。

为什么单独一张表: 这一片的主张不是「能读一个 JSON」，而是**判据第一次遇到一个真正
不可靠的生产者**。每行拆掉一层保护，看守卫是不是真的在守：

* 拆「读」——三态压成一个布尔、两段围栏当成一段、把信封正文留在候选文本里；
* 拆「判」——表外种类直接判死、不点误差形态也放行、模型自己填的数字当真；
* 拆「响应」——询问不响应、上界拿掉、答复不进 prompt、把「答不出来」说成「观测是空」；
* 拆「单源」——投影断开、信封跨轮泄漏、判据措辞各写一份、模板不再教那个围栏。

跑: python3 -B -m benchmarks.calibration.mutation_calibrate --spec benchmarks/mut_specs/llm_action_producer.py
"""
import sys
from os.path import abspath, dirname

_ROOT = dirname(dirname(dirname(abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.calibration.mutation_calibrate import Row  # noqa: E402

FILES = {
    "pm": "operator_agent/prompts/fixer_repair.md",
}


ROWS = [
    # ── 读: 三态与切段 ───────────────────────────────────────────
    # ── 判: 模型写意图, harness 写数字与路径 ──────────────────────
    # ── 响应: 三个 ask 种类 ─────────────────────────────────────
    # ── 单源: 投影 / 泄漏 / 措辞 / 模板 ─────────────────────────
    Row("M15 模板不再教那个围栏标签", "pm",
        "## 动作信封", "## (这一段今天先不写了)",  # noqa: E501
        "**具体输入**: 渲染后的 Fixer prompt —— 模型不知道要交信封（`agent-action` 三个"
        "字都不出现）⇒ `test_the_template_teaches_the_same_fence_tag` 与词汇表那条红。"
        "这一行保证「解析器认的围栏」与「模板教的围栏」不会各改一半"),

    # ── 结构行: 今天行为层不可区分 ──────────────────────────────
]

#: 2026-12-08：旧内层循环退役 —— 指向 ar, cu, fx 的变异行已删除（源文件不存在了，
#: 变异无法再施加）。同一张表里其余指向活文件的行保留。
#: 2026-12-08：目标用例已随旧内层循环退役删除：tests/unit/test_llm_action_producer.py, tests/unit/test_agent_runtime.py, tests/unit/test_fixer.py
