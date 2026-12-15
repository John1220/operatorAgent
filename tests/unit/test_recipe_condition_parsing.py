"""配方条件「写得出就必须解析得出」的防腐守卫 (#66)。

起因是数出来的，不是审出来的：做 doc 49 §八 第 17 条那片时机械扫配方库，发现有 3 条在
`applies_when` 里写了利用率阈值（`gflops_util < 80%` / `< 50%` / `< 70%`），而
`_parse_conditions` 的入口守卫当时要的是字面量 `"utilization"` ⇒ 后面那条正则明明认得
`gflops_util < 80%`，却被守卫挡在外面 ⇒ 解析出阈值的配方数 = **0**，这 3 条今天只被
`compute_bound` 挡着。失效方式与「恒假」那批同族，但更坏：**条件不存在，于是连判都不判**，
而日志与报表里完全看不出来。

所以这里放的是**守卫而不是清单**（doc 49 §7.17 那条教训：清单会过期，守卫会在有人写新
拼法时变红）：

* 正向 —— 只要 `applies_when` 里写了 `util…< 数字`，那条配方的 `_conditions` 里就必须有阈值；
* 反向 —— 不许有「文本里没写却解析出阈值」的配方（那是解析器在替配方编条件）。

另含每个阈值的**两侧**取样（阈值 80：79.9 必须入选、80.0 必须被拒）——只在成立的一侧取样
时，把整个条件删掉也不会被看见，那正是这片自己被教过一次的事。

运行: python3 -B -m unittest tests.test_recipe_condition_parsing -v
"""

import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from operator_agent.core.hardware_caps import _KNOWN_HARDWARE, detect_hardware_caps  # noqa: E402

#: 文本里写出来的 util/bandwidth 阈值。按**整个标识符**匹配再分派, 不靠 lookbehind ——
#: 第一版写了 `(?<!\w)util\w*`，而配方写的是 `gflops_util`（前面是下划线，属于 `\w`），
#: 于是这条守卫**一个都没匹配上**，正向那条断言就变成恒真的空转 (doc 49 §八 那条
#: 「守卫的解析面窄于被测代码」的第四次出现)。
_TOKEN_THRESHOLD = re.compile(r"([a-z_]*util[a-z_]*)\s*<\s*(\d+)")


def _written_thresholds(cond_text: str) -> tuple:
    """从 `applies_when` 文本里数出 (util 阈值, bandwidth 阈值)，没写就是 0。

    ⚠️ 取**第一个**：生产那两条 `re.search` 也只取第一个，所以一条配方里写两个
    利用率阈值时，第二个是不作数的。今天没有这种写法；真有人写了，这条守卫会报
    「文本与解析不一致」，那时要做的决定是「允不允许一条配方有两个 util 阈值」，
    而不是把守卫改成跟着取第一个（那等于让守卫去适应实现）。
    """
    util = bw = 0
    for name, num in _TOKEN_THRESHOLD.findall((cond_text or "").lower()):
        if "bandwidth" in name:
            if not bw:
                bw = int(num)
        elif not util:
            util = int(num)
    return util, bw








if __name__ == "__main__":
    unittest.main(verbosity=2)
