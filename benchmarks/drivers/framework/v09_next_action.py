"""决定 → 下一步的翻译表（历史上的 `v09_` 编号）。

**这是兼容壳，不是实现。** 实现已搬进 `operator_agent.framework.next_action`：发行版里只有包内那一份，
这里只做转发 —— 否则「仓库树跑的」和「装出来的」会慢慢分叉。

为什么保留这条路径而不是删掉：**路径是身份**。它与 `from_run` 同属一条链，路径在文档与回执里出现过。
新代码请直接 import `operator_agent.framework.next_action`。
"""
import operator_agent.framework.next_action as _impl
from operator_agent.framework.next_action import *          # noqa: F401,F403  公开名一次性转发


def __getattr__(name):
    """`next_action.next_action` 这类属性访问与 `import *` 漏掉的私有名都走这里。"""
    return getattr(_impl, name)
