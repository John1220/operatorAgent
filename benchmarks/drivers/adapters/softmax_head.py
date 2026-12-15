"""Softmax 分类头的调用点适配器。

**这是兼容壳，不是实现。** 实现已搬进 `operator_agent.framework.adapters.softmax_head`：发行版里只有包内那一份，
这里只做转发 —— 否则「仓库树跑的」和「装出来的」会慢慢分叉。

为什么保留这条路径而不是删掉：**路径是身份**。`framework_accept.adapter` 冻结的是 `benchmarks.drivers.adapters.softmax_head:make`，它进契约哈希。
新代码请直接 import `operator_agent.framework.adapters.softmax_head`。
"""
import operator_agent.framework.adapters.softmax_head as _impl
from operator_agent.framework.adapters.softmax_head import *          # noqa: F401,F403  公开名一次性转发


def __getattr__(name):
    """`softmax_head.make` 这类属性访问与 `import *` 漏掉的私有名都走这里。"""
    return getattr(_impl, name)
