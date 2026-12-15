"""适配器共用的数值比较（先数非有限值，再谈容差）。

**这是兼容壳，不是实现。** 实现已搬进 `operator_agent.framework.adapters.compare`：发行版里只有包内那一份，
这里只做转发 —— 否则「仓库树跑的」和「装出来的」会慢慢分叉。

为什么保留这条路径而不是删掉：**路径是身份**。适配器之间的关系是身份的一部分，容器模块路径不宜突变。
新代码请直接 import `operator_agent.framework.adapters.compare`。
"""
import operator_agent.framework.adapters.compare as _impl
from operator_agent.framework.adapters.compare import *          # noqa: F401,F403  公开名一次性转发


def __getattr__(name):
    """`compare.compare_arrays` 这类属性访问与 `import *` 漏掉的私有名都走这里。"""
    return getattr(_impl, name)
