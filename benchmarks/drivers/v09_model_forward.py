"""两臂按块交错测量的前向验收驱动（历史上的 `v09_` 编号）。

**这是兼容壳，不是实现。** 实现已搬进 `operator_agent.framework.model_forward`：发行版里只有包内那一份，
这里只做转发 —— 否则「仓库树跑的」和「装出来的」会慢慢分叉。

为什么保留这条路径而不是删掉：**路径是身份**。`benchmarks/` 下的回归检查与探针按这个路径引用它。
新代码请直接 import `operator_agent.framework.model_forward`。
"""
import operator_agent.framework.model_forward as _impl
from operator_agent.framework.model_forward import *          # noqa: F401,F403  公开名一次性转发


def __getattr__(name):
    """`model_forward.run_paired_acceptance` 这类属性访问与 `import *` 漏掉的私有名都走这里。"""
    return getattr(_impl, name)


def main(argv=None):
    return _impl.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
