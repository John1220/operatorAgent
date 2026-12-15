"""从冻结证据取候选的框架验收入口（历史上的 `v09_` 编号）。

**这是兼容壳，不是实现。** 实现已搬进 `operator_agent.framework.from_run`：发行版里只有包内那一份，
这里只做转发 —— 否则「仓库树跑的」和「装出来的」会慢慢分叉。

为什么保留这条路径而不是删掉：**路径是身份**。`contract.json` 的 `framework_accept.adapter`、文档与命令行都按这些路径找入口。
新代码请直接 import `operator_agent.framework.from_run`。
"""
import operator_agent.framework.from_run as _impl
from operator_agent.framework.from_run import *          # noqa: F401,F403  公开名一次性转发


def __getattr__(name):
    """`from_run.load_candidate` 这类属性访问与 `import *` 漏掉的私有名都走这里。"""
    return getattr(_impl, name)


def main(argv=None):
    return _impl.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
