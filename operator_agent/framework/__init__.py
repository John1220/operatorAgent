"""框架验收层：把一份**已冻结的算子证据**放进真实的模型调用点，再给出采用/保留/待重测。

这一层是 v0.9 的「第二段验收」。算子级（`decide/`）回答「这个核在声明域内对不对、快不快」；
这一层回答另一个问题：「把它塞进整层前向之后，模型是变快还是变慢」。两者的结论可以相反 ——
今天 H20 上的 softmax 就是：算子级 1.51×（且测量 `uninformative`），整层却是慢 74%。

三个模块各管一段，判据与词表都不重写：

    next_action.py     决定 → 下一步（deliver / fix / optimize / retest / stop）
    model_forward.py   两臂按块交错测量，产出带有效性回执的两份读数
    from_run.py        从 run_dir 的冻结证据取候选（完整性 / 源码哈希 / 契约+L2 三道核对）

**为什么在包里而不是 `benchmarks/` 下**：`benchmarks/` 是研究场（142 个平铺脚本、几十 MB
的输入清单），`operator_agent*` 才是发行物。测量驱动留在研究场里，装出来的包就永远只能
回一句「这个能力不随包发行」。搬进来之后，发行版里的 `operator_framework_accept` 与仓库树
里是同一份实现。

**代价如实说**：这一层要 torch（它要真的跑模型前向），而 `operator_agent` 的控制面是零第三
方依赖的。所以 torch 是**可选依赖**（`pip install dsh-operator-agent[framework]`），缺它时
工具面回 `framework_runtime_unavailable` 并说明装什么，而不是抛 ImportError。

**适配器的导入路径是身份**：`contract.json` 的 `framework_accept.adapter` 冻结的是
`benchmarks.drivers.adapters.<name>:make` 这样的字符串，它进契约哈希。所以老路径
（`benchmarks/drivers/adapters/`）留着只做 re-export 的兼容壳，实现只有包里这一份；
新契约请直接写 `operator_agent.framework.adapters.<name>:make`。
"""