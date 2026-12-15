"""框架验收的**决策链** —— 2026-12-07 起实现在 `operator_agent/framework/`。

留在这里的三个模块都是**兼容壳**：从冻结证据取候选、决定 → 下一步、两臂交错测量。
搬走的理由是发行边界：`benchmarks/` 是研究场（142 个平铺脚本、几十 MB 输入清单），
不属于 wheel；测量驱动留在研究场里，装出来的包就永远只能回一句「这个能力不随包发行」。

老路径保留是因为**路径是身份**：`contract.json` 的 `framework_accept.adapter` 冻结了
`benchmarks.drivers.adapters.<name>:make` 这样的字符串并进契约哈希。实现只允许有一份，
这里只做转发；新代码 import `operator_agent.framework.*`。
"""
