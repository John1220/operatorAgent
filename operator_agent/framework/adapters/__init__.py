"""框架验收的调用点适配器：把「某个算子」接进真实的模型前向，并给两臂提供同一把尺。

一个适配器要实现同一份接口（`kernel` / `forward` / `synchronize` / `compare` /
`set_implementation` / `call_counts` / `identity` / `kernel_quality`），并用
`CANDIDATE_SLOTS` 声明候选入口收哪些语义槽。驱动、判据、回执格式、决策链一行都不用改 ——
「再加一个算子」只增一个文件。

⚠️ `module:factory` 这个字符串是**契约可见的身份**：它落在 `framework_accept.adapter`
里并进契约哈希。已冻结的契约写的是 `benchmarks.drivers.adapters.*`（历史上适配器住在
研究场），那条路径保留为兼容壳；新契约请写 `operator_agent.framework.adapters.*`。
"""