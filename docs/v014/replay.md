# P0 · 在安装包中离线复算 Qwen3 决策

目标是独立核对历史实验，运行时只需要安装带本次改动的 wheel 和一个示例文件。无需仓库、DSH、Torch、Triton、模型权重、SSH 或 GPU。历史决定不代表当前机器性能。

## 准备和分发

在构建机仓库根目录执行。第一条命令只用于制备材料。记录输出的 SHA-256，与示例文件通过可信渠道一起交付。

```sh
python -m benchmarks.experiments.v014.bundle qwen3.zip
python -m pip wheel --no-deps . -w dist
```

控制机在空目录新建虚拟环境，安装构建出的本地 wheel。开发包沿用项目元数据版本 0.7.2，直接安装同名公开版本无法得到该功能。

```sh
python -m pip install "$WHEEL"
operator-agent model replay --bundle qwen3.zip \
  --sha256 16bb7b02814970e31b71ea67c1bcbe5fa0375167b5cda2eb7e424443746bf2b3 \
  --json-out replay.json
```

本次示例的摘要对应 v0.13 冻结材料。可选的 --sha256 校验整个文件，省略时只做内部一致性检查。校验和不提供发布者身份认证。退出 0 表示复算完成，逐长度查看 outcomes 和 decision.decisions。证据不足时退出 2，返回 insufficient_evidence，不返回可执行路线。输出不会更改在线模型。

## 数据与判定

版本 operator-agent.qwen3-replay.v1 使用平铺的未压缩 ZIP，文件和解包内容各限 16 MiB。manifest.json 固定格式版本和五个成员的 SHA-256。profile.json 包含分组事件和原始配对，evidence.json 包含 DSH、回放、模型发现数据及计数器，trial.json 是独立验证窗口，candidate.py 与 kernel.py 是两份原始内核。源码只计算摘要，不导入、不执行、不解压到磁盘。

[复算实现](../../operator_agent/decide/workloads/bundle.py) 从 profile 重算热点排名，复用已有 plan 和 decide。校验物理 GPU、PyTorch 版本、源码、输入及试验顺序。没有将历史 ranking、plan 和 decision 作为包输入。旧材料未记录所有环境字段，不能据此推断其他运行栈或语料的可迁移性。

## 已核对

Python 3.9.6 和 3.12.16 分别安装本地 wheel，仅带 NumPy 运行依赖。两个环境的排名、候选表、最终决定与 v0.13 归档逐项相同。分别替换源码、错配 GPU、删除留出及颠倒配对执行顺序，重算成员清单后再试，两环境均拒绝四种异常。
