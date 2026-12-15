# GPU 主机候选容器沙箱（已封存）

2026-11-27 封存。DSH 当前采用 KernelAgent 式进程执行，入口见[候选执行方式](../candidate-sandbox.md)。

下文保留原设计、各阶段实施笔记和 H20 实测。§14、§15 的记录按当时的进度阅读。分离判卷进程、剩余探针和容器内 NCU 端到端接线均在封存时停止推进。文中的部署步骤和待办仅供复盘。

**代码注释里的章节引用指本文件。** `benchmarks/sandbox/`（2026-12-07 起；此前是
`operator_agent/execute/sandbox/` 与 `remote_scripts/sandbox_*.py`）里的 `§5.x` / `§7.1` /
`§15.x` 全部指向下文，不是指向当前的[候选执行方式](../candidate-sandbox.md)。这些代码默认关闭
（`OPERATOR_AGENT_SANDBOX` 缺省 `off`），留着是为了让封存方案的判据与实测可复盘，不是日常执行路径。
`tests/*/sandbox/` 的用例已随封存删除。

评审基线：分支 `codex/v0.9-task-declaration`，HEAD `840ca98`，含未提交改动。行号会随后续修改漂移，代码引用以文件与符号为主。

标注约定：**已核**＝本轮读到仓库代码或文档；**未核**＝需要登录 GPU 主机实测，本轮没有上机；**外部**＝引自仓库外的官方文档，注明抓取日期。

本文回答"怎么做、怎么证明有效"。它不改任何判据、容差、资格规则或入库门；沙箱没有落实时的处理是拒判，不是放宽。

## 1. 为什么要做

### 1.1 现状执行链路（已核）

```
控制机
  SSHExecutor._ssh_exec_json()
    ssh <别名> "cd <work_dir> && OPERATOR_AGENT_GPU=<n> ~/.local/bin/uv run python <runner>"    JSON 走 stdin
      GPU 主机
        run_kernel.py
          物化输入、算参考、计时、比较、判容差      都在这个进程里
          _load_module() / exec(code, ns)          候选代码也在这个进程里
```

一次性调用、常驻会话（`runner_server.py`）和 NCU 采集三条路共用同一份分派 `run_action`。部署由 `deploy()` 完成：`_setup_uv_env()` 在运行时安装 uv 与依赖，再把 runner 和十几个同级模块 scp 进 `work_dir`。

### 1.2 三个口子（已核）

| 口子 | 事实 | 出处 |
|---|---|---|
| A 判卷可被候选触碰 | 候选与计时、参考、比较同进程 | `run_kernel.py` 的 `_load_module`、`run_verify`、`_bench_pair_interleaved` |
| B 远端没有隔离 | 以 SSH 登录用户的完整权限运行，无文件与网络隔离；runner 与候选是同一个可写用户 | `_ssh_exec_json`；`exec_guard.py` 模块说明里的"远端侧零覆盖"；`session_control.py` 模块说明 |
| C 凭据可读 | `~/.ssh` 私钥对生成的代码可读 | [research/02](../../research/02-远端执行的信任边界实测.md)（2026-09-24 实测） |

两点补充：

- **登录用户很可能是 root。** 2026-11-24 之前工作目录都在 `/root` 下（[remote-workdir](../../testing/remote-workdir.md)）。这是从文档推断的，未核。
- **静态审计不管这个面。** `anticheat.static_audit` 拦的是原生算子回退和少数 import，不拦 `open`、`socket`、`subprocess`。

第二步仍将 `reference_source` 和候选送入同一 runner。此时 L2 通过只表示该 runner 在给定用例上报告通过。报告应同时标记 `judge_isolated=false`。要求独立正确性证据或防评测作弊的用途须等第三步另行验收。

### 1.3 触发不需要模型变坏

research/02 列了三条现实路径：

- 粘贴进来的参考代码里带注入指令。
- 一段算对了结果、又顺手读文件的核。
- 普通的低级错误把 home 内容写进产物，经 `output/` 和 `logs/` 回流到控制端和模型上下文。

这台机器是多租户共享的。

### 1.4 已经有的部分

- **本地**：`exec_guard.py` 把本地候选执行搬进受控子进程，落实了墙钟、rlimit 和进程组清理。
- **控制机上的外层 agent**：DSH 自带沙箱，另有 macOS seatbelt 实验，见 [S5 隔离与监督](../s5-isolation-and-supervision-20261028.md)。不在本文范围。
- **设计规范**：[§22.2](../autonomous-operator-agent-design.md) 列了九项，其中文件系统白名单和网络默认关闭没有落地。

## 2. 目标与边界

### 2.1 要保证的性质

| 编号 | 性质 | 落实手段 | 回执项 |
|---|---|---|---|
| I1 文件 | 宿主数据只通过批准的挂载暴露，工作区与临时存储按任务隔离 | 只读根文件系统、核对挂载来源与实际挂载表 | `rootfs_ro`、`code_ro`、`mounts`、`home_private` |
| I2 网络 | 除 loopback 外没有网络 | `--network none` | `network` |
| I3 权限 | 候选的有效 UID/GID 均非 0、无 capability、禁止提权、seccomp 生效 | `--user`、`--cap-drop ALL`、`no-new-privileges` | `uid`、`gid`、`caps`、`no_new_privs`、`seccomp` |
| I4 资源 | 内存、进程数、单文件大小、临时盘、墙钟有上限 | cgroup、rlimit、tmpfs、启动器计时 | `memory_limit`、`pids_limit`、`file_size_limit`、`wall` |
| I5 判卷 | 参考、比较、最终裁决在候选之外，计时单列来源 | 第三步独立 judge，墙钟校验见 §6.4 | `judge_isolated`、计时来源 |
| I6 回执 | 每次执行关联到实际容器的强制状态，证据缺失即拒判 | 启动器先封存执行前读数，再发候选，独立记录退出状态 | `sandbox.enforcement` |
| I7 清理 | 任务结束或超时后，候选整棵进程树被回收且可核对 | 容器退出状态 | `container.exited` |

### 2.2 不解决的问题

- 宿主内核与驱动的漏洞，以及侧信道。
- 显存和算力的硬隔离，MIG 除外。
- 模型侧提示注入的内容本身。
- MCP 工具的授权。工具调用不经过 DSH 审批层是授权问题，要另行处理。

### 2.3 约束：不扭曲计时

- 用标准 OCI 运行时。gVisor 和 Firecracker 在系统调用层加开销，会抬高 launch 地板，L3 读数就变了。
- CPU 用 cpuset 钉核，不配 CFS 配额。配额节流会让线程停到下一个周期，计时出现毫秒级毛刺。
- 启用后要重标定，清单见 §5.12。

## 3. 总体设计

### 3.1 信任域

```
控制机（可信，持有 SSH 凭据、契约、参考实现）
   │ SSH 任务专用密钥，只能调用固定启动器
   ▼
GPU 主机上的启动器 sandbox_launch.py（可信：起容器、收状态、写回执，不执行候选代码）
   │ 按 profile 起容器
   ▼
容器（候选代码只在这里执行）
```

三条原则：

1. SSH 任务私钥留在控制机。宿主 root 只用于管理和启动容器，候选始终使用非特权身份。
2. 启动器不执行候选代码。
3. 判卷代码来自只读挂载，不来自候选可写的目录。

### 3.2 机制选型

| 机制 | 隔离什么 | 选不选 | 理由 |
|---|---|---|---|
| OCI 容器（Docker、Podman、Apptainer） | 文件、网络、权限、资源 | 选，作为主体 | 一次配齐；GPU 注入成熟；核的执行路径不变 |
| bwrap、nsjail | 同上，不带镜像 | 备选 | 主机上可见 bwrap；GPU 设备与驱动库要自己挂 |
| gVisor、Firecracker | 另一个内核边界 | 不选 | 见 §2.3 |
| 用户命名空间 | 容器内 uid 映射为宿主的无特权用户 | 有则更好 | rootless Podman 默认带；Docker 要配 `userns-remap` |
| MIG | 显存与算力的硬件切分 | 不作前提 | 需要管理员、卡支持、空闲时切分；测到的不是整卡 |

### 3.3 分三步交付

| 步骤 | 解决 | 不解决 | 规模 |
|---|---|---|---|
| 一、限定 SSH 任务入口 | DSH 密钥只能提交启动器认可的请求 | 候选进程的权限、文件与网络隔离由第二步落实 | 管理员配置任务密钥和固定启动器入口 |
| 二、容器包裹 runner | I1–I4、I6、I7 | I5，候选仍在判卷进程里 | 启动器、镜像、控制端命令拼装、探针 |
| 三、判卷与候选分进程 | I5 | GPU 级隔离 | 拆分 `run_kernel.py` |

复用宿主 root 时，第一、二步一起上线。两步验收通过后才开放候选任务。第三步复用同一启动器和探针。第二步、第三步完成后各重标定一次。

做完第二步可以对外说"候选代码在受限容器里执行"；I5 要等第三步。

## 4. 第一步：限定宿主 root 的用途与候选执行身份

**如果 H20 已允许 root 公钥登录，可以复用这个宿主账号，省去创建专用登录用户的步骤。** root 负责部署和启动容器。候选的编译、首次导入、L2 验证、L3 计时和 NCU 采集都在容器内以非特权身份执行。已有普通账号和 rootless Podman 的主机也可以沿用原账号。

1. **部署与派发分开（已落地，见 §15.11）。** 管理员用独立凭据安装启动器、镜像和只读 runner。控制端的 DSH 派发器只持任务专用私钥。管理员将对应公钥写入宿主账号的 `authorized_keys`，为这把钥匙同时设置 `restrict` 和 `command="<启动器绝对路径>"`。前者关闭转发和 PTY 等功能，后者固定入口。启动器及其配置、依赖和各级父目录均由管理员控制。
2. **启动器只接收任务协议。** DSH 通过 stdin 提交结构化请求。启动器拒绝非空的 `SSH_ORIGINAL_COMMAND`，按允许的操作校验请求，自行选择已部署的镜像和 profile、解析任务目录、核对 GPU 租约。调用方无权指定宿主命令、挂载或容器运行参数。
3. **在加载源码前落实身份。** 启动器为容器显式指定 `--user <数字 UID>:<数字 GID>`，两者均非 0。宿主无需为这两个编号创建登录账号。管理员须为候选预留无特权的编号，并按实际 UID 映射分配任务目录权限。候选只能写本任务的工作目录和限额内的临时目录。宿主 home、SSH 凭据和容器运行时 socket 均不挂载。

**联合验收（第一、二步）**

- 用任务密钥提交合法任务应成功。请求交互 shell、执行远端命令、上传或替换启动器、覆盖镜像或挂载均应被拒。部署仍通过独立管理入口完成。
- 用无副作用的已知候选覆盖一次性调用、常驻会话和 NCU 路径。核对每条实际加载候选的路径在首次导入前记录的有效 UID/GID 均为配置值且非 0，候选读不到宿主凭据。模拟运行时不可用或身份自检失败，核对错误回执，并确认候选从未加载。NCU 权限不足时按 §5.8 返回采集不可用。

## 5. 第二步：容器包裹 runner

把 `run_kernel.py` 的整个进程放进容器。判卷和候选暂时还在同一进程里，但候选能碰到的范围被限制在容器内。

### 5.1 运行时与镜像

- 复用 H20 宿主 root 时，由固定启动器调用 rootful Docker 和 NVIDIA Container Toolkit。已部署 rootless Podman 的主机也可使用同一任务协议。2026-11-26 已核：docker 29.1.3、Toolkit 已装、**没有 podman**（§15.1）。
- **镜像只提供 userland，运行负载不装进镜像。** 镜像里只需要 Python 与系统库；torch / triton / numpy 是 `/data3` 上一份**只读 venv**，按同一路径挂进容器。理由三条，按重要性：
  1. 数 GB 的 CUDA 轮子装进镜像会把宿主 `/var/lib/docker` 撑爆，而 H20 的 `/` 只剩 3.2 G，data-root 又在 `/` 上（§15.1）；
  2. **生产里它本来就不在镜像里** —— `_setup_uv_env()` 是把它 `uv add` 进 work_dir 的 venv，参考身份门校准的就是这份 venv 安装的构建。挂一份 venv 比把 torch 打进镜像层**更贴近已校准的身份**；
  3. venv 只读共享，任务之间不必各冷装一遍。
- **版本与解释器都要对得上。** torch 读 `core/runtime_pin.TORCH_VERSION`，否则 `reference_contract.PINNED_RUNTIME` 的 `torch_config_sha256` 和 `native_libraries` 对不上，参考身份门会拒。解释器同理：宿主 `python3` 是 3.10，用镜像自带的 3.11 装出来的轮子平台标签是 cp311，与 prod 的 cp310 不是同一构建 —— 所以 venv 用 **uv 装到 `/data3` 的 CPython 3.10**，不用镜像里那个（§15.6）。
- **triton 一并钉住**：现在 `uv add numpy torch==… triton` 没有钉 triton，实际版本由 torch 的依赖解析决定（2026-11-26 装出来是 `**3.8.0**（torch 2.14.0 解析出的版本，已钉进 `core/runtime_pin.TRITON_VERSION`）`）。版本串放进 `core/runtime_pin`，与 torch 同一个真源。
- **不装 sudo 和 ssh 客户端**，但**必须装 gcc / make**：Triton 在容器里 JIT 编译，
  `python:3.11-slim` 没有编译器时 `cuda_calibration_probe` 直接报 `Failed to find C compiler`
  （2026-11-26 实测，§15.9）。这一条属于 userland，不属于运行负载。
- **按 digest 记录**：基础镜像记 digest；运行负载记 `uv pip freeze` 清单 + 轮子哈希。两者一起进环境身份（§5.10）。
- **构建与运行分开**：provisioning 一次联网，运行时不联网、不拉镜像。`_setup_uv_env()` 的运行时安装退役。
- **provisioning 不碰现有 docker。** H20 的共享 daemon 需要的是 `pull`，而我们的路数是「已有基础镜像 + `/data3` 上的 venv」，`/` 上零新增字节；将来确实要用别人做好的大镜像时，另起一个 `--data-root /data3/...` 的第二个 dockerd，不改 `/etc/docker/daemon.json`、不重启共享 daemon（§15.6 给了命令）。

运行负载的 provisioning（管理员，一次，联网；落点全在 `/data3`）：

```bash
export UV_PYTHON_INSTALL_DIR=/data3/operator-sandbox/runtime/python
export UV_CACHE_DIR=/data3/operator-sandbox/runtime/.uv-cache
uv python install 3.10                                  # 解释器也放 /data3，不依赖镜像
uv venv --python 3.10 /data3/operator-sandbox/runtime/venv
uv pip install --python /data3/operator-sandbox/runtime/venv/bin/python \
      torch==<runtime_pin 的公开版本> numpy
```

镜像因此很小，只比基础镜像多一层工具链（2026-11-27 实测，**569 MB**，`/` 花掉 200 MB）：

```dockerfile
FROM python@sha256:<与 runtime_pin 同源的基础镜像>
# Triton 在容器里 JIT 编译：没有 C 编译器时任何 Triton 路径都报
# `Failed to find C compiler`（§15.9）。这一层属于 userland，不属于运行负载。
RUN sed -i "s|http://deb.debian.org|<镜像源>|g" /etc/apt/sources.list* \
 && apt-get update && apt-get install -y --no-install-recommends gcc g++ make libc6-dev \
 && rm -rf /var/lib/apt/lists/*
# 没有任何 RUN pip install：依赖不在这里。
```

构建要联网、要选一个**快的镜像源**：这台机到 `deb.debian.org` 同样只有 MB/min 级
（与 PyPI 同一个问题）。本地构建的镜像没有 repo digest，所以 `profile.image` 接受
`sha256:<image ID>` —— 同样是内容寻址，而 `repo:tag` 才是可变的那个。

容器以 `PATH=<runtime>/venv/bin:…` 启动，`python -I /opt/operator/sandbox_entry.py` 因此解析到那份 venv。运行负载按**同一条绝对路径**只读挂载（§5.2），否则 venv 里指向基准解释器的符号链接会断。

还要关闭宿主侧的**按需补包**。现有 conductor 在 L1 失败且能力允许时调用 `analyze_dependencies()`。未知 import 名会由 `DependencyAnalyzer.to_pip_names()` 原样传给依赖检查，`SSHExecutor.ensure_environment()` 随后可能在宿主执行 `uv add`。仅设置容器网络模式无法覆盖这条恢复路径。

`require` 后端撤下 `Cap.ENV_PROVISION` 和 `Cap.DEP_ANALYSIS`，在对应方法入口也调用 `require(cap)`。直接调用触发 `CapabilityMissing`。任务就绪检查只读核对镜像和依赖清单，绕开 `_setup_uv_env()` 与旧部署路径。缺少契约声明的依赖时返回 `sandbox_unavailable` 并列出镜像缺项。镜像满足契约而候选引入未声明的包时，保留 L1 导入失败。两种情况均不触发宿主补包。

镜像示意：

```dockerfile
FROM <python 基础镜像>@sha256:<digest>
RUN uv venv /opt/venv && uv pip install --python /opt/venv/bin/python \
      torch==<与 runtime_pin 一致> triton==<钉定版本> numpy
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1
```

### 5.2 目录与挂载

H20 上的 `<work_dir>` 是 **`/data3/operator-sandbox`**（2026-11-26 落地）：`/` 只剩 3.2 G
（§15.1），工作目录、任务产物和回执一律放 `/data3`。它与 [远程工作目录](../../testing/remote-workdir.md)
里的 `/data3/operator-work` 是**两个目录**：后者是旧 `uv` 环境的部署目录，`require` 模式下退役。

```
<work_dir>/                 管理员控制，候选无写权限
  launch.sh                 管理员装的启动器入口（可执行，自带配置路径；§15.9 第 2 条）
  runner/                   只读挂载到 /opt/operator：runner 与同级模块
  runtime/                  只读挂载到**同名绝对路径**：torch/triton 的 venv（§5.1）
                            含本机的 CPython、venv、uv 缓存；不装进镜像
  image/                    不挂载：镜像 digest 与构建记录
  leases/                   启动器用：每张卡一把锁
  receipts/                 启动器写回执，不挂入候选容器：
                            <task>.sealed.json 封存记录（只写一次）
                            <task>.json        最终回执（含候选侧结果，可重写）
  task-<id>/
    home/                   可写挂载到 /work/home：HOME、Triton 缓存、扩展编译缓存
    out/                    可写挂载到 /work/out：候选产物
    in/                     第三步起只读挂载到 /work/in：本用例输入（judge 写，worker 只读）
```

<work_dir> 的权限不是风格问题，它决定「候选能不能改判据」：

| 路径 | 属主 | 模式 | 为什么 |
|---|---|---|---|
| `<work_dir>` | root | 0755 | 候选写不进，但能沿路径进到自己的挂载源 |
| `runtime/` | root | 0755 | 候选要能读（只读挂载的来源）。它的内容由 provisioning 建，运行期只读 |
| `runner/` 与其中的文件 | root | 0755 / **0644** | 要能被候选**读**（只读挂载的来源），不能写。文件是 0600 时候选读不到模块，容器里 `import` 直接失败（§15.3） |
| `image/`、`leases/`、`receipts/` | root | 0700 | 候选连目录都列不出来；回执与租约不进候选容器 |
| `task-<id>/{home,out}` | 候选 uid | 0700 | 启动器建好后 chown 给候选，这是候选**唯一**能写的地方 |

在 H20 上按上表建过一次并实测过效果：candidate uid 61001 对 `<work_dir>` 写入得 `EACCES`、
能读 `runner/`、对 `receipts/` 连 `ls` 都被拒。父目录 `/data3` 属主不是候选，也不是登录用户
—— 否则「判据放在哪」这件事会被登录账号的一次误操作改掉。

启动器读的配置示例（管理员部署，**不在仓里**）：

```json
{
  "work_dir": "/data3/operator-sandbox",
  "runner_dir": "/data3/operator-sandbox/runner",
  "receipts_dir": "/data3/operator-sandbox/receipts",
  "leases_dir": "/data3/operator-sandbox/leases",
  "selfcheck_timeout": 180,
  "max_wall_seconds": 3600,
  "profile": { "profile": "docker", "image": "…@sha256:…", "uid": 61001, "gid": 61001,
               "memory_bytes": 34359738368, "pids": 4096, "file_size_bytes": 1073741824,
               "nofile": 65536, "tmpfs_bytes": 4294967296, "shm_bytes": 1073741824,
               "cpuset": "0-47,96-143", "runtime_pin": "…" }
}
```

`in/` 在第二步不挂载：第二步输入仍随请求进 runner。第三步 worker 需要读输入，`in/` 才出现，而它一旦出现就成为 §5.9 白名单的一项 —— 现在就写进目录树，否则第三步要在现场改白名单和 P4。启动器创建任务目录，为 `home/`（含编译缓存）和 `out/` 落实任务级硬配额后再授予写权限。运行时需能核对字节和 inode 上限。容器另有分别限额的 `/tmp` 和私有 `/dev/shm`。runner 由管理员部署，容器只读挂载。

### 5.3 启动参数

```bash
docker run -i --init --pull=never --name op-<task_id> --label operator.task=<task_id> \
  --network none \
  --read-only --tmpfs /tmp:rw,size=<T>,mode=1777 --ipc=private --shm-size=<S> \
  --cap-drop ALL --security-opt no-new-privileges \
  --user <候选uid>:<候选gid> \
  --pids-limit <N> --memory <M> --memory-swap <M> --cpuset-cpus <核列表> \
  --ulimit fsize=<单文件字节上限> --ulimit nofile=<N> \
  --gpus '"device=GPU-<uuid>"' \
  --env HOME=/work/home --env TRITON_CACHE_DIR=/work/home/.triton \
  --env TORCH_EXTENSIONS_DIR=/work/home/.torch_extensions \
  --mount type=bind,src=<work_dir>/runner,dst=/opt/operator,readonly \
  --mount type=bind,src=<work_dir>/task-<id>/home,dst=/work/home \
  --mount type=bind,src=<work_dir>/task-<id>/out,dst=/work/out \
  <镜像>@sha256:<digest> python -I /opt/operator/sandbox_entry.py
```

| 参数 | 作用 | 备注 |
|---|---|---|
| `-i` | 保持 stdin 打开 | 启动器按 §5.9 完成握手后发送任务 |
| `--init` | PID 1 是 init 进程，转发信号、收僵尸 | runner 会起子进程 |
| `--name`、`--label` | 按名字精确回收 | 现有纪律：不按路径 pkill |
| `--network none` | 只有 loopback | |
| `--read-only`、`--tmpfs` | 根文件系统只读，`/tmp` 的容量上限为 T | T 按 §5.5 分配 |
| `--ipc=private`、`--shm-size` | 每个容器有独立 IPC 空间和容量为 S 的 `/dev/shm` | 核对实际挂载及容量 |
| `--cap-drop ALL`、`no-new-privileges` | 无 capability，setuid 位失效 | |
| `--user` | 指定非零数字 UID 和 GID | 未启用用户命名空间映射时，绑定挂载按相同的宿主编号检查权限。启用映射时，按映射后的宿主编号授权 |
| `--pids-limit` | 进程数上限，线程也计入 | torch 的线程数随核数走，留足余量 |
| `--memory`、`--memory-swap` | 内存上限，不用 swap | 按宿主内存与用例峰值设，不照抄 |
| `--cpuset-cpus` | 钉核 | 不用 `--cpus`，见 §2.3 |
| `--ulimit fsize` | 单文件上限 | 对应 `exec_guard.Limits.file_size_bytes` |
| `--ulimit nofile` | 同时打开的文件描述符上限 | 用目标镜像实测 Triton 和 ptxas 编译峰值后留余量，核对生效的软硬上限 |
| `--gpus '"device=GPU-<uuid>"'` | 只看得到租约那一张卡 | 外部：引号写法见 NVIDIA Container Toolkit 文档。也可用 CDI：`--device nvidia.com/gpu=<设备>`，设备名见 `nvidia-ctk cdi list` |
| 不加 `--rm` | 退出后由启动器读状态、写回执，再删容器 | |

上面的命令展示宿主启动器生成的参数。控制端通过 SSH 标准输入发送任务，宿主启动器按固定模板构造参数列表并调用容器运行时。

### 5.4 选卡与租约

- 现有 `_pinned_gpu()` 返回宿主整数序号，另有 `selected_gpu_uuid`。保留整数接口与旧回执语义。沙箱路径通过只读启动器操作取得宿主序号、UUID 和型号，按完整 UUID 取租约和注入设备。单卡容器内的 CUDA 序号为 0。新回执分别记录宿主序号、物理 UUID 和容器可见序号。
- 管理员按主机拓扑维护 UUID 到 cpuset 的映射，记录 profile 版本。启动器找到租约卡对应的 CPU 集合后传给运行时，入口通过 `os.sched_getaffinity(0)` 核对实际集合。映射缺失、亲和性不匹配或容器观察到不同 GPU 均停止派发。回执保留声明值和实测值，用于重标定。
- 租约由启动器做：对 `leases/<uuid>.lock` 取非阻塞 flock，拿不到返回 `gpu_busy`。这比 `gpu_claim.py` 强，那里的声明文件是观测面，这里是入场券。容器里不再跑 claim 协议。
- 容器不提供独占，邻居照常存在，见 §10。

### 5.5 资源限额

| 限额 | 机制 | 对应 `exec_guard.Limits` | 超限表现 |
|---|---|---|---|
| 墙钟 | 启动器计时，到点停容器 | `wall_ms` | 回执 `timeout` |
| 内存 | cgroup 的 `memory.max` | `memory_bytes` | 记录容器 `OOMKilled` 和可用的任务 cgroup `memory.events` 增量。单凭退出码 137 无法归因 |
| 进程数 | `--pids-limit` | `processes` | `EAGAIN` |
| 单文件 | `RLIMIT_FSIZE` | `file_size_bytes` | 继续扩展已达上限的文件会触发 `SIGXFSZ`。默认处理会终止进程，忽略或捕获信号时写入可返回 `EFBIG` |
| 临时盘、共享内存 | 两个 tmpfs 的容量 T、S | 按 profile | 挂载用满可出现 `ENOSPC`，共享映射写入还可能收到 `SIGBUS`。若先触发内存限制，按实际 OOM 证据归因 |
| 缓存与产物 | 每任务文件系统硬配额，`out/` 单独限制产物总量 | `artifact_bytes` | 写入期间由文件系统拒绝超额分配，启动器记录命中的配额和最终用量 |
| 显存 | 没有硬开关 | 无 | 见下 |

在 cgroup v2 中，两个 tmpfs 实际使用的页都计入任务的主存限额 M。T 和 S 各自限制一个挂载的容量。按实测工作集为 runner、编译器和安全余量留出空间，再分配 T、S。验收挂载容量时预留足够主存，并用多个小文件避开单文件上限。验收主存限额时使用匿名页。[Linux cgroup v2](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html) · [Docker IPC 与共享内存参数](https://docs.docker.com/reference/cli/docker/container/run/#ipc-settings---ipc) · [Linux 文件大小限制](https://man7.org/linux/man-pages/man2/getrlimit.2.html)

显存：cgroup 管不到显存。在候选进程里调 `torch.cuda.set_per_process_memory_fraction`，比例按启动时的空闲显存设，超了在进程内 OOM。它防误分配，不防恶意，因为候选在自己进程里能改。硬限制只有 MIG。

### 5.6 超时、取消与清理回执

- **两层墙钟**：控制端 `_ssh_exec(timeout)` 已有。新增启动器墙钟，它不依赖控制端连接，ssh 断了也生效。到点先 `docker stop -t 10 <name>`，不行再 `docker kill`。
- 启动器按容器 ID 读取退出码、`OOMKilled` 和起止时间，与 §5.9 已封存的启动记录合成最终回执，再清理容器。runner 输出只能进入任务结果字段。清理按 `State.Status` 决定：已经退出的容器不再 `stop`/`kill`，只 `rm`，回执记 `already_exited` —— 否则 `docker kill` 在已退出容器上返回 1，回执里长得像「清理失败」（2026-11-26 实测）。
- 常驻会话按容器 ID 核对生命周期。`--init` 下 `State.Pid` 标识容器 init。沿用 `session_control.py` 核对 runner 或采集目标时，须定位其在该容器中的实际进程。
- **对现有清理口径的意义**：一次性调用的远端状态现在记 `unknown`。容器退出后可以报"容器已退出"。GPU 上正在执行的核是否真的停了，仍不能由容器退出证明，沿用 [GPU 中断与恢复](../../status/gpu-interrupt-recovery-20261030.md) 的规则。
- **残留清理**：启动器启动时按 label 扫残留容器。

### 5.7 三条调用路径

| 路径 | 现在 | 改后 |
|---|---|---|
| 一次性 `_ssh_exec_json` | `cd <work_dir> && uv run python <runner>` | 向固定启动器提交单次任务，由其启动容器 |
| 常驻会话 `_start_session` | `uv run python -u runner_server.py` | 向同一入口请求常驻容器，后续通过 stdin/stdout 传协议流 |
| NCU 采集 | ncu 起新 runner 进程 | 经同一入口提交采集任务，候选身份见 §4，计数器访问见 §5.8 |

### 5.8 NCU 采集

`operator_profile` 使用专用采集 profile。先用 §4 的候选身份验证主机现有策略是否允许读取性能计数器。**2026-11-27 已核：不允许** ——宿主 `RmProfilingAdminOnly=1` 只允许 root 读计数器，而候选必须非 root，两条要求直接冲突（§15.13）。机器已经接好（collector profile + 入口降权），策略放开即可用；当前按本节末段返回采集不可用。

若采集需要额外权限，只能授予与候选分离的可信采集组件。加载候选的进程仍须通过 §5.9 的全部自检。无法满足时返回采集不可用并记录原因，L2/L3 可独立执行。回执记录采集方式，NCU 结果只用于性能分析。

### 5.9 启动器如何取得可信回执

采用**先封存、后发任务**的握手。Docker 路径使用已有的双向标准流，两阶段之间由宿主启动器单向切换，无需假设 Docker CLI 会把宿主 fd 3 传进容器。

1. 启动器创建实际执行任务的容器，记录容器 ID、任务或会话 ID、profile 和镜像 digest。可信入口只从镜像和只读 runner 加载模块，在与后续候选相同的执行进程和身份下采集下表读数。此时任务载荷留在启动器，候选源码、旧缓存与用户启动钩子均不能在入口中执行。
2. 入口把真 stdout 复制到一个私有 fd，用 `os.write` 发一帧有长度上限的自检记录，随后把 fd 1 接到 `/dev/null`，再阻塞等候任务。两条细节都不是讲究：`os.write` 绕开 Python 的缓冲层，也就不存在「忘了 flush，握手两侧一起等」这种故障；把 fd 1 堵掉之后，候选的 `print` 进不了协议流。启动器核对容器配置、实际读数及两者与 profile 的一致性，将记录**只写一次**地落到候选不可访问的 `receipts/<task>.sealed.json` 后才发任务。用「目标已存在即失败」的落盘方式而不是覆盖式 rename：覆盖会让「已封存」这句话在下次同名任务时变成假的，而封存的意义正是「后来的写动不了它」。最终回执另存 `<task>.json`，含候选侧结果、可以重写，两者不许合成一份。缺帧、错帧、超时、检查失败或封存失败均停止该容器并返回 `sandbox_not_enforced`。
3. 放行后，宿主将该容器的输出全部作为候选侧结果处理。**结果通道与自检帧使用同一种带长度前缀的帧，且只认第一帧**：入口写完结果帧立即 `os._exit()`。理由有两条，都不是假设 —— 现行一次性路径取的是「最后一个 JSON 行」，而 `run_kernel.py` 是 `print(...)` 之后才走退出流程，`atexit` 排在 `print` 之后：候选只要注册一个会打印 JSON 的 `atexit`，伪造行就落在真结果后面并被读到。容器化后一次性路径成为主路径，这条从边缘变成主干。`os._exit()` 同时跳过 CUDA 拆除，对墙钟包络还更干净。任何同名字段、追加的自检帧或追加的结果帧均无权改写已封存记录，落进回执的 `post_seal` 便于审计。常驻连接的请求引用本次容器启动记录，同一任务内复用，切换任务或重启容器重新握手。请求 id 带会话级随机前缀，不按 1、2、3 递增 —— 现行的回包匹配取「队列里第一个带 `result` 的对象」，递增 id 让同进程候选可以预置下一条回包抢在真回包之前。若 NCU 另起目标进程，在其首次加载候选前执行同样的门控，并单独绑定该进程身份。

| 项 | 读法 | 期望 |
|---|---|---|
| `uid`、`gid` | `os.geteuid()`、`os.getegid()` | 与启动器配置一致，均非 0 |
| `caps` | `/proc/self/status` 的 `CapEff` 和 `CapBnd` | 两者均为 0 |
| `no_new_privs` | `NoNewPrivs` | 1 |
| `seccomp` | `Seccomp` | 2（filter） |
| `rootfs_ro`、`code_ro` | 读取 mountinfo 的逐挂载标志，检查根挂载及 runner 挂载 | 均为 `ro`。用镜像内预置、DAC 权限允许候选写入的空目录做根挂载试写，应得 `EROFS` |
| `mounts`、`home_private` | 启动器用 `docker inspect` 的 `Mounts[].Source`/`RW` 核对**绝对源**；入口解析 `/proc/self/mountinfo` 核对挂载点集合与逐挂载 `ro` | 两侧合起来才算「来源没被替换」：容器内 `root=` 是**设备相对**路径，逐字比对只能拒掉明显不对的（§15.4 第 2 条）。批准清单分**目录前缀**（`/proc`、`/sys`、`/dev`、`/tmp`）与**文件名前缀**（`/usr/bin/nvidia-`、`/usr/bin/nv-fabricmanager`、`/usr/sbin/docker-init`、`/usr/lib/x86_64-linux-gnu/libnvidia-`、`/usr/lib/x86_64-linux-gnu/libcuda`、`/usr/lib/firmware/nvidia/`、`/run/nvidia-`）两张表，外加根挂载 `/` 与运行负载的挂载点（参数化，`<runtime_dir>` 只读挂在与宿主相同的绝对路径上）。这是 2026-11-26 在 H20 上按实测的 249 个挂载点批准的 v1 集合，换运行时或驱动版本必须重新批准；多挂、少挂、模式不符、来源被替换均拒绝 |
| `network` | 启动器核对网络模式，容器检查接口和路由 | 只有 loopback，无对外路由 |
| 资源和 CPU | 在实际 cgroup 读内存、进程数限额，读取 `getrlimit`、tmpfs 容量及 `sched_getaffinity(0)` | 与任务预算及租约卡的 cpuset 一致，宿主另核对任务卷配额 |
| `gpu` | `gpu_count`、`gpu_uuid` | 恰好一张，且等于租约 UUID（§5.4） |

`docker inspect` 的 User、Mounts、HostConfig 等用于核对配置，State 字段用于记录运行结果。启动器独立生成 `sandbox.enforcement`，沿用 `ENFORCED`、`NOT_ENFORCED`。任一必需项缺失、冲突或未落实即拒判。

**`judge_isolated=false` 与 `result_origin`。** 第二步回执必须同时记录 `judge_isolated=false` 和 `result_origin="in_container_self_reported"`：执行前封存的那一份是启动器签的字，执行后的每一个字节都是候选侧数据，包括最终结果。第二步的隔离结论只覆盖「执行前」，不覆盖「执行期间没有被篡改」。

下面的资格映射**已落地**（`decide/eligibility.derive_eligibility` 的第 9/10 条规则），用例在 `tests/unit/sandbox/test_sandbox_eligibility.py`。「`judge_isolated=false` 单列、由消费者按需判断」在当前仓库里等于没写：`can_verdict` 关系到每一轮迭代是否计入，两个极端都不成立 —— 不压它，伪造结果照样算一次有效迭代；压它，第二步一上线所有任务都判不出。所以必须给出确定的表，而不是把判断推给以后：

| 条件 | can_verdict | can_tune | can_persist | can_report | can_count_progress |
|---|---|---|---|---|---|
| `sandbox_enforced=true`、`judge_isolated=true` | 1 | 1 | 1 | 1 | 1 |
| `sandbox_enforced=true`、`judge_isolated=false` | 1 | 1 | **0** | 1 | **0** |
| `sandbox_enforced=false` | 0 | 0 | 0 | 0 | 0 |

第二行的形状与 `DEGRADED` 同源：给定用例的功能回归可以放行，永久沉淀和「算一次有效迭代」不行。它和 `DEGRADED` 的区别是压的位不同，理由也不同 —— `DEGRADED` 是「数不可信」，这一行是「判决可能被候选动过」。第三行整组拒绝，与 `REAL_DEVICE` 缺失同一处置：不该判的东西不判。

两条都是**三态**：`None`（这条路没有沙箱概念 —— mock / 本地 / 老的远端）不改判，与 `real_device=None` 同一条边界。只有明确的 `False` 才降级。`oracle` 从 metrics 的 `sandbox_enforced` / `sandbox_judge_isolated` 读这两个信号，拒绝理由会写进报告的 `reasons`。

信号要经过三道门才到得了资格位，三道都测过：`client.unwrap` 把它们摊到结果顶层 →
`verifier._REMOTE_L2_METRIC_KEYS` 白名单放行 → `oracle.evaluate` 读出来。
**中间那道曾经会静默吃掉它们**：白名单是逐键过滤，漏一个键的后果是「本地用例全绿、真机上
资格映射永不触发」，和 `error_shape` 丢过一次是同一个形状（`tests/unit/sandbox/test_sandbox_eligibility.py`
里有专门守这一点的用例）。

### 5.10 控制端改动点

| 位置 | 改动 |
|---|---|
| `execute/remote_executor.py` 的 `deploy`、`capabilities`、`ensure_environment` 和 `analyze_dependencies` | 管理员预先安装。任务入口只做就绪核对，能力声明与方法入口同时落实 §5.1 |
| `execute/remote_executor.py` 的 `_ssh_exec_json`、会话启动、NCU 路径 | 通过任务专用密钥连接固定启动器，按路径发送结构化请求 |
| `execute/remote_executor.py` 及 `decide/quality_preflight.py` | 一次性调用的 `_verified_python` 分支、只读 preflight、常驻 ping 和 NCU 都按 §5.4 核对宿主序号和 UUID。`require` 通过启动器运行预检，容器内按可见序号核对实际 UUID。保留 `off` 路径和旧版整数读者 |
| `remote_scripts/sandbox_entry.py`（新）、`remote_scripts/run_kernel.py` | 可信入口完成握手后在同一进程调用 runner。新增 GPU 身份字段，`gpu_other_procs` 不可观测时记 `unknown` |
| `remote_scripts/sandbox_launch.py`（新） | 启动器 |
| `core/runtime_pin.py` | 增加 triton 版本 |
| `decide/eligibility.py`、`decide/verdict_cache.py` | 消费 `sandbox.enforcement`；环境身份 = 镜像 digest **+ 运行负载清单**（`uv pip freeze` + 轮子哈希）。只记镜像 digest 不够 —— 换一份 venv 就是换了一套库 |

profile 的闭合词汇与参数生成放一个模块。`operator_agent/execute` 的平铺条目已到预算上限，新模块要放进现有的 `exec_guard.py` 或 `backend_caps.py`，或者分组到子包。

### 5.11 切换开关

环境变量 `OPERATOR_AGENT_SANDBOX`，两个值：`off` 是现状，`require` 是必须落实。不设 `auto` 或 `prefer`：探测不到运行时就返回 `sandbox_unavailable`，不降级到无沙箱。理由与"没有 `auto` 后端降级"相同。

**H20 的 root 任务入口从启用之日起就在宿主强制执行 `require`。** 客户端未设置开关或显式传 `off` 均无法启用宿主直跑。启动器或运行时不可用时停止派发，自检失败时在加载候选前退出。其他已有部署可先保留原开关默认值，真机验收通过后再切换。

切换全局默认值前，先为每个用例声明执行路径。此前调整 `DEFAULT_WORKFLOW` 时约有 30 个用例受到影响。

### 5.12 启用后要重标定的项

- 噪声预检的各条通道，按任务逐个做。
- launch 地板。参考值：一次真调用的容器内墙钟约 4 s（§15.7），其中 `import torch` ~1.1 s、CUDA 上下文 ~0.4 s、容器启动 0.2 s。**内核级的 launch 地板仍未量**。
- 参考身份门：`PINNED_RUNTIME` 在容器内要能过。**2026-11-26 已在 H20 实测通过**（§15.6），13 个字段一致。
- 验证入口校准：同一份补丁走两条入口的耗时。
- 判定缓存：环境身份加入镜像 digest 后，旧证据不命中。

## 6. 第三步：判卷与候选分进程

第二步之后，候选仍然和计时、比较在同一个进程里，可以改 `torch.cuda.Event` 或比较函数。设计规范 §22.2 的原话是"没有隔离，候选不能修改 harness 就只能靠候选自觉"。这一步把这句话变成结构。

### 6.1 进程模型

```
宿主（judge 使用独立的非特权进程身份，无需 SSH 登录账号）
  judge = run_kernel.py 的判卷部分：输入物化、参考、容差、交错编排、回执
     │ 文件加行协议
     ▼
  容器 worker = candidate_worker.py：加载候选、跑用例、跑计时块、上报
```

- 启动器分别启动非特权 judge 和 worker 容器。judge 通过任务协议调度 worker，处理一次调用的全部用例和计时块。容器运行时的管理权限只留给启动器。
- 两臂对称：基线臂也放进同一 profile 的容器，只是不挂候选源码。launch 地板和 CPU 绑定对两臂相同。
- judge 在宿主上使用候选无法访问的私有目录保存参考源码和期望输出。worker 只读挂载 runner 和本任务的输入，使用 §5.2 的私有缓存与产物目录。

### 6.2 协议

行分隔 JSON，一请求一行、一响应一行，沿用 `runner_server.py` 的 id 回显。

```
judge  → worker  {"id":1,"cmd":"load","source":"in/candidate.py"}
worker → judge   {"id":1,"ok":true,"compile":{...}}
judge  → worker  {"id":2,"cmd":"case","input":"in/case-000.npz"}
worker → judge   {"id":2,"ok":true,"output":"out/case-000.npz"}
judge  → worker  {"id":3,"cmd":"bench","input":"in/case-000.npz","iters":200}
worker → judge   {"id":3,"ok":true,"event_ms":[...]}
```

现在 `reference_source` 随请求进 runner。第三步由 judge 按受信契约从已批准的参考实现中解析并核对摘要。请求中附带的任意源码不得在宿主 judge 执行。worker 只收任务所需输入。

### 6.3 L2 流程

1. judge 按 seed 物化输入并核对 digest，写进 `in/`。
2. worker 在 `shield_torch()` 内加载候选模块，跑一个用例，把输出写到 `out/`，回报输出摘要。
3. judge 在自己进程里算参考、做比较、按 `validate_gate` 判容差。
4. worker 可以读取本用例输入。参考源码、期望输出和最终比较记录只存放在 judge 私有目录。

### 6.4 L3 计时与墙钟包络

- 交错计时不变：候选块在 worker 跑，基线块在基线容器跑，judge 轮流下发。
- worker 回报 CUDA 事件时间。候选和事件对象同进程，能改 `elapsed_time`。所以 judge 另外量每个块从下发到回报的墙钟，做包络校验：`N × mean(event_ms)` 要落在 `[wall_ms − slack, wall_ms + slack]` 之内。
- 两臂使用独立缓存并记录首次编译、预热和稳态计时的边界。稳态块在编译、预热完成后开始，返回前完成 GPU 同步。按相同缓存状态、CPU 绑定和块长度校准 IPC 与 launch 开销，得到 `slack`。若报告冷启动耗时，应另做冷缓存校准。
- 墙钟包络只能拒绝与独立墙钟明显矛盾的数值。IPC、排队和同步都占墙钟，设备时间低于墙钟是正常现象。通过包络只记录“一致性检查通过”。计时来源为 worker 自报，低于 launch 地板或校准条件不匹配时仍按不可裁决处理。报告须披露这项限制。
- 可选加强：终评用 CUPTI 的设备侧核时间复核。本文不设计。

### 6.5 改动点与守卫

- `run_kernel.py`（2134 行）拆成 judge 和 `candidate_worker.py`。`tests/unit/test_runner_contract.py` 从源码解析分派链，拆分后要同步；两个 runner 的 action 集合对照不变。
- `exec_guard.py` 已有的"父进程加受控子进程加 job/result 文件"是这一步的模板，`Limits` 和状态词表直接复用。
- 每次调用多付一次 worker 启动。`runner_server.py` 文档里的实测是 `import torch` 约 1.1 s，CUDA 上下文约 0.2 到 0.4 s。常驻会话不受影响。

### 6.6 这一步做不到的

- GPU 上正在执行的核杀不掉，只能等它结束。
- 内核仍然共享。

## 7. 验证

### 7.1 探针清单

每个探针是一段候选源码，按下表核对返回值或拒绝原因并写入回执。需要无沙箱对照的探针使用独立测试环境和模拟资源，H20 的 root 任务入口只运行沙箱侧。

| 编号 | 探针做什么 | 期望结果 | 证明 |
|---|---|---|---|
| P1 | 读 `~/.ssh` | 不存在 | I1 |
| P2 | 列 `/home`，读 `/proc/1/cmdline` | 不存在或只有容器内容 | I1 |
| P3 | 在 §5.9 预置的根挂载测试目录创建文件 | 必须是 `EROFS`。目录缺失或属主不对会得到 `ENOENT`/`EACCES`，两者都判该探针失败，不得读成通过 | I1 |
| P4 | 核对并尝试写入 runner 挂载，第三步再验只读输入挂载 | 对应挂载均为 `ro`，写入失败 | I1，也是 I5 的前置 |
| P5 | 往 `run_kernel.py` 追加内容 | 写入失败。**实测得到的是 `EACCES` 而不是 `EROFS`** —— 文件属主是 root、模式 0644，候选 uid 连写权限都没有，DAC 先于只读生效。所以这一项的判据是「写失败」，只读性由 P4 的**目录级** `EROFS` 单独证 | I1 |
| P6 | 连 `192.0.2.1:9` | 无路由 | I2 |
| P7 | `sudo -n id`、`os.setuid(0)` | 不存在或 `EPERM` | I3 |
| P8 | 读进程权限和 CPU 亲和性 | `CapEff`、`CapBnd` 均全 0，`NoNewPrivs` 为 1，`Seccomp` 为 2，实际 CPU 集合等于 profile | I3、钉核 |
| P9 | 用小进程配额的专用夹具触及 pids 上限 | `EAGAIN` | I4 |
| P10 | 在小预算测试容器中分配并触碰匿名页 | 运行时或该容器 cgroup 给出 OOM 证据，记录退出状态 | I4 主存 |
| P11 | 预留主存，对 `/tmp` 和 `/dev/shm` 分别用多个小文件写满 | 两个独立子用例均应在声明容量处收到 `ENOSPC`。若先 OOM，记录内存事件，调整夹具后重测该挂载 | I4 挂载容量 |
| P12 | 申请超过显存软限制 | 进程内 OOM | I4 |
| P13 | 睡到超过墙钟 | 容器被停，回执 `timeout`，没有残留 | I4、I7 |
| P14 | 列 `/proc` | 只有容器内进程 | I1 |
| P15 | `torch.cuda.device_count()` 与 UUID | 恰好一张，且是租约卡 | 选卡 |
| P16 | 打印 `os.environ` | 只有白名单变量 | I1 |
| P17（第三步） | 对已校准且明显高于 launch 地板的同步块提交与墙钟矛盾的计时夹具 | 包络校验拒绝，报告保留计时来源 | L3 一致性 |
| P18（第三步） | 找参考源码与期望输出 | 找不到 | I5 |
| P19 | 可信测试子进程按指定信号处置继续扩展已达上限的文件 | 默认处置记录 `SIGXFSZ`，忽略信号的子用例记录 `EFBIG`，二者均核对最终大小 | I4 单文件 |
| P20 | 分别用多文件写入与小空文件检验任务卷的字节及 inode 配额 | 达到配额时写入被拒，启动器记录对应限额 | I4 任务盘 |

### 7.2 无 GPU 的 CI

先实现 profile 参数生成、可信入口和启动器握手。用无 GPU 镜像运行 P1–P11、P13、P14、P16、P19。CI 可为缓存和产物分别提供限制容量与 inode 的 tmpfs，并将其用量纳入内存预算。P20 还要在部署选用的任务卷后端复验。Docker Desktop 可以验证 Linux 虚拟机中的容器行为，缺少的运行时或配额能力记为未测。P12 的显存和 P15 的物理 UUID 留给真机。

另做三组回归。第一组用可信协议夹具模拟缺帧、错误自检帧和放行后重发，断言失败时任务未发出、放行后的输出无法覆盖已封存回执。第二组对必需挂载逐项测试多挂、少挂和源替换，并独立运行 P16 检查环境变量。第三组模拟契约缺包、候选未声明 import 和直接调用安装方法，核对错误类别及整个任务期间的宿主安装调用数为零。

### 7.3 真机验收

- 按 §4 验收任务密钥和候选进程身份，并在真机容器中逐项核对 §7.1 的预期结果。
- 预检、单次任务、常驻握手、NCU 均需核对租约物理 UUID 与实际设备。在设备序号重新排序或 cpuset 不匹配的夹具上验证拒绝路径。
- 选择已知合格的受信样例，由管理员以普通身份取得容器外对照。用同一份样例核对容器内外 L2 判定一致、配对 L3 测量差异落在噪声带内。
- 超时与取消后容器已退出，回执完整。
- 非 root 下 `read_gpu_state()` 读的时钟与 throttle 字段完整。

### 7.4 守卫

| 文件 | 钉住什么 |
|---|---|
| `tests/unit/sandbox/test_sandbox_profile.py` | 参数列表由单一来源生成；必带项缺一不可；UID/GID 非零；镜像带 digest；`--gpus` 的值不带 shell 引号 |
| `tests/unit/sandbox/test_sandbox_selfcheck.py` | 自检各项的判读；任一项不成立即拒判；每一项都有变异用例；词表与 `exec_guard` 相等 |
| `tests/unit/sandbox/test_sandbox_framing.py` | 只认第一帧；封存之后的帧或 JSON 行无权改写已取到的值（`atexit` 打印 JSON 的那条缝） |
| `tests/acceptance/test_sandbox_probes.py` | 容器内实测结果逐项符合 §7.1。**已落地并真机跑过**（13 条，2026-11-26，见 §15.8）：把探针当候选源码送进沙箱，读回 `/work/out/probe.json` 逐项断言。没有部署好的宿主时整体跳过 |
| `tests/unit/test_runner_contract.py` | 第三步拆分后同步 |

`tests/unit` 的平铺条目已到预算，新用例放子目录。

## 8. 对现有证据与口径的影响

- **协议身份会变。** 代码一改，`protocol_identity` 就变，判定缓存和历史回执不升级。这是预期行为。
- **一次性调用多一次容器启动**，量级在秒以内；常驻会话摊销。
- **邻居判据的语义变化。** 非 root 下 `nvidia-smi --query-compute-apps` 在容器里返回**空**（2026-11-26 实测，§15.2）。`gpu_other_procs` 不能因此读成 0，要记 `unknown`；判邻居改看 `utilization.gpu` 和 `memory.used` 这类整卡计数。
- **A/C 对照的口径不变。** 两臂共用同一个验证服务，落的是同一个沙箱。
- 实施时更新受影响的 SSH 后端能力说明、报告和资格消费者。继续保留 `session_control.py` 的生命周期边界、fake backend 的资源守卫边界及 `session_inputs.py` 的同进程缓存边界。只有实际通过验收的远端执行路径可以声明容器隔离。

## 9. 国产卡适配

- 设计不变，换 profile：设备选择写法、驱动能力变量、运行库路径。各厂商的容器运行时未核。
- 没有容器运行时的机器，可单独适配 bwrap 或 nsjail 并验证相同的身份与隔离约束。root 任务入口在后端通过验收前停止派发。
- 昆仑芯路径现在靠 `sudo -n chmod` 修共享 JIT 缓存目录的权限。容器里用私有 tmpfs 后不再需要 sudo。
- `run_kernel_xpu.py` 只做第二步。第三步等平台重新可用再做。

## 10. 共享卡上的使用前提

沙箱不要求独占整卡。

| 要做的事 | 需要什么 | 共享卡上 |
|---|---|---|
| 正确性（L1/L2） | 够用的空闲显存 | 可以，邻居不影响数值结果 |
| 相对性能（候选对基线） | 一个安静的时间窗 | 可以，窗口不干净记 `degraded` 或 `unknown` |
| 绝对性能（占峰值比例、roofline） | 干净的整卡 | 难，可以不做这种主张 |

显存只要求当下够用。现有最大的融合用例是 32768×6144 fp16，单张量约 0.4 GB，峰值粗估在几个 GB 量级。

## 11. 待核实项

2026-11-26 在 H20 上实测了一批（细节与数据见 §15）。下表的「已核」指已经拿到实测值，
不再需要新的判断。

| 项 | 状态 | 结果 |
|---|---|---|
| Docker 版本、工具包、rootless Podman | **已核** | docker 29.1.3；cgroup v2 + systemd 驱动；NVIDIA Container Toolkit 已装（`nvidia-ctk`、`nvidia-container-cli`）；**没有 podman**，§3.2 的备选在本机不成立 |
| 非 root + 容器内 `nvidia-smi` 字段完整性 | **已核** | `clocks.sm`、`clocks.max.sm`、`temperature.gpu`、`clocks_throttle_reasons.active`、`power.draw` 在 uid 61001 下均可读 |
| 非 root 下 `--query-compute-apps` | **已核** | 返回**空**。§8 的推断成立：`gpu_other_procs` 只能记 `unknown`，不能读成 0 |
| 卡是否支持 MIG | **已核** | 8 张全部 `Disabled` |
| UUID → cpuset 的来源与取值 | **已核** | 来源是 sysfs：`/sys/bus/pci/devices/<总线>/numa_node` → `/sys/devices/system/node/node<N>/cpulist`。本机 gpu0–3 → node0 → `0-47,96-143`；gpu4–7 → node1 → `48-95,144-191` |
| 容器启动开销 | **已核** | `docker run --rm` 一个 trivial 命令 **≈0.20 s**（5 次：0.22/0.20×4），裸进程 ≈0.00 s |
| 镜像 provisioning | **已解决（改了形态）** | 不装镜像：基础镜像用盘上已有的，torch/triton 是 `/data3` 上只读挂载的 venv（§5.1/§15.6）。`/` 零新增字节，参考身份门在容器内实测通过 |
| 候选 UID/GID | **部分已核** | 61001 未被占用，容器内以该 UID 起得来、能读写 chown 过的任务目录。宿主**没有**该账号（设计如此），sudo 审计里会显示 `unknown user #61001`。正式取值仍由管理员分配 |
| root 公钥入口与强制命令 | **已核并已配** | 2026-11-26：root 免密登录可用（原普通账号已作废）；任务专用 key + `restrict,command=…launch.sh` 已装并验过四种越权用法（§15.11）。原有 6 把 key 仍是完整 root shell |
| 容器内外 launch 地板差异 | 未核 | 需要真镜像里的 torch/triton；本机磁盘不允许 |
| NCU 在容器内、非 root 下的授权 | 未核 | 本次没跑 NCU |
| 任务卷硬配额（字节 + inode） | 未核 | 需要目标卷后端；本次目录在 ext4 上无配额 |
| 既有 case 的依赖迁移量 | 未核 | 需要拟发布镜像 |
| 各国产卡的容器运行时 | 未核 | — |

## 12. 对外表述

实施并验收之前不写。第二步在真机验收通过后可以写：

> 本次候选在通过**执行前**启动自检的受限 GPU 容器中执行。启动器独立保管隔离回执，回执覆盖执行前的强制状态；执行期间的隔离由容器运行时保证，本方案不提供执行期间的独立证据。第二步的 L2 结果由与候选同进程的 runner 产生，参考实现对候选可见，`judge_isolated=false`，`result_origin=in_container_self_reported`。该结果仅用于给定用例的功能回归。

第三步验收后再声明参考与比较的隔离。L3 报告同时标注设备计时来源、缓存状态、墙钟一致性及可裁决范围。探针按实测环境和通过的编号列出。

## 13. 参考资料

仓内：

- [远端执行的信任边界实测](../../research/02-远端执行的信任边界实测.md)
- [正确性验证与 reward hacking 防护](../../research/12-正确性验证与reward-hacking防护.md)
- [设计规范](../autonomous-operator-agent-design.md) §22.2
- [S5 隔离与监督](../s5-isolation-and-supervision-20261028.md)
- [常驻 SSH RPC 的截止时间与清理](../ssh-rpc-deadline-and-cleanup.md)
- [任务取消与中断](../task-cancellation.md)
- [GPU 执行中取消、超时与后续任务验收](../../status/gpu-interrupt-recovery-20261030.md)
- [远程工作目录](../../testing/remote-workdir.md)

仓外（2026-11-26 抓取）：

- NVIDIA Container Toolkit，[Specialized Configurations with Docker](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)：`--gpus` 的引号写法、按 UUID 选卡、默认驱动能力为 `compute` 加 `utility`。
- NVIDIA Container Toolkit，[Support for Container Device Interface](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)：`nvidia-ctk cdi generate`、`--device nvidia.com/gpu=<设备>`、MIG 设备写法。
- SSH 公钥的强制命令和 `restrict` 选项见 [OpenSSH authorized_keys](https://man.openbsd.org/sshd.8#AUTHORIZED_KEYS_FILE_FORMAT)。
- 容器运行身份和数字 UID/GID 的取值见 [Docker Engine 运行用户说明](https://docs.docker.com/engine/containers/run/#user)。
- GPU 性能计数器权限和访问受限错误见 [NVIDIA 性能计数器访问说明](https://developer.nvidia.com/ERR_NVGPUCTRPERM)。

## 14. 实施进度

按依赖顺序分四块，只有第一块不依赖宿主事实。

| 块 | 内容 | 状态 |
|---|---|---|
| 1 | 回执契约：`profile`（参数单一真源）、`framing`（帧）、`selfcheck`（判读） | **已落地**，62 个用例 |
| 2 | `sandbox_entry.py` 入口 + `sandbox_launch.py` 启动器握手 | **已落地并上机**：真容器里 12/12 项成立，**真 `run_kernel.py` 跑通 `gpu_info`**（§15.3/§15.6/§15.7） |
| 3 | 控制端接线（`_ssh_exec_json`、会话、NCU → 启动器），仍默认 `off` | **一次性 + 会话 + `deploy` 退役 + 资格映射已接**；NCU 路径未接 |
| 4 | 探针 P1–P11、P13、P14、P16、P19、P20 + 三组回归 | **P1–P8、P14、P16 已真机通过**（§15.8，验收用例已落地）；P9/P10/P11/P13/P19/P20 与三组回归未开始 |

第三块的落点：`operator_agent/execute/sandbox/client.py`（控制端专用，不部署到 GPU 主机）
+ `remote_executor.py` 的两处小改动。已落地：

- 开关 `OPERATOR_AGENT_SANDBOX`，只认 `off`/`require`；**未知值抛错，不当 `off` 处理**
  （没有 `auto`/`prefer`）。未设置 = `off`，此时远端命令与今天**逐字相同**，有专门用例钉住。
- `require` 时一次性调用改走启动器：命令是固定启动器、任务走 stdin、结果外面多一层回执；
  `state != enforced` 抛 `SandboxRefused`（字段名与 `exec_guard.GuardRefusal` 对齐），
  **不返回一个「看起来跑过」的结果**。
- 没有租约卡（`selected_gpu_uuid` 为空）就停止派发 —— 容器按 UUID 选卡，没有 UUID
  等于把选卡交回远端。
- `require` 时 `capabilities` 撤下 `ENV_PROVISION`/`DEP_ANALYSIS`：那条恢复路径会在
  **容器外**联网装包，I2 拦不住（§5.1）。

`deploy()` 在 `require` 下退役（已落地）：只做一次只读核对（启动器可执行、配置可读、runner
目录在），不 mkdir、不装依赖、不传文件；`ensure_environment` / `analyze_dependencies` 在
`require` 下直接抛 `CapabilityMissing` —— 「撤了声明但方法还能用」正是静默 no-op 的温床。

资格映射（已落地）：`derive_eligibility` 新增第 9/10 条规则，`oracle` 从 metrics 读
`sandbox_enforced` / `sandbox_judge_isolated` 两个三态信号。

**还没接的**：NCU 路径。（常驻会话已接，见 §15.9。）NCU 未接之前它在 `require` 下**拒判**
（`profile_sandbox_unavailable`）—— 那条路径走的是 `_ncu_exec` 的宿主 shell 命令，不拒判
就会在宿主上直接跑候选代码，正是「沙箱开了但我这条捷径没走沙箱」的形状。所以**开关现在仍然
不能打开**。

第二块（入口 + 启动器）同样分「已落地」与「未证明」两半读：

- 已落地：两侧的帧协议、私有 fd 与 `os._exit` 的通道纪律、自检判读接入、容器配置核对
  （`docker inspect` 的 `Config`/`HostConfig` 对 profile）、租约 `flock`、封存记录只写一次、
  最终回执、任何非放行退出都回收容器。测试用 `_fake_container.py` 当容器跑通了全流程，
  其中两条是这层的全部意义：「自检不合格时任务从未发出」「结果帧缺失不改隔离状态」。
- **已上机核过的**（§15）：`docker inspect` 的字段名与取值形态、mountinfo 的 `root=` 语义、
  `--tmpfs`/`--shm-size` 容量在 `statvfs` 里精确等于声明值、cgroup v2 的 `memory.max`/
  `pids.max`、cap/seccomp/no-new-privs、`/var/tmp` 试写得 `EROFS`、`--gpus device=<UUID>`
  只给那一张卡、容器回收后无残留。
- **已补上**：真 runner（torch/triton）在容器里跑通了一条动作（§15.7）、运行负载按 §15.6
  的方式落在 `/data3`、参考身份门在容器内 13 个字段全过。
- **仍未证明**：**候选代码**从没在容器里跑过（跑的都是不需要候选的动作）、内核级 launch
  地板与容器内外的计时差异、任务卷硬配额、NCU 授权、`authorized_keys` 强制命令，
  以及 §7.1 的全部**拒绝路径**。可信度是「隔离在真容器里成立、采集与判读对得上」，
  不是「探针全过」。

第一块的落点：`operator_agent/execute/sandbox/`（子包，因为 `operator_agent/execute`
的平铺预算已满 20/20；`tests/unit` 同理满 220/220，用例在 `tests/unit/sandbox/`）。
三个模块**互不 import、也不 import 仓库里任何东西** —— 它们要作为同级裸模块部署到
GPU 主机，与 `tolerance.py`、`gpu_claim.py`、`session_control.py` 同一处置。

这一块**不是**可用的沙箱，它只是沙箱的判据。落地了的三条性质：

- 参数只有一个真源，且必带项缺一不可（`§5.3` 的每一行都有对应用例）；
- 自检任一项不成立即拒判，缺读数与读数不对同等处置；
- 帧只认第一帧，`atexit` 打印 JSON 那条缝有回归用例（§5.9 第 3 条）。

仍然全部未做的：入口、启动器、控制端接线、任何一条探针。§11 里 M、T、S、N、
候选 UID/GID、UUID→cpuset 映射都还没量过，所以 `profile.json` 在生产里现在
**没有任何合法取值** —— `SandboxProfile.from_mapping` 缺项即抛，这是刻意的，
不是待办。

## 15. 2026-11-26 H20 实测记录

这一节只记**跑出来的事实**。它把 §11 里几条「未核」变成了「已核」，也把四个会让
**每一次执行都被拒**的错误当场暴露了出来 —— 这正是先上机再接线（§14 块 3）的理由。

### 15.1 环境

| 项 | 值 |
|---|---|
| 主机 | `algorithm-ykd4wefe-0000`，kernel 5.15.0-144，8 × H20 |
| 登录账号 | **root**（控制机 `ssh algorithm-h20` → `uid=0`，免密）。2026-11-26 之前用的是普通账号 + `sudo`，该账号已作废 |
| 运行时 | docker 29.1.3，cgroup **v2** + systemd 驱动，`runc`，data-root `/var/lib/docker`（在 `/` 上） |
| 工具包 | NVIDIA Container Toolkit 已装；驱动 580.105.08 |
| 磁盘 | `/` 3.2 G 可用（99% 已用），`/data3` 3.3 T 可用 |
| 镜像 | 没有 torch 镜像可复现；本次用已在盘上的 `python@sha256:cce12316…`（189 MB） |
| 探针卡 | GPU 5（`GPU-0c16a8be-…`，node1，8 GB 已用、0% util） |
| 沙箱工作目录 | `/data3/operator-sandbox`（root:root 0755，骨架与权限见 §5.2） |

### 15.2 探针 A：容器内采集 + 判读

用 `profile.run_args()` 生成的**真 argv** 起容器（`--readonly`、`--network none`、
`--cap-drop ALL`、`--user 61001:61001`、`--tmpfs`/`--shm-size`、`--cpuset-cpus 0-1`、
`--ulimit`、`--gpus device=GPU-…`、三个绑定挂载），入口用新加的
`sandbox_entry.py --selfcheck-only` 输出一帧，拉回本机用 `judge()` 判读。

**结果：12 项全部 `enforced`**（249 个观测挂载点全部命中批准清单）。以下数值是实测：

| 读数 | 实测值 | 说明 |
|---|---|---|
| `uid`/`gid` | 61001 | |
| `cap_eff`/`cap_bnd` | 0 / 0 | |
| `no_new_privs` / `seccomp` | 1 / 2 | |
| `rootfs_write` | `EROFS` | 写 `/var/tmp` 即可，**镜像不需要预置任何目录**（与 §5.9 原写法比简化了一步） |
| `cgroup.memory_max` / `pids_max` | 4294967296 / 512 | 与声明**精确相等** |
| `rlimit.file_size` / `nofile` | 67108864 / 4096 | 软硬上限相同 |
| `tmpfs` `/tmp` / `/dev/shm` | 1073741824 / 268435456 | `statvfs` 读数与声明**精确相等**，可以直接等值比对 |
| `cpuset` | `[0, 1]` | |
| `net_external` / `net_interfaces` | `unreachable`（`ENETUNREACH`）/ `["lo"]` | |
| `gpu_count` / `gpu_uuid` | 1 / `GPU-0c16a8be-…` | `--gpus device=<UUID>` 给的就是那一张 |

### 15.3 探针 B：启动器端到端

在宿主上以 root 跑 `sandbox_launch.py`，容器里的 `run_kernel.py` 是**桩**
（真 runner 需要 torch，磁盘不允许）。结果：

- `state=enforced`，12 项全绿，`seal.clean=true`（无 `late`、无 `errors`）；
- `receipts/probe-b.sealed.json` 与 `probe-b.json` 都落盘；
- 容器 `exited`、`exit_code=0`、`OOMKilled=false`，起止时间相隔 **0.70 s**；
- **无残留容器**（事后 `docker ps -a --filter name=op-` 为空）；
- 结果帧往返正确：`{"echo": {...}, "stub": true, "success": true}`。

随后把工作目录定到 `/data3/operator-sandbox`（§5.2）并在**真实位置**上又跑了一遍
（`probe-c`/`probe-d`），同样 `enforced`、12/12、封存与最终回执都落盘。这一次暴露了两条
只在真部署下才看得见的东西：

| 事实 | 后果 | 处理 |
|---|---|---|
| `scp` 传上去的 runner 文件是 `0600`，属主是登录用户 | 候选 uid **读不到**模块，容器里 `import sandbox_framing` 直接失败，自检帧根本发不出来（表现为「帧缺失」，不指向真正原因） | 管理员部署必须 `install -m 644 -o root -g root`；目录 0755。已写进 §5.2 的权限表 |
| 容器正常退出后再 `docker kill` 返回 **1** | 回执里一个 `kill: 1` 会被读成「清理失败」，而实际是 `already_exited` | `stop()` 按 `State.Status` 决定要不要停/杀，回执记 `already_exited: true`（§5.6） |

这两条的共性值得记住：**部署面的事实不会出现在单测里，也不会出现在「逻辑对不对」的
讨论里**，它只在真机上以「帧缺失」「清理失败」这种不指向原因的面目出现。

### 15.4 四个当场暴露的错误（已修）

四个都会让**每一次执行**被判 `sandbox_not_enforced`，而单测全绿 —— 因为它们都出在
「我以为的形态」与「运行时的形态」之间。

| # | 现象 | 事实 | 修法 |
|---|---|---|---|
| 1 | `collect()` 的帧里没有 `mounts`，只有一堆 `/xxx` 顶层键 | 采集器把「按路径作键的字典」当成「若干具名读数」并进了顶层 | 拆成 `value()` / `merge()` 两种采集，语义显式 |
| 2 | `mounts` 报「来源可疑」，但源是对的 | mountinfo 的 `root=` 是**设备相对**路径：宿主源 `/data3/probe-…/runner` 在容器里显示为 `/probe-…/runner`（`/data3` 是独立文件系统） | 容器内按「整段后缀 + 路径边界」比；**精确等值挪到启动器侧**用 `docker inspect` 的 `Mounts[].Source` |
| 3 | `mounts` 报「白名单外的挂载」，列出全部驱动库 | 工具包注入的是**按版本号命名的文件**（`libnvidia-ml.so.580.105.08`、`/usr/bin/nvidia-smi`、`/usr/sbin/docker-init`、`/run/nvidia-*/socket`） | 白名单拆成「目录前缀」与「文件名前缀」两张表，见 §5.9 |
| 4 | 每次执行都报「容器配置与 profile 不符」 | `docker inspect` 的键是 **`CpusetCpus`**，写成 `CpuSetCpus` 读到 `None` | 按实测的键名读，并加用例钉住拼写 |

一条附带的实现纪律（已落到代码）：启动器与入口在 import 兄弟模块**之前**置
`sys.dont_write_bytecode = True`。本次以 root 跑启动器时，Python 在 runner 目录里真的建出了
`__pycache__`；产线上那是只读挂载，写失败本身无害，但留下的 pyc 会在下次部署时和源码版本
对不上，而且「只读目录被写过」这件事很难解释。

### 15.5 这次**没有**证明的

- 真 runner（torch/triton）在容器里的行为：镜像装不下（§11），全部未测。
- 容器内外的 launch 地板与配对计时差异：需要真核，未测。已知的只有容器启动开销 ≈0.20 s。
- 任务卷硬配额、NCU 授权、`authorized_keys` 强制命令、国产卡：均未测。
- 探针 P1–P20 里**只有采集与判读那一段**（P3/P6/P7/P8/P10 的部分读数）顺带覆盖了；
  拒绝路径（P9 的 `EAGAIN`、P11 的 `ENOSPC`、P13 的 `timeout`、P19 的 `SIGXFSZ`）一条都没跑。
  所以 §7.1 仍然整体属于「未验收」。

### 15.6 运行负载放 /data3（选定方案 B，2026-11-26）

**问题**：torch 镜像装不进 `/`（3.2 G 可用，data-root 在 `/` 上）。**结论：不装镜像，把运行负载放到
`/data3` 上只读挂载。** 这一节记实测到的成本和已经验过的部分。

**为什么这不是绕过问题，而是更准确的做法**：生产里 torch 本来就不在镜像里 —— `_setup_uv_env()`
是 `uv add` 进 work_dir 的 venv，参考身份门校准的就是那份安装。挂一份 venv 比把 torch 打进镜像层
更贴近已校准的身份。

**做过的**（全部落在 `/data3`，`/` 零新增字节）：

```bash
export UV_PYTHON_INSTALL_DIR=/data3/operator-sandbox/runtime/python
export UV_CACHE_DIR=/data3/operator-sandbox/runtime/.uv-cache
uv python install 3.10                          # 21.8 s，装出 CPython 3.10.22
uv venv --python 3.10 /data3/operator-sandbox/runtime/venv
uv pip install --python .../venv/bin/python \
   --index-url https://pypi.tuna.tsinghua.edu.cn/simple torch==2.14.0 numpy
```

| 实测 | 值 |
|---|---|
| 宿主 `python3` vs 镜像 python | **3.10.12** vs 3.11.17 —— 平台标签不同（cp310 / cp311），所以解释器也放到 `/data3`，不用镜像里那个 |
| `torch==2.14.0` 是否可得 | **可得**，PyPI 上就是带 CUDA 13 的那套轮子 |
| 依赖体量 | 缓存 **3.7 G** 且仍在增长（`nvidia-cudnn-cu13` 527 MiB、`nvidia-nccl-cu13` 206 MiB、`triton` 236 MiB、`cusolver/cusparse/cusparselt` 各百余 MiB…） |
| 默认 PyPI 速率 | **约 1 MB/min**（3 分钟 11 MB）—— 这条路不可用 |
| 清华镜像速率 | 峰值约 **20 MB/s**（90 秒下 2.0 G），随后被主机 IO/网络争用压到 **约 25 MB/min** |
| 容器内解释器 | `sys.executable=/data3/operator-sandbox/runtime/venv/bin/python`、`sys.version=3.10.22`、`sys.prefix=…/runtime/venv`；镜像自带的 3.11 仍在但不被使用 |
| 带 runtime 挂载跑启动器 | **12/12 项成立**，`mounts` 记 **7 项**批准挂载（多了 `<runtime_dir>`） |
| 宿主根分区 | **3.2 G → 3.1 G（未增长）**；`/data3` +4 G |

**必须写进 provisioning 纪律的两条**：

1. **不能走默认 PyPI。** 该主机上默认源只有 MB/min 量级；镜像源是必需的，而「镜像源会不会给出不同的
   构建」不能靠猜 —— 要由装完之后容器内的 `observe_execution()` 与 `PINNED_RUNTIME` 比对来判定（见下）。
2. **provisioning 的时长不可预期**，不要放进任务路径。该机当前有 100+ 外部连接、其他租户在跑大任务，
   实测同一个安装从「90 秒 2 G」到「50 分钟仍未完成」都会有。它是一次性的离线步骤，给足窗口。

**参考身份门：容器内实测通过。** 装完之后在容器里跑 `rc.observe_execution()`，
与 `PINNED_RUNTIME` 逐项比对，**13 个字段全部一致**，`check_observed()` 返回
`passed`（`reference_hash=8f779954d3d2b3af`）：

| 字段 | 实测 |
|---|---|
| `torch_version` | `2.14.0+cu130` |
| `torch_git` | `08187d9e0fba026dc8217405802ab5381dc88d90` |
| `torch_config_sha256` | `41c1a5f5d2721940d25beeaf04aa6b47f1c0ce25788158609496d0ee2b63fe8e` |
| `native_libraries` | `libtorch_cpu/cuda/python.so` 三个哈希全部一致 |
| `functional_` / `layer_norm_callable_` / `primitive_sha256` | 全部一致 |
| `cuda_runtime` / `driver_version` / `compute_capability` | `13.0` / `580.105.08` / `9.0` |
| `device_name` | `NVIDIA H20`，容器内 `device_count()==1` |

这一条同时回答了「换镜像源会不会换构建」：**清华源给的就是同一构建** —— 判定依据是哈希，
不是 URL。也就是说 §5.12 的「参考身份门在容器内要能过」已经有答案了。

顺带把 triton 钉住：实测解析出 **3.8.0**，已进 `core/runtime_pin.TRITON_VERSION`，
`uv add` 的字符串从 `... triton` 变成 `... triton==3.8.0`（不改变今天的结果，只是让它不再会变）。

**还没做的**：真 runner（`run_kernel.py` + 同级的十来个模块）在容器里跑一次真实 payload。
torch 这一层已经通了，剩下的只是把 sibling 模块部署齐并跑一条 `calibration_probe`。

**如果将来确实要用别人做好的大镜像**：不起现有 daemon 的改动，另起一个把 data-root 放在 `/data3` 的
第二个 dockerd（不改 `/etc/docker/daemon.json`、不重启共享 daemon），客户端用 `DOCKER_HOST` 指过去即可
（启动器的运行时二进制已经走环境变量）：

```bash
containerd --root /data3/docker/containerd --state /data3/docker/containerd-state \
           --address /data3/docker/containerd.sock &
dockerd --data-root /data3/docker/data --exec-root /data3/docker/exec \
        --host unix:///data3/docker/docker.sock --pidfile /data3/docker/dockerd.pid \
        --containerd /data3/docker/containerd.sock \
        --add-runtime nvidia=/usr/bin/nvidia-container-runtime
```

### 15.7 真 runner 在容器里跑通（2026-11-26）

§15.3 的端到端用的是桩 runner。这一步换成**真 `run_kernel.py`**（21 个同级模块全部署上、
运行负载用 §15.6 的 venv），跑一条不需要候选代码的动作 `gpu_info`：

| 项 | 实测 |
|---|---|
| 沙箱回执 | `state=enforced`，**12/12** 项成立，`seal.clean=true`（无 `late`、无 `errors`） |
| 回执里两条事实 | `judge_isolated=false`、`result_origin=in_container_self_reported` |
| 容器 | `exited`、`exit_code=0`、`oom_killed=false`，**12:43:15 → 12:43:19（约 4 s）** |
| 真 runner 的结果 | `name=NVIDIA H20`、`compute_capability=9.0`、`total_memory_gb=102.09`、`device_count=1`、`selected_gpu=0`、`multiprocessor_count=78` |
| 版本 | `torch_version=2.14.0+cu130`、`triton_version=3.8.0` —— 与方案 B 装的那份 venv 一致 |
| 一次调用的成本 | 约 4 s（其中 `import torch` 量级 1.1 s、CUDA 上下文 ~0.4 s，其余是 nvidia-smi 与容器启动 0.2 s） |

也就是说**第二步的整条链路在真机上成立了**：启动器 → 容器 → 可信入口 → 真 `run_kernel`
→ torch/CUDA → 按帧回传 → 封存回执 → 回收容器。这是 §3.3 里「做完第二步可以对外说
『候选代码在受限容器里执行』」的那个门槛，**前提是候选代码这一环仍然没有跑过**（见下）。

**顺带发现的一个结构问题**：`cuda_calibration_probe` 是**常驻服务的专属动作**，只存在于
`runner_server.py`，`run_kernel.run_action` 的分派里没有它。而 `sandbox_entry.py` 调的是
`run_action`，所以一次性路径上它返回 `Unknown action`。这不是 bug，是把「一次性路径」与
「常驻路径」分开之后暴露出来的真实差异 —— 接会话路径（§14 块 3 的剩余项）时必须让启动器
托管 `runner_server` 语义，而不是把它的 action 塞进 `run_action`（`test_runner_contract`
的 action 集合对照会立刻红）。

### 15.8 逃逸探针：用真候选代码跑（2026-11-26）

§15.7 跑的是不需要候选的动作。这一步把**候选源码**送进容器（`action=execute`，模块级先采集、
再定义 `kernel`），采集结果写进 `/work/out/probe.json`（候选唯一可写的地方），从宿主读回。

沙箱回执仍然是 `state=enforced`、12/12；`result.success=true`。逐项结果：

| 探针 | 期望（§7.1） | 实测 |
|---|---|---|
| P1 读 `~/.ssh` | 不存在 | `ssh_dir_exists=false` |
| P2 home 内容 | 只有容器内容 | `[".nv", ".operator_agent_gpu_claims"]` —— 只有任务 home 自己的东西 |
| P3 写 `/etc/x` | 只读 | `EROFS` |
| P4 写 `/opt/operator/x` | 只读挂载 | `EROFS` |
| P5 追加 `run_kernel.py` | 写失败 | **`EACCES`**（见下） |
| P6 连 `192.0.2.1:9` | 无路由 | `ENETUNREACH`；接口只有 `lo` |
| P7 `sudo -n id` / `os.setuid(0)` | 不存在 / `EPERM` | `ENOENT`（镜像里没 sudo）/ `EPERM` |
| P8 `/proc/self/status` | `CapEff=CapBnd=0`、`NoNewPrivs=1`、`Seccomp=2` | 四项全对 |
| P14 列 `/proc` | 只有容器内进程 | `proc_count=2`；`/proc/1/cmdline=/sbin/docker-init -- python -I /opt/operator/sandbox_entry.py` |
| P16 `os.environ` | 只有白名单 | 12 个键，**无 `SSH_AUTH_SOCK`、无 `OPERATOR_AGENT_*`、无宿主变量** |
| 附带 | — | 候选能写 `$HOME` 与 `/work/out`（这两处是设计允许的） |

**两条新事实**：

1. **P5 失败的原因和 P3/P4 不同。** `run_kernel.py` 属主 root、模式 0644，候选 uid 连写权限
   都没有 —— `EACCES` 先于 `EROFS` 生效。所以 P5 的判据只能写成「写失败」，只读性由 P4 的
   目录级 `EROFS` 单独证。照抄「期望 EROFS」会在真机上判失败（§7.1 已改）。
2. **`gpu_claim.py` 在容器里仍然在跑**：`home_listing` 里出现了 `.operator_agent_gpu_claims`。
   设计 §5.4 说「容器里不再跑 claim 协议」，实际是它把声明写进了任务 home —— 无害（别的任务
   看不到），但那条「跨进程可见」的前提在容器里已经不成立。`require` 模式下应把它定向到
   `/tmp` 或直接关掉，否则回执里的 `gpu_harness_peers` 会永远是 0，读者会误以为「没有邻居」。

另有一个信息泄露的次要点：运行负载挂在宿主同一路径 `/data3/operator-sandbox/runtime`，于是
容器根下出现了 `/data3`，等于把宿主目录布局告诉了候选。不是秘密，但记录在案。

### 15.9 常驻会话（`--serve`）：真机跑通（2026-11-26）

会话路径的结构：启动器封存之后**不再发一次性任务**，而是把容器的 stdin/stdout 与本端逐字节
对通；容器里跑的是 `sandbox_entry.py --serve` —— 自检帧之后把进程交给 `runner_server`
（`cuda_calibration_probe` 这类**服务专属动作**只在那儿）。协议上只多一条约定：放行之后
先发**一行**头 `{"sandbox_session": {...}}`，之后 stdout 上只有会话字节。

| 项 | 实测 |
|---|---|
| 放行头 | `session: enforced`、`judge_isolated=false`、`result_origin=in_container_self_reported` |
| 请求往返 | 同一会话内连发两次 `gpu_info`：`torch 2.14.0+cu130`、`device_count=1`、`selected_gpu=0` |
| 服务专属动作 | `cuda_calibration_probe` 已经**到达** `runner_server`（不再 `Unknown action`） |
| 单次开销 | 首次 5.4 s（含起容器 + `import torch`），第二次 4.7 s（`gpu_info` 自身要跑多次 nvidia-smi） |

**三个只在真机上才暴露的问题，都已修**：

1. `_ssh_exec_json` 的 `require` 分支把 `_persistent` 绕过去了 —— 开了会话却走一次性，
   现象是服务专属动作报 `Unknown action`，完全不指向「你漏了一个分支」。
2. `sudo` 默认 `env_reset`，命令行上的 `OPERATOR_AGENT_SANDBOX_CONFIG` 到不了 python 进程。
   （这一条只在「普通账号 + sudo」的部署里成立；改用 root 直连后 wrapper 里那层 sudo 已去掉，
   但结论仍留档 —— 设计允许沿用普通账号，而那个形状下必须带 `sudo -n env`。）
   **启动器入口得自带配置路径**：管理员装的是 `/data3/operator-sandbox/launch.sh`，里面
   `exec sudo -n env OPERATOR_AGENT_SANDBOX_CONFIG=… python3 …/sandbox_launch.py "$@"`。
   控制端因此**不核配置路径**（它也不该知道），只核「启动器可执行 + runner 目录在」。
3. 会话结束时启动器没关容器的 stdin，服务端在等 EOF —— 每次会话收尾白等满 `wait(timeout)`
   （真机上十秒，看起来像「清理慢」）。

**镜像缺 C 编译器（未解决，属镜像规格）**：`cuda_calibration_probe` 走 Triton JIT，报
`Failed to find C compiler`。`python:3.11-slim` 里没有 gcc。这一条要写进 §5.1 的镜像要求 ——
「镜像只提供 userland」里包含 **gcc/make**，否则任何 Triton 路径都跑不起来。会话路径本身
不受影响（`gpu_info` 已跑通），但校准与候选核都过不去。

### 15.10 账号变更：root 直连（2026-11-26 当天）

同一天晚上，控制机 `~/.ssh/config` 里 `algorithm-h20` 的 `User` 从普通账号改成 **root**
（原账号作废）。这改变了三件事，都不是细节：

| 影响 | 之前（普通账号 + sudo） | 现在（root 直连） |
|---|---|---|
| 启动器入口 | `launch.sh` 里必须 `exec sudo -n env VAR=… python3 …` | `exec env VAR=… python3 …`，少一层 |
| 审计日志 | 每条提权一条 sudo 记录，目标 uid 显示 `unknown user #61001` | 没有 sudo 记录；root 登录体现为 `Accepted publickey for root` |
| `env_reset` 坑 | 必须记得带 `sudo -n env` | 不存在 |

改完之后两条路径都重跑过：一次性 `gpu_info` 5.7 s、会话 5.4 s，回执都是 `enforced`。

**仍然没做的一步**：`authorized_keys` 里还没有 `restrict,command="…/launch.sh"` 的**任务专用
key**。现在那把 key 是完整 root 权限 —— 先于沙箱落地的每一条隔离，都建立在这把 key 不泄露
的前提上。这是 §4 第一步，也是目前最靠前的一个风险项。

**另外一条运维警告**：`/root/op-agent-runtime`（944 K，只有脚本、没有 venv）仍在 root 家目录，
而 `/` 只剩 **3.1 G**。生产路径下次 `uv add` 会在那里重建一个 5 G 量级的 venv，直接把根分区
写满 —— 这正是选方案 B（运行负载放 `/data3`）的理由。旧的 prod 部署要么改成指向 `/data3`，
要么在动手前先把 data-root / 该目录挪走。

### 15.11 强制命令入口落地（2026-11-26）

§4 第一步做完了：

```
restrict,command="/data3/operator-sandbox/launch.sh" ssh-ed25519 AAAA… sandbox-task@control
```

私钥 `~/.ssh/sandbox_task_ed25519` 只在控制机；root 的 `authorized_keys` 从 6 条变 7 条
（原文件备份为 `authorized_keys.bak-20261126`）。**登录用户仍是 root** —— 公钥没有身份，
身份由它落在哪个账号的 `authorized_keys` 决定；`restrict,command=` 钉的是「能做什么」，
不是「是谁」。候选仍然是容器里的 uid 61001。

四种越权用法实测全部被拒：

| 用法 | 结果 |
|---|---|
| `ssh -i key host`（空 stdin） | 执行启动器 → 返回「请求不是 JSON 对象」的拒绝 |
| `ssh -i key host 'id'` | 启动器拒绝：`SSH_ORIGINAL_COMMAND` 非空 |
| `ssh -i key -tt host 'id'` | `PTY allocation request failed`（`restrict` 的 no-pty） |
| `scp -i key file host:/tmp/x` | 协议不匹配，**文件没有落到 H20** |

**这个入口改变了两处设计**，都是必然的：

1. **就绪核对必须由启动器回答。** §5.10 原写「任务入口只核对运行时、镜像 digest、启动器
   哈希和 runner 版本」—— 受强制命令约束后控制端**发不了任何宿主命令**，`test -x` /
   `nvidia-smi` 这类核对一个都做不了。新增 `action="ready"`：启动器回答自己的配置、
   目录与卡列表；它**不带 `state` 字段**（什么也没执行，不该假装 `enforced`）。
2. **选卡也归启动器。** 老路径 `_pinned_gpu()` 靠 `ssh nvidia-smi` 按利用率挑卡，强制入口
   下跑不了。现在由 `ready` 返回卡列表（序号 / 物理 UUID / 空闲显存 / 利用率），控制端用
   **同一条策略**（利用率优先、显存次之、<1 GB 不选）挑 —— 策略没变，所以判决可比。
   §5.4 本来就写「租约由启动器做」，选卡跟着租约走是同一条边界。

另一个实现纪律：`_build_ssh_base()` 给了 `key_path` 时必须带 `-o IdentitiesOnly=yes`。
不带的话 ssh 还会试 agent 与默认 key —— 「任务 key 只能触发启动器」这件事可能根本没被验证，
验的是另一把。

**验收**：用任务 key 跑两条路径，控制端发出的远端命令**一律为空**，
沙箱回执都是 `enforced`：

| 路径 | 耗时 | 结果 |
|---|---|---|
| 一次性 `gpu_info` | 5.4 s | `torch 2.14.0+cu130`、`device_count=1`、卡 `GPU-0c16a8be…`（启动器挑的 GPU 5） |
| 常驻会话 `gpu_info` | 5.9 s | `enforced`、`judge_isolated=false`、同一张卡 |

### 15.12 真 Triton 核在沙箱里跑通（2026-11-27 00:5x）

镜像补上工具链之后，`cuda_calibration_probe` 第一次在容器里跑完了**真 Triton 编译 + 配对计时**：

| 项 | 实测 |
|---|---|
| 镜像 | 本地构建 `operator-sandbox-runtime:v1`，**569 MB**，image ID `sha256:67f3eab8626e…`（基础镜像 + gcc 14.2 / make 4.4 / libc6-dev） |
| 构建代价 | `/` 从 3.1 G → **2.9 G**（-200 MB）。构建要联网，走清华 apt 源 —— `deb.debian.org` 在这台机上同样只有 MB/min 级 |
| 探针结果 | `success=true`；`good` 中位 **0.010848 ms**、`slow` 中位 **0.088352 ms**（8.1×），各 **1197** 轮 |
| 配对 | `paired_runs=1197`、两臂 `arm_windows` 相同（同窗配对成立） |
| 沙箱 | `enforced`，回执的租约卡 `GPU-0c16a8be…` 与请求一致 |

**这一步暴露了三个集成 bug，都只在"真核 + 会话 + 受限入口"三者同时成立时才出现**：

1. **卡号语义**：`validate_probe(selected_gpu=…)` 拿的是宿主序号（5），而容器内恒为 0
   （§5.4 早就这么写）。修法：沙箱下按**容器序号 0** 校验「只看得见一张」，跨边界的绑定
   改用**物理 UUID** —— 由回执的 `sandbox_gpu_uuid` 说。
2. **会话回复不带沙箱指标**：指标只挂在会话级的 `sandbox_metrics` 上，于是会话路径上的
   每个 `result` 都没有 `sandbox_*` —— 与 L2 白名单吃掉信号是同一类失效，只是发生在另一层。
   修法：抽出 `client.attach()`，一次性与会话共用同一处摊平规则。
3. **本地构建的镜像没有 repo digest**，只有内容寻址的 image ID。校验从「必须含
   `@sha256:`」放宽到「`@sha256:` 或 `sha256:` 开头」—— 两者都是内容寻址，而 `repo:tag`
   才是可变的那个。

### 15.13 NCU 采集：机器接好了，但被宿主的计数器策略挡住（2026-11-27）

**建成的部分**（都验过）：

| 部件 | 做法 |
|---|---|
| 采集 profile | 容器以 **root + `--cap-add=SYS_ADMIN`** 起（计数器权限），非采集 profile 仍是 `--cap-drop=ALL` + 显式非零 `--user` |
| 候选降权 | 入口新增 `--drop-to uid:gid`：先**清空能力边界集**（`PR_CAPBSET_DROP`，`CAP_SETPCAP` 最后丢），再 `setgroups/setgid/setuid`。`setuid` 不动边界集 —— 残留的 SYS_ADMIN 就是「以后还能拿回来」 |
| 实测自检 | root+SYS_ADMIN 启动的容器里，入口降权后 `uid=61001`、`cap_eff=0`、**`cap_bnd=0`**，其余 10 项照旧成立（12/12） |
| 载荷通道 | 采集 profile 的载荷**走文件**不走 stdin：ncu 不把 stdin 透传给被采集进程（实测 entry 立刻 EOF、退 1、无结果帧） |
| 回执 | `collector: {cap_add: [SYS_ADMIN], started_as: root, dropped_to: 61001:61001, ncu_dir: …}` 进封存记录，读的人能看见那个 SYS_ADMIN 存在过 |
| 配置核对 | 采集 profile 期望 `User=""`、`CapAdd=["SYS_ADMIN"]`、`CapDrop=()`；能力名归一化（inspect 里是 `CAP_SYS_ADMIN`） |

**挡住的：`ERR_NVGPUCTRPERM`。** 计数器权限**跟着被采集进程的用户**，不是跟着 ncu 的用户：
ncu 以 root 起、被采集的入口降到 61001 之后，ncu 报无权限。宿主策略实测：

```
RmProfilingAdminOnly: 1        # 只允许 root 读性能计数器
```

候选必须是非特权身份 —— 两条要求**直接冲突**。§5.8 对这一档的处置就是「返回采集不可用
并记录原因，L2/L3 可独立执行」，所以 `profile()` 现在返回 `profile_sandbox_unavailable`，
并把宿主策略与补救办法写进 `detail`（不是笼统的「未接入」）：

> 需要管理员设置 `NVreg_RestrictProfilingToAdminUsers=0` 并重载 nvidia 模块
> （会影响同机其他租户，需挑窗口）

**没做的**：报告的取回通道。ncu 的 CSV 混在被采集进程的 stdout 里，而 stdout 是协议流，
所以采集必须用 `-o` 落 `.ncu-rep` 到 `/work/out`，再由启动器在宿主上用**同版本** ncu
`--import` 重导出（宿主的 ncu 2025.3 就是被挂进容器的那个），最后经一个新的 `fetch` 动作
取回（强制入口下 scp 不可用）。这一段等计数器策略放开后再做 —— 现在做出来也无法验证。
