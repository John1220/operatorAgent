"""沙箱 profile：把「要求」翻译成运行时 argv 的唯一一处。

为什么单独一个模块：参数列表有三个读者 —— 宿主启动器（构造容器 argv）、自检
（拿同一份要求核对实测读数）、单元守卫（钉住必带项）。三个读者各写一份必然漂移，
而这里的漂移形态是「某个 `--ulimit` 悄悄没了」：真机上不报错，只在某次 OOM 归因
时才发现那条限额从来没生效过。参数与判据同源，是这份设计里唯一能防住它的办法。

三条纪律，每条都对应一次真实的误读：

1. **参数是列表，不是 shell 字符串。** 启动器用 exec 传 argv，引号由 exec 处理。
   设计文档里 `--gpus '"device=GPU-x"'` 的那对引号是**给 shell 用的**；原样塞进
   argv，容器拿到的是一个带引号的假设备名，而 `--gpus` 不校验格式就会一路跑到
   驱动初始化才炸。
2. **没量过的限额不许填一个像样的数。** 缺项在 `from_mapping` 就抛
   `ProfileIncomplete`，与 `core/backend_caps` 的「要么真探测、要么抛，不许编一个
   像样的字典」同一条规矩。§11 里 `M`/`T`/`S`/`N` 都还没上机量过，所以这一层
   现在只能被测试夹具喂值，不能被生产默认值填上。
3. **本模块不 import 仓库里任何东西。** 它作为裸模块部署到 GPU 主机。

`Podman` 与 `Docker` 的设备选择写法不同（`--gpus device=` 对 `--device
nvidia.com/gpu=`），这个差异放在这里而不是启动器里：启动器一旦自己拼参数，
参数就又有两个真源了。
"""
from __future__ import annotations


from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Tuple

#: 支持的运行时。值就是 argv[0]，不另做映射 —— 多一层映射就多一处漂移。
PROFILE_DOCKER = "docker"
PROFILE_PODMAN = "podman"
PROFILES: Tuple[str, ...] = (PROFILE_DOCKER, PROFILE_PODMAN)

#: 容器内的挂载点。改这里就是改 §5.2 的目录树，两边必须一起动。
DST_RUNNER = "/opt/operator"
DST_HOME = "/work/home"
DST_OUT = "/work/out"
DST_IN = "/work/in"
DST_TMP = "/tmp"
DST_SHM = "/dev/shm"

#: 运行负载（torch/triton/numpy 的 venv）在 `runtime_dir` 里的相对位置。
#:
#: 为什么运行负载不放进镜像（§5.1）：数 GB 的 torch 装进镜像会把宿主 `/var/lib/docker`
#: 撑爆，而**生产里它本来也不在镜像里** —— `_setup_uv_env()` 是把它 `uv add` 进 work_dir
#: 的 venv。把同一份 venv 建在 `/data3` 上只读挂载，身份与今天同源，且宿主根分区零增长。
RUNTIME_VENV_SUBDIR = "venv"

#: 容器里 PATH 的固定前缀之后那一段。`--env=PATH=` 直接给全值：容器内不继承宿主 env，
#: 也不能指望镜像 ENV 里那条 —— 换了 venv 之后 PATH 必须由参数唯一决定。
BASE_PATH = "/usr/local/bin:/usr/local/sbin:/usr/bin:/usr/sbin:/sbin:/bin"

#: 运行时**自己**注入的挂载，因此容器内 `/proc/self/mountinfo` 里必然出现它们。
#: 白名单不含这些，第一次真机验收就会在「多挂」上失败 —— 而它们不是谁多挂的。
RUNTIME_MOUNTS: Tuple[Tuple[str, str], ...] = (
    (DST_RUNNER, "ro"),
    (DST_HOME, "rw"),
    (DST_OUT, "rw"),
    ("/etc/resolv.conf", "ro"),
    ("/etc/hostname", "ro"),
    ("/etc/hosts", "ro"),
)

#: **目录**白名单：伪文件系统与临时挂载。按路径边界匹配（`/proc` 不匹配 `/procfoo`）。
MOUNT_DIRS: Tuple[str, ...] = ("/proc", "/sys", "/dev", "/tmp")

#: **文件名前缀**白名单：运行时注入的单文件。它们按版本号命名
#: （`libnvidia-ml.so.580.105.08`），只能按字面前缀认，不能当目录匹配 ——
#: 2026-11-26 在 H20 上就是这么漏掉全部驱动库的。
MOUNT_FILE_PREFIXES: Tuple[str, ...] = (
    # NVIDIA Container Toolkit 注入的工具与驱动库
    "/usr/bin/nvidia-", "/usr/bin/nv-fabricmanager",
    "/usr/lib/firmware/nvidia/",
    "/usr/lib/x86_64-linux-gnu/libnvidia-",
    "/usr/lib/x86_64-linux-gnu/libcuda",
    "/run/nvidia-",
    # `--init` 带进来的 PID 1
    "/usr/sbin/docker-init",
)

#: 根挂载。只让过，不在这一项里判只读 —— 根的可写性由 `rootfs_ro` 的试写单独验。
MOUNT_EXACT: Tuple[str, ...] = ("/",)

#: `from_mapping` 要求的键。少一个就抛，不给默认值。
REQUIRED_KEYS: Tuple[str, ...] = (
    "profile", "image", "uid", "gid", "memory_bytes", "pids",
    "file_size_bytes", "nofile", "tmpfs_bytes", "shm_bytes", "cpuset",
)


class ProfileIncomplete(ValueError):
    """profile 缺项或类型不对。缺失一律抛 —— 缺证据不是有效证据。"""

    def __init__(self, fields, why: str = ""):
        self.fields = tuple(sorted(fields))
        detail = "profile 缺项: " + ", ".join(self.fields)
        if why:
            detail += f" ({why})"
        super().__init__(detail)


def parse_cpuset(text: str) -> frozenset:
    """`"0-3,8"` → {0,1,2,3,8}。空值或形状不对一律抛。"""
    if not isinstance(text, str) or not text.strip():
        raise ProfileIncomplete(("cpuset",), "不能为空")
    out = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            raise ProfileIncomplete(("cpuset",), f"空段: {text!r}")
        if "-" in part:
            lo, _, hi = part.partition("-")
            try:
                first, last = int(lo), int(hi)
            except ValueError:
                raise ProfileIncomplete(("cpuset",), f"不是整数区间: {part!r}") from None
            if first < 0 or last < first:
                raise ProfileIncomplete(("cpuset",), f"区间不成立: {part!r}")
            out.update(range(first, last + 1))
        else:
            try:
                index = int(part)
            except ValueError:
                raise ProfileIncomplete(("cpuset",), f"不是整数: {part!r}") from None
            if index < 0:
                raise ProfileIncomplete(("cpuset",), f"负数: {part!r}")
            out.add(index)
    if not out:
        raise ProfileIncomplete(("cpuset",), "解析后为空")
    return frozenset(out)


@dataclass(frozen=True)
class SandboxProfile:
    """一次部署的固定要求。**所有字段都是实测或声明值，没有默认值。**"""

    profile: str
    image: str                     # 必须带 @sha256: digest
    uid: int
    gid: int
    memory_bytes: int
    pids: int
    file_size_bytes: int
    nofile: int
    tmpfs_bytes: int               # /tmp 容量 T
    shm_bytes: int                 # /dev/shm 容量 S
    cpuset: str
    #: 进回执的环境身份：镜像 digest 之外还有 runner 版本与运行时 pin。
    runtime_pin: str = ""

    def __post_init__(self):
        if self.profile not in PROFILES:
            raise ProfileIncomplete(("profile",), f"未知运行时: {self.profile!r}")
        image = str(self.image)
        # 两种**内容寻址**的写法都收：
        #   `repo@sha256:…`  —— 从仓库拉的；
        #   `sha256:…`       —— 本地构建的镜像 ID（同样是内容寻址，且不可变）。
        # 只收 `repo:tag` 会逼着本地构建的镜像去伪造一个不存在的 repo digest，
        # 而 `tag` 是可变的——那才是这条检查要挡的东西。
        if "@sha256:" not in image and not image.startswith("sha256:"):
            raise ProfileIncomplete(("image",), "镜像必须按 digest 或镜像 ID 记录")
        if type(self.uid) is not int or type(self.gid) is not int:
            raise ProfileIncomplete(("uid", "gid"), "必须是整数编号")
        if self.uid == 0 or self.gid == 0:
            # 候选身份非零是 I3 的第一条，不是建议值。
            raise ProfileIncomplete(("uid", "gid"), "候选 UID/GID 均不得为 0")
        for name in ("memory_bytes", "pids", "file_size_bytes", "nofile",
                     "tmpfs_bytes", "shm_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ProfileIncomplete((name,), "必须是正整数")
        parse_cpuset(self.cpuset)          # 形状不对在这里就炸

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "SandboxProfile":
        """从管理员的 `profile.json` 读。缺项抛 `ProfileIncomplete`，不补默认值。"""
        if not isinstance(mapping, Mapping):
            raise ProfileIncomplete(REQUIRED_KEYS, "不是映射")
        missing = [key for key in REQUIRED_KEYS if mapping.get(key) in (None, "")]
        if missing:
            raise ProfileIncomplete(missing, "没量过就不许填一个像样的数")
        return cls(**{key: mapping[key] for key in REQUIRED_KEYS},
                   runtime_pin=str(mapping.get("runtime_pin", "")))


@dataclass(frozen=True)
class TaskBinding:
    """一次任务绑定：跟着任务走、不进 profile 的那部分。"""

    task_id: str
    gpu_uuid: str
    runner_dir: str
    home_dir: str
    out_dir: str
    in_dir: str = ""               # 第三步起才有；第二步为空
    runtime_dir: str = ""          # 只读运行负载（venv）；空 = 用镜像自带的解释器
    #: NCU 采集 profile：容器以 root + `SYS_ADMIN` 起（计数器权限），候选在入口里降权。
    #: §5.8 允许这样做的条件是「额外权限只给与候选分离的可信采集组件」—— 这里 ncu 是那个
    #: 组件，候选进程仍然是 uid 61001 且 CapEff/CapBnd 全 0。
    collector: bool = False
    #: 采集器要用的宿主路径（CUDA Toolkit 里的 ncu）。只读挂载，只在 collector 时出现。
    ncu_dir: str = ""

    def __post_init__(self):
        if not _safe_token(self.task_id):
            # task_id 进容器名、label 和三个宿主路径。允许 `/` 或 `..` 就是给出逃打开大门。
            raise ProfileIncomplete(("task_id",), f"不允许的字符: {self.task_id!r}")
        if not str(self.gpu_uuid).startswith("GPU-") or not _safe_token(
                str(self.gpu_uuid)[4:], extra="-"):
            raise ProfileIncomplete(("gpu_uuid",), f"不是物理 UUID: {self.gpu_uuid!r}")
        for name in ("runner_dir", "home_dir", "out_dir"):
            if not str(getattr(self, name)).startswith("/"):
                raise ProfileIncomplete((name,), "必须是绝对路径")
        if self.in_dir and not self.in_dir.startswith("/"):
            raise ProfileIncomplete(("in_dir",), "必须是绝对路径")
        if self.runtime_dir and not self.runtime_dir.startswith("/"):
            raise ProfileIncomplete(("runtime_dir",), "必须是绝对路径")


def _safe_token(text: str, extra: str = "._-") -> bool:
    if not isinstance(text, str) or not text or len(text) > 64:
        return False
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") | set(extra)
    return text[0].isalnum() and all(ch in allowed for ch in text)


def bind_mounts(binding: TaskBinding) -> Tuple[Tuple[str, str, str], ...]:
    """(宿主源, 容器目标, 模式)。自检的白名单与 `run_args` 的 `--mount` 共用这一份。"""
    mounts = [
        (binding.runner_dir, DST_RUNNER, "ro"),
        (binding.home_dir, DST_HOME, "rw"),
        (binding.out_dir, DST_OUT, "rw"),
    ]
    if binding.in_dir:
        mounts.append((binding.in_dir, DST_IN, "ro"))
    if binding.runtime_dir:
        # 源和目标**同一条绝对路径**：venv 里 `bin/python` 是指向基准解释器的符号链接，
        # 换成别的挂载点会让链接解析到容器里不存在的路径。
        mounts.append((binding.runtime_dir, binding.runtime_dir, "ro"))
    if binding.collector and binding.ncu_dir:
        mounts.append((binding.ncu_dir, binding.ncu_dir, "ro"))
    return tuple(mounts)


def mount_allowlist(binding: TaskBinding) -> Dict[str, str]:
    """容器目标 → 期望模式的**全部**合法挂载。自检拿它做逐项比对。"""
    allow = {dst: mode for dst, mode in RUNTIME_MOUNTS if dst != DST_IN}
    if binding.in_dir:
        allow[DST_IN] = "ro"
    if binding.runtime_dir:
        allow[binding.runtime_dir] = "ro"
    if binding.collector and binding.ncu_dir:
        allow[binding.ncu_dir] = "ro"
    return allow


def run_args(profile: SandboxProfile, binding: TaskBinding, *, serve: bool = False) -> Tuple[str, ...]:
    """构造运行时 argv。**返回列表**：调用方必须 exec 它，不得拼成 shell 串。"""
    args = [
        profile.profile, "run",
        "-i",
        # 没有 --init 就没有信号转发与僵尸回收，而 runner 会起子进程。
        "--init",
        # 运行时不联网，也就不许在运行时拉镜像。
        "--pull=never",
        f"--name=op-{binding.task_id}",
        f"--label=operator.task={binding.task_id}",
        "--network=none",
        "--read-only",
        f"--tmpfs={DST_TMP}:rw,size={profile.tmpfs_bytes},mode=1777",
        "--ipc=private",
        f"--shm-size={profile.shm_bytes}",
        # 采集 profile 需要计数器权限，因此容器以 root + SYS_ADMIN 起；候选在入口里
        # 降到 61001 并把能力边界集清空（§5.8 / §15.13）。非采集 profile 一个 capability
        # 都不给，连 `--user` 都是显式非零。
        *(["--cap-add=SYS_ADMIN"] if binding.collector else ["--cap-drop=ALL"]),
        "--security-opt=no-new-privileges",
        *([] if binding.collector else [f"--user={profile.uid}:{profile.gid}"]),
        f"--pids-limit={profile.pids}",
        # memory-swap 与 memory 相等 = 不用 swap；比较的双方都在上限之内。
        f"--memory={profile.memory_bytes}",
        f"--memory-swap={profile.memory_bytes}",
        f"--cpuset-cpus={profile.cpuset}",
        f"--ulimit=fsize={profile.file_size_bytes}",
        f"--ulimit=nofile={profile.nofile}",
        "--env=HOME=" + DST_HOME,
        # PATH 由参数唯一决定：装了运行负载就必须让 `python` 解析到那份 venv，
        # 否则容器会静默用镜像自带的解释器 —— 那不是被校准过的那个（§5.1）。
        # PATH 顺序：运行负载 → 采集器工具 → 系统。采集 profile 下 `ncu` 必须解析得到，
        # 否则容器一启动就 `exec: ncu: not found`（2026-11-27 实测，现象是「自检帧缺失」）。
        "--env=PATH=" + (
            (f"{binding.runtime_dir}/{RUNTIME_VENV_SUBDIR}/bin:" if binding.runtime_dir else "")
            + (f"{binding.ncu_dir}/bin:" if binding.collector and binding.ncu_dir else "")
            + BASE_PATH),
        "--env=PYTHONDONTWRITEBYTECODE=1",
        # 采集 profile 下载荷**不走 stdin**：ncu 不会把 stdin 透传给被采集进程
        # （2026-11-27 实测：entry 立刻读到 EOF、退 1、没有结果帧）。改由启动器把载荷
        # 写成文件，入口从文件读。
        *([f"--env=OPERATOR_AGENT_PAYLOAD_FILE={DST_OUT}/.payload.json"]
          if binding.collector else []),
        f"--env=TRITON_CACHE_DIR={DST_HOME}/.triton",
        f"--env=TORCH_EXTENSIONS_DIR={DST_HOME}/.torch_extensions",
    ]
    # 设备写法按运行时分开：Docker 用 --gpus，Podman 走 CDI 的 --device。
    if profile.profile == PROFILE_DOCKER:
        args.append(f"--gpus=device={binding.gpu_uuid}")
    else:
        args.append(f"--device=nvidia.com/gpu={binding.gpu_uuid}")
    for source, dst, mode in bind_mounts(binding):
        spec = f"--mount=type=bind,src={source},dst={dst}"
        if mode == "ro":
            spec += ",readonly"
        args.append(spec)
    # 不加 --rm：退出后由启动器读状态、写回执，再删容器。
    if binding.collector:
        # ncu 是父进程（root，拿计数器），入口是它的子进程并在启动时降到候选身份。
        args.extend([profile.image, "sh", "-c"])
        # `-o` 落一份 .ncu-rep 到可写目录：CSV 混在被采集进程的 stdout 里，而 stdout
        # 是协议流 —— 报告必须另走文件，再由启动器在宿主上重导出（§5.8）。
        args.append("exec ncu --target-processes all --csv --page raw "
                    f"-o {DST_OUT}/report "
                    f"python -I {DST_RUNNER}/sandbox_entry.py "
                    f"--drop-to {profile.uid}:{profile.gid}")
        return tuple(args)

    args.extend([profile.image, "python", "-I", f"{DST_RUNNER}/sandbox_entry.py"])
    if serve:
        # 常驻会话：把入口切到 --serve（自检帧之后交给 runner_server）。
        args.append("--serve")
    return tuple(args)


def expectation_of(profile: SandboxProfile, binding: TaskBinding) -> Dict[str, Any]:
    """自检要比对的期望值。与 `run_args` 同源，避免「要求」和「校验」各写一份。"""
    return {
        "uid": profile.uid,
        "gid": profile.gid,
        "memory_bytes": profile.memory_bytes,
        "pids": profile.pids,
        "file_size_bytes": profile.file_size_bytes,
        "nofile": profile.nofile,
        # tmpfs 按挂载点给，而不是给一个总数：自检要分别核对两个挂载的容量，
        # 而 `/tmp` 与 `/dev/shm` 的容量来源本来就不同（`--tmpfs` 与 `--shm-size`）。
        "tmpfs": {DST_TMP: profile.tmpfs_bytes, DST_SHM: profile.shm_bytes},
        "cpuset": sorted(parse_cpuset(profile.cpuset)),
        "gpu_uuid": binding.gpu_uuid,
        "runner_dst": DST_RUNNER,
        "mounts": mount_allowlist(binding),
        "mount_sources": {dst: src for src, dst, _mode in bind_mounts(binding)},
        # 采集 profile 的期望值不同：容器以 root 起、有 SYS_ADMIN，候选在入口内降权。
        # 自检读数**不变**（uid/gid 61001、caps 全 0）—— 那正是这套设计的要点。
        "collector": binding.collector,
        "mount_dirs": list(MOUNT_DIRS),
        "mount_file_prefixes": list(MOUNT_FILE_PREFIXES),
        "mount_exact": list(MOUNT_EXACT),
    }