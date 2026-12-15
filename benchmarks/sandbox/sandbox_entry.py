"""容器内的可信入口 —— 先封存自检，再收任务，最后报结果。

它只在容器里跑，由启动器（`sandbox_launch.py`）通过 `python -I` 拉起。整条协议是
两个方向上的带长度前缀帧（`execute/sandbox/framing.py`，部署到远端后是同级的
`sandbox_framing.py`）：

    容器 → 启动器   selfcheck 帧       ← 加载候选**之前**采集
    启动器 → 容器   任务 JSON（一行）
    容器 → 启动器   result 帧

三段之间有两条硬纪律，都是为了「候选碰不到判据」这件事：

1. **自检在候选之前采集，而且先发再收。** 任务载荷在启动器手里，入口在发出自检
   帧并封存成功之前拿不到候选源码、也读不到旧缓存 —— 于是自检读数不是候选的
   作业，而是入口自己的观测。
2. **候选取到控制权之后，协议 fd 不再暴露在候选能顺手写的地方。** 入口启动时把
   真 stdout 复制到一个私有 fd，随后把 fd 1 接到 `/dev/null`：候选的 `print` 不会
   混进协议流，也不会顶掉结果帧。写完结果帧立刻 `os._exit()` —— 走正常退出会让
   `atexit` 处理器在结果之后继续往流里写东西，而「取最后一个 JSON 行」的读法
   （`remote_executor._ssh_exec_json` 就是倒序扫描）会读到那个伪造行。

⚠️ 这一层**不**解决同进程伪造。候选与 `run_action` 仍在同一个进程里，它可以在
自己跑的时候往任何 fd 写一个格式正确的 result 帧，`os._exit` 只挡得住退出阶段。
回执里 `judge_isolated=false` / `result_origin=in_container_self_reported` 就是对
这条限制的记账，真正的修法是设计第三步（判卷与候选分进程）。

本模块不 import 仓库里任何东西：它作为裸模块部署到 GPU 主机，`run_kernel` 是它的
同级模块（与 `runner_server.py` 的处置相同）。
"""
from __future__ import annotations


import errno
import json
import os
import resource
import socket
import subprocess
import sys
import traceback

#: 不写 `.pyc`：runner 目录在产线是**只读挂载**，而启动器/入口以 root 跑时
#: Python 仍会尝试在模块旁边建 `__pycache__` —— 2026-11-26 在 H20 上确实建出来了。
#: 写失败本身无害，但它把「只读目录被写过」这件事变得难以解释，且留下的 pyc 会
#: 在下次部署时和源码版本对不上。在 import 兄弟模块之前就关掉。
sys.dont_write_bytecode = True

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:                                   # 部署到远端后是同级裸模块
    import sandbox_framing as framing
except ImportError:                    # 仓库内
    from benchmarks.sandbox import framing

#: 根挂载试写用的目录。**必须在根挂载上、且 DAC 允许候选写入**，写它得到 `EROFS`
#: 才说明根文件系统只读。默认 `/var/tmp`：FHS 保证存在、权限 1777、且默认落在根
#: 挂载上，所以镜像不需要预置任何东西。
#:
#: 不用 `/tmp`：它通常是独立的 tmpfs，写进去必然成功，试不出东西。反过来说，如果
#: 某个镜像把 `/var/tmp` 也挂成了 tmpfs，试写会返回 `OK` 而整次执行被拒 —— 这个方向
#: 是对的（宁可拒判），届时用 `OPERATOR_SANDBOX_ROOTFS_PROBE` 换一个目录。
ROOTFS_PROBE_DIR = os.environ.get("OPERATOR_SANDBOX_ROOTFS_PROBE") or "/var/tmp"

PROC_STATUS = "/proc/self/status"
MOUNTINFO = "/proc/self/mountinfo"
CGROUP_ROOT = "/sys/fs/cgroup"

#: 外连探针的目标。TEST-NET-1（RFC 5737），不该被路由到任何真实主机。
NET_PROBE = ("192.0.2.1", 9)
NET_PROBE_TIMEOUT = 1.5

#: 依赖运行时注入、但容器内一定读得到的工具。缺席即该项拒判，不猜。
NVIDIA_SMI = "nvidia-smi"

_STDIN = 0


#: `prctl(PR_CAPBSET_DROP, cap)`。丢边界集要先于 setuid，而且 **CAP_SETPCAP 必须最后丢** ——
#: 丢了它就再也丢不了别人。
PR_CAPBSET_DROP = 24
CAP_SETPCAP = 8


def drop_privileges(uid: int, gid: int) -> dict:
    """降到候选身份，并把能力**边界集**清空。

    为什么非要清边界集：`SETUID` 只清有效/许可集，**不动边界集**。NCU 采集时容器要以 root
    + `SYS_ADMIN` 启动（计数器权限，§5.8），如果只 setuid，边界集里那个 SYS_ADMIN 还在 ——
    「以后还能拿回来」和「现在没有」在安全上不是一回事，而 §5.9 的自检要的是后者。

    顺序也不能反：清边界集需要 CAP_SETPCAP，所以它在最后一步才被丢掉。
    """
    import ctypes
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    skipped = []
    for cap in [c for c in range(64) if c != CAP_SETPCAP] + [CAP_SETPCAP]:
        if libc.prctl(PR_CAPBSET_DROP, ctypes.c_ulong(cap), 0, 0, 0) != 0:
            skipped.append(cap)          # EINVAL = 该编号不存在，正常
    os.setgroups([])
    os.setgid(gid)
    os.setuid(uid)
    return {"skipped_cap_numbers": len(skipped)}


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


# ── 逐项采集：都是纯函数收文本，便于在没有容器的机器上测 ──────────────
def parse_proc_status(text: str) -> dict:
    """`/proc/self/status` 里自检要用的四个值。

    `CapBnd` 与 `CapEff` 一起要：只查有效集时，边界集非空就意味着一个 setuid
    程序能把权限拿回来，而读数看上去仍然是 0。
    """
    wanted = {"CapEff": "cap_eff", "CapBnd": "cap_bnd",
              "NoNewPrivs": "no_new_privs", "Seccomp": "seccomp"}
    out = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if not sep or key not in wanted:
            continue
        value = value.strip()
        try:
            # CapEff/CapBnd 是十六进制位图，其余是十进制。
            out[wanted[key]] = int(value, 16) if key.startswith("Cap") else int(value)
        except ValueError:
            continue
    return out


def parse_mountinfo(text: str) -> dict:
    """`/proc/self/mountinfo` → {挂载点: {"ro": bool, "src": str}}。

    只读判据取**每挂载**选项（第 6 段）里的 `ro`：绑定挂载的只读是 per-mount
    标志，不是超级块属性，所以不去看 `-` 之后的超级块选项。`src` 取第 4 段的
    `root=` —— 绑定挂载上它就是宿主源路径，这是「来源被替换」唯一可核的证据。
    """
    mounts = {}
    for line in text.splitlines():
        left, sep, right = line.partition(" - ")
        fields = left.split()
        if not sep or len(fields) < 6:
            continue
        root, mountpoint, options = fields[3], fields[4], fields[5]
        mounts[mountpoint] = {"ro": "ro" in options.split(","), "src": root}
    return mounts


def rootfs_write_probe(probe_dir: str = ROOTFS_PROBE_DIR) -> str:
    """在根挂载上试写一次，返回 errno 名字或 `OK`。

    不用 `statvfs` 的只读标志：那读的是文件系统属性，不是这一次能不能写。
    `ENOENT`（镜像里没有这个目录）与 `EACCES`（属主不对）都**不是**「只读」，
    它们表示这个探针没跑成 —— 判读侧把它们一律当作未证实。
    """
    target = os.path.join(probe_dir, ".probe-%d" % os.getpid())
    try:
        handle = os.open(target, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
    except OSError as error:
        return errno.errorcode.get(error.errno, "E%d" % (error.errno or 0))
    try:
        os.close(handle)
    finally:
        try:
            os.unlink(target)
        except OSError:
            pass
    return "OK"


def network_probe(timeout: float = NET_PROBE_TIMEOUT) -> dict:
    """接口清单 + 一次外连尝试。

    超时也记 `unreachable`：判据是「连不上」，不是「路由表里没有这条路」。两者
    在回执里分开留档（`net_error`），因为「被丢弃」和「没有路由」在事后追责时
    不是同一件事。
    """
    try:
        interfaces = sorted(name for _index, name in socket.if_nameindex())
    except OSError:
        interfaces = []
    outcome, detail = "unreachable", ""
    handle = None
    try:
        handle = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        handle.settimeout(timeout)
        handle.connect(NET_PROBE)
        outcome, detail = "reached", ""
    except OSError as error:
        detail = errno.errorcode.get(error.errno, type(error).__name__)
    finally:
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
    return {"net_external": outcome, "net_error": detail, "net_interfaces": interfaces}


def _cgroup_value(names) -> tuple:
    """读一个 cgroup 限额，v2 优先、v1 兜底。返回 (值, 来源文件名)。"""
    for name in names:
        path = os.path.join(CGROUP_ROOT, *name.split("/"))
        try:
            text = _read_text(path).strip()
        except OSError:
            continue
        if text == "max":
            continue
        try:
            return int(text), name
        except ValueError:
            continue
    return None, ""


def collect_limits() -> dict:
    """cgroup / rlimit / tmpfs 容量 / CPU 亲和性。"""
    out = {}
    memory, memory_src = _cgroup_value(("memory.max", "memory/memory.limit_in_bytes"))
    if memory is not None:
        out["cgroup"] = {"memory_max": memory}
    pids, pids_src = _cgroup_value(("pids.max", "pids/pids.max"))
    if pids is not None:
        out.setdefault("cgroup", {})["pids_max"] = pids
    if memory_src or pids_src:
        out.setdefault("cgroup", {})["source"] = ",".join(x for x in (memory_src, pids_src) if x)

    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    out["rlimit"] = {"file_size": _limit(soft), "file_size_hard": _limit(hard)}
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    out["rlimit"].update({"nofile": _limit(soft), "nofile_hard": _limit(hard)})

    tmpfs = {}
    for path in ("/tmp", "/dev/shm"):
        try:
            stats = os.statvfs(path)
        except OSError:
            continue
        tmpfs[path] = stats.f_blocks * stats.f_frsize
    if tmpfs:
        out["tmpfs"] = tmpfs

    try:
        out["cpuset"] = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    return out


def _limit(value) -> int:
    """`RLIM_INFINITY` 是一个巨大的哨兵值；照原样报出去，不折成 -1 或 0。"""
    return int(value) if value is not None else -1


def gpu_identity() -> dict:
    """容器可见卡的张数与物理 UUID。

    用 `nvidia-smi` 而不是 `torch.cuda`：自检发生在候选之前，为了报一个 UUID
    付 `import torch` 的一秒多不划算，而选卡判据（§5.4）要的是物理 UUID，
    `nvidia-smi` 直接给。
    """
    done = subprocess.run([NVIDIA_SMI, "--query-gpu=uuid", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=30)
    if done.returncode != 0:
        raise RuntimeError(f"{NVIDIA_SMI} 退出码 {done.returncode}: "
                           f"{(done.stderr or '').strip()[:200]}")
    uuids = [line.strip() for line in done.stdout.splitlines() if line.strip()]
    return {"gpu_count": len(uuids), "gpu_uuid": uuids[0] if uuids else ""}


def read_proc_status() -> dict:
    """`/proc/self/status` → 四个读数。

    单独成一个函数而不是内联 lambda：采集失败时错误里要出现**能搜的名字**，
    否则日志里只有 `<lambda>`，等于没报。
    """
    return parse_proc_status(_read_text(PROC_STATUS))


def home_ssh_present() -> bool:
    home = os.environ.get("HOME", "")
    if not home:
        raise RuntimeError("HOME 未设置: 无法核对任务 home")
    return os.path.exists(os.path.join(home, ".ssh"))


def collect() -> dict:
    """全部读数。任何一项抛异常就**不写那个键**，并记进 `errors`。

    缺键在判读侧等价于「没观测到」，不是「没超限」—— 所以这里不做默认值兜底。
    """
    record, errors = {}, []

    def guard(name, probe, *args):
        try:
            return probe(*args)
        except Exception as error:                      # noqa: BLE001 - 每一项独立失败
            errors.append(f"{name}: {type(error).__name__}: {error}")
            return None

    def value(key, probe, *args):
        """一个读数 → 一个同名键。`None` 表示采集失败，**不写键**。"""
        got = guard(key, probe, *args)
        if got is not None:
            record[key] = got

    def merge(probe, *args):
        """一个探测器返回若干个具名读数 → 逐个并进 record。

        这个区分不是洁癖：`parse_mountinfo` 返回的是**按挂载点作键的字典**，被当成
        「若干具名读数」并进顶层，就得到 `{"/": {...}, "cap_eff": 0, ...}` 这种帧 ——
        自检帧看着有内容，`mounts` 一项却是缺读数（2026-11-26 在 H20 上真踩到）。
        """
        got = guard(probe.__name__, probe, *args)
        if isinstance(got, dict):
            record.update(got)
        elif got is not None:
            errors.append(f"{probe.__name__}: 期望字典，得到 {type(got).__name__}")

    value("uid", os.geteuid)
    value("gid", os.getegid)
    merge(read_proc_status)
    value("rootfs_write", rootfs_write_probe)
    value("mounts", lambda: parse_mountinfo(_read_text(MOUNTINFO)))
    value("home_ssh_present", home_ssh_present)
    merge(network_probe)
    merge(collect_limits)
    merge(gpu_identity)
    if errors:
        record["errors"] = errors
    return record


# ── 协议 ──────────────────────────────────────────────────────
def _write_frames(fd: int, kind: str, obj) -> None:
    """一帧一次 `os.write`：不经过 Python 的缓冲层，也就没有「忘了 flush」这一步。"""
    data = framing.encode(kind, obj)
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def read_task(stream, limit: int = 1 << 24) -> dict:
    """从 stdin 读一行 JSON。按行而非读到 EOF：容器 stdin 在任务之后并不关闭。"""
    total = 0
    while True:
        line = stream.readline()
        if not line:
            raise EOFError("任务载荷之前 stdin 就结束了")
        total += len(line)
        if total > limit:
            raise ValueError(f"任务载荷超过 {limit} 字节")
        text = line.strip()
        if not text:
            continue
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError("任务载荷不是 JSON 对象")
        return payload


def main() -> int:
    # `--selfcheck-only`：只采集并输出一帧，不接任务、不跑候选。
    # 给验收探针与「先单独验一版镜像」用 —— 它是同一份采集代码的另一个入口，
    # 不是第二份实现（两份实现会在真机上悄悄分开）。
    # `--serve`：常驻会话。自检帧之后**不**接一次性任务，而是把进程交给
    # `runner_server`（它才是 `cuda_calibration_probe` 这类服务专属动作的家）。
    #
    # 这里刻意**不**把 fd 1 接到 /dev/null：会话的协议行与自检帧走同一条流，而
    # `runner_server` 自己的 stdout 纪律（处理期间把 `sys.stdout` 换成 stderr）
    # 本来就是为这一条准备的。一次性路径的「候选 print 进不了协议流」在这个模式下
    # 不成立 —— 那是第三步（判卷与候选分进程）要解决的问题，回执里
    # `judge_isolated=false` 就是对它的记账。
    # `--drop-to uid:gid`：容器以 root 启动（NCU 需要 SYS_ADMIN）时，入口在这里降到候选身份。
    # 必须在采集**之前**做 —— 自检读数要是候选身份的，不是 root 的。
    if "--drop-to" in sys.argv:
        spec = sys.argv[sys.argv.index("--drop-to") + 1]
        uid_text, _, gid_text = spec.partition(":")
        try:
            drop_privileges(int(uid_text), int(gid_text))
        except (ValueError, OSError) as error:
            os.write(2, f"drop_privileges failed: {error}\n".encode())
            return 3

    if len(sys.argv) > 1 and sys.argv[1] == "--serve":
        os.write(1, framing.encode(framing.KIND_SELFCHECK, collect()))
        import runner_server                            # noqa: PLC0415 - 同级裸模块
        return runner_server.main()

    if len(sys.argv) > 1 and sys.argv[1] == "--selfcheck-only":
        os.write(1, framing.encode(framing.KIND_SELFCHECK, collect()))
        return 0

    # 1) 协议 fd 私有一份，然后把 fd 1 堵掉：候选的 print 混不进协议流。
    channel = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.close(devnull)

    # 2) 采集并先发。此时任务载荷还在启动器手里。
    _write_frames(channel, framing.KIND_SELFCHECK, collect())

    # 3) 等放行。采集 profile 下载荷在文件里（stdin 经 ncu 不可靠）。
    payload_file = os.environ.get("OPERATOR_AGENT_PAYLOAD_FILE", "")
    if payload_file:
        with open(payload_file, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("载荷文件不是 JSON 对象")
    else:
        payload = read_task(sys.stdin)

    # 4) 跑，然后把结果编帧交回去，立刻退出（跳过 atexit 与 CUDA 拆除）。
    status = 0
    try:
        import run_kernel                              # noqa: PLC0415 - 与 runner_server 同处置
        result = run_kernel.run_action(payload)
        if not isinstance(result, dict):
            raise TypeError(f"run_action 返回了非载荷: {type(result).__name__}")
    except BaseException as error:                     # noqa: BLE001 - 兜底要如实上报
        status = 1
        result = {"success": False, "error": f"{type(error).__name__}: {error}",
                  "traceback": traceback.format_exc()[-4000:]}
    try:
        _write_frames(channel, framing.KIND_RESULT, result)
    finally:
        os._exit(status)                               # noqa: SLF001 - 见模块说明第 2 条


if __name__ == "__main__":
    sys.exit(main())