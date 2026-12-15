"""宿主侧启动器 —— 只认任务协议，不接受宿主命令。

它由 SSH 强制命令（`authorized_keys` 的 `command=`）拉起来，跑在 GPU 主机的宿主上，
**不执行候选代码**，只做四件事：构造容器参数、执行握手、封存回执、回收容器。

握手与它为什么长这样（设计 §5.9）：

    启动器                                   容器（sandbox_entry.py）
      │  spawn（--user 非零、无网络、只读根）
      ├──────────────────────────────────────►│
      │◄───────── selfcheck 帧（加载候选前）────┤
      │  判读 + 核对容器配置 + 写 receipts/       │
      ├───────── 任务 JSON ────────────────────►│
      │◄───────── result 帧 ────────────────────┤
      │  读容器状态 → 合成回执 → 停/删容器         │

三条不许省掉的顺序：
1. **任务在封存之后才发。** 先发任务等于让候选有机会在自检之前动手。
2. **封存失败就不发任务。** `receipts/` 写不进去时，「回执已存在」这句话是假的。
3. **结果与回执分开记账。** 结果来自容器（候选侧），回执来自这里。回执里
   `result_origin` / `judge_isolated` 把这件事写死，消费方不许把两者混为一谈。

`docker inspect` 的两半用途要分开：`Config`/`HostConfig` 核对的是**请求的**配置
（这是「要求」，由启动器核对），`State` 记的是**结果**。两者都不是「执行期间的强制
证据」—— 那份证据是自检帧，而自检帧只覆盖执行前。

本模块不 import 仓库里任何东西（它作为裸模块部署到 GPU 主机）。
"""
from __future__ import annotations


import errno
import fcntl
import hashlib
import json
import os
import select
import subprocess
import sys
import threading
import time
import uuid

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
    import sandbox_profile as profile_mod
    import sandbox_selfcheck as selfcheck
except ImportError:                    # 仓库内
    from benchmarks.sandbox import framing, profile as profile_mod, selfcheck

#: 回执状态：这一次执行**有没有资格**产生判定。
STATE_ENFORCED = "enforced"
STATE_NOT_ENFORCED = "sandbox_not_enforced"
STATE_UNAVAILABLE = "sandbox_unavailable"
STATE_BUSY = "gpu_busy"
STATES = (STATE_ENFORCED, STATE_NOT_ENFORCED, STATE_UNAVAILABLE, STATE_BUSY)

#: 请求里允许出现的键。多一个就拒 —— 调用方无权指定宿主命令、挂载或运行参数。
REQUEST_KEYS = ("action", "task_id", "gpu_uuid", "payload", "wall_seconds", "collector")
ACTION_ONCE = "once"
ACTION_SESSION = "session"
ACTION_RECEIPT = "receipt"
#: 只读自检：回答「我能不能接任务」与「现在有哪些卡」。**不起容器。**
#: 它取代了控制端过去用 `test -x` / `nvidia-smi` 直接问宿主的两件事 —— 受强制命令
#: 约束的入口不许调用方发宿主命令，这两件事只能由启动器自己答（§4.2）。
ACTION_READY = "ready"
#: NCU 采集。与 `once` 走同一套握手，只有容器参数不同：以 root + SYS_ADMIN 起，
#: 候选在入口里降权（§5.8：额外权限只给与候选分离的采集组件）。
ACTION_NCU = "ncu"
ACTIONS = (ACTION_ONCE, ACTION_SESSION, ACTION_RECEIPT, ACTION_READY, ACTION_NCU)
#: 需要起容器的那两个。
RUNNING_ACTIONS = (ACTION_ONCE, ACTION_SESSION, ACTION_NCU)
#: 自带 payload 的：一次性与 NCU。会话的请求走的是**放行之后的流**，它本身不带载荷。
PAYLOAD_ACTIONS = (ACTION_ONCE, ACTION_NCU)

#: 宿主上的选卡工具。**启动器自己调**：受强制命令约束后控制端问不了宿主（§4.2）。
NVIDIA_SMI = "nvidia-smi"

DEFAULT_SELFCHECK_TIMEOUT = 180.0
DEFAULT_WALL_SECONDS = 1800.0
MAX_WALL_SECONDS = 3600.0


class LaunchError(RuntimeError):
    """带闭合状态码的拒绝。调用方按 `state` 分支，不按文本分支。"""

    def __init__(self, state: str, reason: str, enforcement=None):
        if state not in STATES:
            raise ValueError(f"未知状态: {state!r}")
        self.state = state
        self.reason = reason
        # 逐项读数要跟着拒绝一起走：只有「自检未全部成立: mounts」这种消息，
        # 现场只能重跑一遍才知道是哪一项、读数是什么（2026-11-27 实测的教训）。
        self.enforcement = list(enforcement or ())
        super().__init__(f"{state}: {reason}")


class FrameMissing(RuntimeError):
    """该来的帧没来（超时、EOF）。**它本身不是状态**：状态由所处的阶段决定 ——
    自检帧缺失是「没证实隔离」，结果帧缺失是「隔离成立了但没有结果」，两件事。"""


# ── 请求与配置 ────────────────────────────────────────────────
def validate_request(request) -> dict:
    """校验结构，不接受未知键。返回规范化后的请求。"""
    if not isinstance(request, dict):
        raise LaunchError(STATE_UNAVAILABLE, "请求不是 JSON 对象")
    unknown = sorted(set(request) - set(REQUEST_KEYS))
    if unknown:
        # 「顺手多传一个 mounts」是这类入口最典型的越权尝试。
        raise LaunchError(STATE_UNAVAILABLE, f"未允许的请求键: {unknown}")
    action = request.get("action")
    if action not in ACTIONS:
        raise LaunchError(STATE_UNAVAILABLE, f"未允许的 action: {action!r}")
    payload = request.get("payload")
    if action in PAYLOAD_ACTIONS and not isinstance(payload, dict):
        raise LaunchError(STATE_UNAVAILABLE, "payload 不是 JSON 对象")
    if action == ACTION_RECEIPT and not str(request.get("task_id") or ""):
        raise LaunchError(STATE_UNAVAILABLE, "receipt 需要 task_id")
    wall = request.get("wall_seconds") or DEFAULT_WALL_SECONDS
    if not isinstance(wall, (int, float)) or isinstance(wall, bool) or wall <= 0:
        raise LaunchError(STATE_UNAVAILABLE, f"wall_seconds 非法: {wall!r}")
    collector = request.get("collector")
    if collector not in (None, True, False):
        raise LaunchError(STATE_UNAVAILABLE, f"collector 只能是布尔: {collector!r}")
    if action == ACTION_NCU and collector is not True:
        raise LaunchError(STATE_UNAVAILABLE, "ncu 动作必须显式声明 collector=true")
    return {
        "action": action,
        "task_id": str(request.get("task_id") or ""),
        "gpu_uuid": str(request.get("gpu_uuid") or ""),
        "payload": payload,
        "wall_seconds": min(float(wall), MAX_WALL_SECONDS),
        "collector": bool(collector),
    }


def load_config(path: str) -> dict:
    """读管理员部署的配置：profile 与目录。**不从请求里取任何路径。**"""
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise LaunchError(STATE_UNAVAILABLE, "配置文件不是 JSON 对象")
    work_dir = raw.get("work_dir")
    if not isinstance(work_dir, str) or not work_dir.startswith("/"):
        raise LaunchError(STATE_UNAVAILABLE, "work_dir 必须是绝对路径")
    profile = profile_mod.SandboxProfile.from_mapping(raw.get("profile") or {})
    return {
        "work_dir": work_dir,
        "profile": profile,
        "receipts_dir": raw.get("receipts_dir") or os.path.join(work_dir, "receipts"),
        "leases_dir": raw.get("leases_dir") or os.path.join(work_dir, "leases"),
        "runner_dir": raw.get("runner_dir") or os.path.join(work_dir, "runner"),
        # 只读运行负载（torch/triton 的 venv，见 §5.1）。空 = 用镜像自带的解释器。
        "runtime_dir": raw.get("runtime_dir") or os.path.join(work_dir, "runtime"),
        # 采集器要用的 CUDA Toolkit（里面有 ncu）。只在 collector 请求里挂载。
        "ncu_dir": raw.get("ncu_dir") or "",
        "selfcheck_timeout": float(raw.get("selfcheck_timeout") or DEFAULT_SELFCHECK_TIMEOUT),
        "max_wall_seconds": float(raw.get("max_wall_seconds") or MAX_WALL_SECONDS),
    }


def binding_for(request: dict, config: dict) -> profile_mod.TaskBinding:
    """任务目录由启动器自己算；任务号只做合法性校验，不拼路径。"""
    task_id = request["task_id"] or ("auto-" + uuid.uuid4().hex[:12])
    base = os.path.join(config["work_dir"], "task-" + task_id)

    def source(path: str) -> str:
        """绑定源一律 resolve 符号链接。

        容器里 mountinfo 的 `root=` 是**解析后**的路径：`/usr/local/cuda` 是符号链接，
        指向 `/usr/local/cuda-13.0`，docker 按后者挂载，于是按原值比对必然判成
        「来源可疑」（2026-11-27 实测）。解析一次，两边说的是同一个路径。
        """
        return os.path.realpath(path) if path else ""

    return profile_mod.TaskBinding(
        task_id=task_id,
        gpu_uuid=request["gpu_uuid"],
        runner_dir=source(config["runner_dir"]),
        home_dir=source(os.path.join(base, "home")),
        out_dir=source(os.path.join(base, "out")),
        runtime_dir=source(config.get("runtime_dir") or ""),
        collector=bool(request.get("collector")),
        ncu_dir=source(config.get("ncu_dir") or ""),
    )


def prepare_task_dirs(binding, uid: int, gid: int, chown=os.chown) -> list:
    """建 `home/` 与 `out/` 并交给候选身份。返回实际创建出来的目录。"""
    created = []
    for path in (binding.home_dir, binding.out_dir):
        if not os.path.isdir(path):
            os.makedirs(path, mode=0o700, exist_ok=True)
            created.append(path)
        chown(path, uid, gid)
        os.chmod(path, 0o700)
    return created


class LeaseLock:
    """每张卡一把 `flock`，拿不到就是 `gpu_busy`。

    这是**入场券**，不是声明：`gpu_claim.py` 那份声明是观测面（别人要能找到），
    拿不到锁也照跑；这里拿不到就不启动容器。
    """

    def __init__(self, leases_dir: str, gpu_uuid: str):
        self.path = os.path.join(leases_dir, f"{gpu_uuid}.lock")
        self._handle = None

    def acquire(self) -> "LeaseLock":
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        handle = open(self.path, "a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            handle.close()
            if error.errno in (errno.EACCES, errno.EAGAIN):
                raise LaunchError(STATE_BUSY,
                                  f"卡 {os.path.basename(self.path)} 已被占用") from None
            raise
        self._handle = handle
        return self

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False


# ── 运行时 ────────────────────────────────────────────────────
class ContainerRuntime:
    """执行侧运行时。`spawn` 是唯一可替换点（单测注入假运行时，不需要 docker）。"""

    def spawn(self, args):
        return subprocess.Popen(list(args), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                bufsize=0, close_fds=True)

    def inspect(self, name: str) -> dict:
        done = subprocess.run([self._binary(), "inspect", name],
                              capture_output=True, text=True, timeout=60)
        if done.returncode != 0:
            return {}
        try:
            data = json.loads(done.stdout)
        except json.JSONDecodeError:
            return {}
        return data[0] if isinstance(data, list) and data else {}

    def stop(self, name: str, grace: int = 10, running=None) -> dict:
        """停、杀、删三步。`running=False` 时跳过前两步。

        跳过不是省事：容器自己正常退出之后 `docker kill` 会返回非 0，回执里写个
        `kill: 1` 会被读成「清理失败」。2026-11-26 在 H20 上就是这样 —— 实际情况是
        `already_exited`。
        """
        codes = {"already_exited": running is False}
        steps = [["stop", "-t", str(grace), name], ["kill", name]] if running is not False else []
        for argv in (*steps, ["rm", "-f", name]):
            try:
                done = subprocess.run([self._binary(), *argv], capture_output=True,
                                      text=True, timeout=grace + 60)
                codes[argv[0]] = done.returncode
            except (OSError, subprocess.SubprocessError):
                codes[argv[0]] = "unknown"
        return codes

    def _binary(self) -> str:
        return os.environ.get("OPERATOR_AGENT_CONTAINER_RUNTIME", "docker")


def config_mismatches(inspected: dict, profile, binding) -> list:
    """把 `docker inspect` 里**请求的**配置与 profile 逐项核对。

    这一半验的是「要求」：容器确实被这样要求了。它证明不了执行期间仍然如此 ——
    那是自检帧的事，而自检帧只覆盖执行前。两者合起来才是 §5.9 的回执。
    """
    inspected = inspected or {}
    host = inspected.get("HostConfig") or {}
    cfg = inspected.get("Config") or {}
    def caps(values) -> tuple:
        """能力名归一化：`--cap-add=SYS_ADMIN` 在 inspect 里是 `CAP_SYS_ADMIN`。"""
        return tuple(sorted(str(item).removeprefix("CAP_") for item in (values or ())))

    collector = bool(getattr(binding, "collector", False))
    checks = (
        # 采集 profile 以 root 起、带 SYS_ADMIN；候选在入口里降到非特权身份，
        # 所以「自检读数」不变，变的只是容器**启动时**的配置。
        ("user", cfg.get("User") or "", "" if collector else f"{profile.uid}:{profile.gid}"),
        ("cap_add", caps(host.get("CapAdd")),
         ("SYS_ADMIN",) if collector else ()),
        ("network", host.get("NetworkMode"), "none"),
        ("readonly_rootfs", host.get("ReadonlyRootfs"), True),
        ("cap_drop_all", caps(host.get("CapDrop")), () if collector else ("ALL",)),
        ("pids_limit", host.get("PidsLimit"), profile.pids),
        ("memory", host.get("Memory"), profile.memory_bytes),
        ("memory_swap", host.get("MemorySwap"), profile.memory_bytes),
        # 键名是 `CpusetCpus`，不是 `CpuSetCpus` —— 2026-11-26 在 H20（docker 29.1.3）
        # 实测：写成后者读到的是 None，于是**每次执行都判「配置不符」**。两个都读，
        # 是因为这个拼写在不同版本上漂过。
        ("cpuset", str(host.get("CpusetCpus") or host.get("CpuSetCpus") or "").replace(" ", ""),
         profile.cpuset),
    )
    bad = [f"{name}: 要 {want!r} 实际 {got!r}"
           for name, got, want in checks if got != want]
    security = tuple(host.get("SecurityOpt") or ())
    if not any("no-new-privileges" in str(item) for item in security):
        bad.append(f"security: 缺 no-new-privileges（{security!r}）")
    labels = cfg.get("Labels") or {}
    if str(labels.get("operator.task", "")) != binding.task_id:
        bad.append(f"label: operator.task 不是 {binding.task_id!r}")

    # 绑定挂载的**绝对源路径**只有这一侧拿得到：容器内 mountinfo 的 `root=` 是设备
    # 相对路径（见 selfcheck._mounts 的说明），逐字比对只能在这里做。
    seen = {item.get("Destination"): item for item in inspected.get("Mounts") or []}
    for source, dst, mode in profile_mod.bind_mounts(binding):
        item = seen.get(dst) or {}
        if not item:
            bad.append(f"mount: 缺 {dst}")
            continue
        if item.get("Source") != source:
            bad.append(f"mount {dst}: 源是 {item.get('Source')!r}，要 {source!r}")
        if (item.get("RW") is True) != (mode == "rw"):
            bad.append(f"mount {dst}: RW={item.get('RW')!r}，要 {mode}")
    return bad


# ── 握手 ──────────────────────────────────────────────────────
class _StderrDrain(threading.Thread):
    """把容器 stderr 抽干。

    不抽的话，子进程会在写满 64 KiB 管道时**永久阻塞**，而现象是「自检帧一直不来」：
    会被归因成超时，查起来完全不指向真正的原因。
    """

    def __init__(self, pipe):
        super().__init__(daemon=True)
        self._pipe = pipe
        self.tail = []

    def run(self):
        try:
            for raw in self._pipe:
                self.tail.append(raw.decode("utf-8", "replace").rstrip()[:300])
                del self.tail[:-40]
        except (OSError, ValueError):
            pass


def _await_frame(process, seal, kind, deadline, stderr_tail) -> dict:
    """读流直到出现 `kind` 帧、或进程结束、或超时。取到过的帧不会再变。"""
    fd = process.stdout.fileno()
    while True:
        got = seal.first(kind)
        if got is not None:
            return got
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FrameMissing(kind, f"{kind} 帧超时（stderr 末尾: {list(stderr_tail)[-3:]}）")
        ready, _, _ = select.select([fd], [], [], min(0.2, remaining))
        if not ready:
            continue
        chunk = os.read(fd, 65536)
        if not chunk:
            # EOF 而没有帧 = 没有观测。这不是「通过了」。
            raise FrameMissing(kind, f"{kind} 帧缺失，容器输出已结束"
                                     f"（stderr 末尾: {list(stderr_tail)[-3:]}）")
        seal.feed(chunk)


def _seal_receipt(receipts_dir: str, task_id: str, record: dict) -> str:
    """**只写一次**的封存记录：`<task>.sealed.json`。

    为什么不用「临时名 + rename」：rename 会覆盖同名旧文件，于是「已封存」这句话
    在下次启动同一 task 时就变成假的 —— 而封存的意义正是「后来的写动不了它」。
    所以用 `os.link` 落盘（目标已存在即失败），失败就拒判，不覆盖。

    最终回执另存 `<task>.json`（`_write_final`）：它含有候选侧的结果，可以重写，
    也**必须**能重写 —— 但改写它不影响封存记录，两者不许合成一份。
    """
    os.makedirs(receipts_dir, exist_ok=True)
    path = os.path.join(receipts_dir, f"{task_id}.sealed.json")
    temporary = f"{path}.tmp-{os.getpid()}"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)          # 已存在 → FileExistsError，不覆盖
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass
    return path


def _write_final(receipts_dir: str, task_id: str, receipt: dict) -> str:
    os.makedirs(receipts_dir, exist_ok=True)
    path = os.path.join(receipts_dir, f"{task_id}.json")
    temporary = path + f".tmp-{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(receipt, handle, ensure_ascii=False, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.rename(temporary, path)
    return path


def _write_payload_file(binding, payload: dict) -> None:
    """采集 profile 的载荷落成文件：ncu 不会把 stdin 透传给被采集进程。"""
    path = os.path.join(binding.out_dir, ".payload.json")
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    os.rename(temporary, path)


def _send(process, payload: dict) -> None:
    """把任务写成一行。裸 fd 上 `write` 可以是**部分写**，必须循环；
    容器在自检之后立刻死掉时会拿到 `EPIPE`，那是「隔离成立但没有结果」，不是拒绝。"""
    data = memoryview(json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n")
    fd = process.stdin.fileno()
    while data:
        written = os.write(fd, data)
        data = data[written:]


def _stop_quietly(runtime, name: str) -> None:
    """任何非放行退出都要回收容器：I7 说的是「进程树被回收且可核对」。"""
    try:
        runtime.stop(name)
    except Exception:                                  # noqa: BLE001 - 收尾不许抛
        pass


def _collect_container_state(runtime, name: str, stderr) -> dict:
    state = runtime.inspect(name) or {}
    body = state.get("State") or {}
    return {
        # 读不到就记 unknown：「容器已退出」这句话没有承载物时不许说（§5.6）。
        "status": body.get("Status", "unknown"),
        "exit_code": body.get("ExitCode"),
        "oom_killed": body.get("OOMKilled"),
        # 容器 init 的宿主 PID：§5.6 说常驻会话的身份核对要从 `docker inspect`
        # 的 `State.Pid` 取，这里把它记进回执。
        "pid": body.get("Pid"),
        "started_at": body.get("StartedAt", ""),
        "finished_at": body.get("FinishedAt", ""),
        "stderr_tail": list(stderr.tail[-10:]) if stderr is not None else [],
    }


class _Opened:
    """一次「已放行」的容器：自检判过了、配置核对过了、封存记录落了盘。

    `run_once` 与 `run_session` 共用这一段 —— 两条路径的**门**必须完全相同，否则
    「一次性调用很安全、会话调用不安全」这种事会以两套代码的形式长期存在。
    """

    def __init__(self, process, seal, stderr, receipt, binding):
        self.process = process
        self.seal = seal
        self.stderr = stderr
        self.receipt = receipt
        self.binding = binding


def _open(request: dict, config: dict, runtime, clock) -> _Opened:
    """起容器 → 判自检 → 核对配置 → 封存。任何一步不成立就抛 `LaunchError`。

    调用方负责在 `finally` 里收容器（`_shutdown`），这里只做放行。
    """
    profile = config["profile"]
    binding = binding_for(request, config)
    expectation = profile_mod.expectation_of(profile, binding)
    name = "op-" + binding.task_id
    receipt = {
        "sandbox": {
            "state": STATE_UNAVAILABLE,
            "judge_isolated": False,
            "result_origin": "in_container_self_reported",
            "task_id": binding.task_id,
            "gpu_uuid": binding.gpu_uuid,
            "profile": profile.profile,
            "image": profile.image,
            "runtime_pin": getattr(profile, "runtime_pin", ""),
            "action": request["action"],
            "enforcement": [],
            # 采集 profile 的额外权限**必须进回执**：否则读的人分不出「这次跑过 ncu」
            # 与「普通任务」，也就看不见那个 SYS_ADMIN 存在过。
            **({"collector": {"cap_add": ["SYS_ADMIN"], "started_as": "root",
                              "dropped_to": f"{profile.uid}:{profile.gid}",
                              "ncu_dir": binding.ncu_dir}}
               if binding.collector else {}),
        },
        "result": None,
    }
    args = profile_mod.run_args(profile, binding,
                                serve=(request["action"] == ACTION_SESSION))
    receipt["sandbox"]["argv_digest"] = hashlib.sha256(
        "\0".join(args).encode("utf-8")).hexdigest()[:16]
    prepare_task_dirs(binding, profile.uid, profile.gid, chown=config.get("chown", os.chown))
    if binding.collector:
        _write_payload_file(binding, request.get("payload") or {})
    process = runtime.spawn(args)
    stderr = _StderrDrain(process.stderr)
    stderr.start()
    seal = framing.Seal()

    # ① 自检帧（加载候选之前采集）
    try:
        frame = _await_frame(process, seal, framing.KIND_SELFCHECK,
                             clock() + config["selfcheck_timeout"], stderr.tail)
    except FrameMissing as error:
        raise LaunchError(STATE_NOT_ENFORCED, str(error)) from None
    rows = selfcheck.judge(frame, expectation)
    receipt["sandbox"]["enforcement"] = [row.as_dict() for row in rows]
    receipt["sandbox"]["seal"] = seal.as_dict()
    if not selfcheck.fully_enforced(rows):
        raise LaunchError(STATE_NOT_ENFORCED,
                          "自检未全部成立: " + ",".join(selfcheck.not_enforced(rows)),
                          enforcement=[row.as_dict() for row in rows])

    # ② 核对请求的容器配置（这一半验的是「要求」，不是「执行期间」）
    mismatches = config_mismatches(runtime.inspect(name), profile, binding)
    if mismatches:
        raise LaunchError(STATE_NOT_ENFORCED,
                          "容器配置与 profile 不符: " + "; ".join(mismatches))

    # ③ 封存，成功之后才算放行
    receipt["sandbox"]["state"] = STATE_ENFORCED
    try:
        receipt["sandbox"]["receipt"] = _seal_receipt(
            config["receipts_dir"], binding.task_id, receipt["sandbox"])
    except OSError as error:
        raise LaunchError(STATE_NOT_ENFORCED, "回执封存失败: "
                          f"{type(error).__name__}: {error}") from None
    return _Opened(process, seal, stderr, receipt, binding)


def _shutdown(opened: _Opened, runtime, config) -> dict:
    """收尾：等进程退出、读容器状态、停删容器、写最终回执。"""
    process, name = opened.process, "op-" + opened.binding.task_id
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    receipt = opened.receipt
    receipt["sandbox"]["container"] = _collect_container_state(runtime, name, opened.stderr)
    still_running = receipt["sandbox"]["container"]["status"] in ("running", "created", "paused")
    receipt["sandbox"]["container"]["stopped"] = runtime.stop(name, running=still_running)
    if receipt["result"] is None and receipt["sandbox"]["action"] == "once":
        receipt["sandbox"]["run"] = receipt["sandbox"].get("run", "no_result")
    try:
        receipt["sandbox"]["final_receipt"] = _write_final(
            config["receipts_dir"], opened.binding.task_id, receipt)
    except OSError:
        receipt["sandbox"]["final_receipt"] = ""
    return receipt


def run_once(request: dict, config: dict, runtime=None, clock=time.monotonic) -> dict:
    """一次调用的全过程。返回回执（`sandbox` + `result`），业务拒绝不抛异常。"""
    runtime = runtime or ContainerRuntime()
    name = "op-" + (request.get("task_id") or "")
    opened = None
    try:
        opened = _open(request, config, runtime, clock)
        name = "op-" + opened.binding.task_id
        try:
            _send(opened.process, request["payload"])
        except (BrokenPipeError, OSError) as error:
            opened.receipt["sandbox"]["run"] = "send_failed"
            opened.receipt["sandbox"]["run_reason"] = f"{type(error).__name__}: {error}"
            return _shutdown(opened, runtime, config)
        # ④ 结果帧。这里缺帧**不**改变隔离状态：隔离已经成立，只是没拿到结果。
        try:
            opened.receipt["result"] = _await_frame(
                opened.process, opened.seal, framing.KIND_RESULT,
                clock() + request["wall_seconds"], opened.stderr.tail)
        except FrameMissing as error:
            opened.receipt["sandbox"]["run"] = "no_result"
            opened.receipt["sandbox"]["run_reason"] = str(error)
        return _shutdown(opened, runtime, config)
    except LaunchError as error:
        _stop_quietly(runtime, name)
        return _refusal(request, config, error)
    except profile_mod.ProfileIncomplete as error:
        return _refusal(request, config, LaunchError(STATE_UNAVAILABLE, str(error)))
    except FileNotFoundError as error:
        return _refusal(request, config,
                        LaunchError(STATE_UNAVAILABLE, f"运行时不可用: {error}"))
    finally:
        if opened is not None and opened.process.poll() is None:
            try:
                opened.process.terminate()
                opened.process.wait(timeout=10)
            except (OSError, subprocess.SubprocessError):
                pass


def _refusal(request: dict, config: dict, error: LaunchError) -> dict:
    profile = config["profile"]
    return {
        "sandbox": {"state": error.state, "reason": error.reason,
                    "action": request.get("action", ""),
                    "task_id": request.get("task_id", ""),
                    "judge_isolated": False,
                    "result_origin": "in_container_self_reported",
                    "profile": profile.profile, "image": profile.image,
                    "enforcement": getattr(error, "enforcement", [])},
        "result": None,
    }


# ── 常驻会话：封存之后做双向转发 ──────────────────────────────
def run_session(request: dict, config: dict, runtime=None, clock=time.monotonic,
                stdin_fd=None, stdout_fd=None) -> dict:
    """常驻会话。放行之后把容器的 stdin/stdout 与本端**逐字节对通**。

    为什么不是「把每个请求当一次性调用」：服务过程序要的是**同一个进程**里连续多次
    调用（`import torch` 与 CUDA 上下文只付一次），逐次起容器等于把会话的意义删掉。

    协议在这一层只有一处约定：放行之后先发**一行**头（`{"sandbox_session": {...}}`），
    之后 stdout 上就只有会话的字节，启动器不再往里写任何东西。最终回执走
    `action="receipt"` 单独取 —— 与转发流分开，免得两股字节互相污染。
    """
    runtime = runtime or ContainerRuntime()
    stdin_fd = sys.stdin.buffer.fileno() if stdin_fd is None else stdin_fd
    stdout_fd = 1 if stdout_fd is None else stdout_fd
    name = "op-" + (request.get("task_id") or "")
    opened = None
    try:
        opened = _open(request, config, runtime, clock)
        name = "op-" + opened.binding.task_id
        _write_json_line(stdout_fd, {"sandbox_session": opened.receipt["sandbox"]})
        reason = _relay(opened, stdin_fd, stdout_fd,
                        clock() + request["wall_seconds"], clock)
        opened.receipt["sandbox"]["session"] = {"end": reason}
        if reason == "client_eof":
            # 控制端收工之后**必须关掉容器的 stdin**：服务端靠 EOF 收尾，不关它就一直
            # 等在那里，而 `_shutdown` 会白等满 `wait(timeout)`。真机上是每次会话结束时
            # 多付十秒，看起来像「清理慢」。
            try:
                opened.process.stdin.close()
            except (OSError, ValueError):
                pass
        else:
            _terminate(opened.process)
        return _shutdown(opened, runtime, config)
    except LaunchError as error:
        _stop_quietly(runtime, name)
        return _refusal(request, config, error)
    except profile_mod.ProfileIncomplete as error:
        return _refusal(request, config, LaunchError(STATE_UNAVAILABLE, str(error)))
    except FileNotFoundError as error:
        return _refusal(request, config,
                        LaunchError(STATE_UNAVAILABLE, f"运行时不可用: {error}"))
    finally:
        if opened is not None and opened.process.poll() is None:
            try:
                opened.process.terminate()
                opened.process.wait(timeout=10)
            except (OSError, subprocess.SubprocessError):
                pass


def _relay(opened: _Opened, in_fd: int, out_fd: int, deadline, clock) -> str:
    """双向逐字节转发，直到本端 stdin EOF、容器退出或到点。返回结束原因。"""
    out_pipe = opened.process.stdout.fileno()
    in_pipe = opened.process.stdin.fileno()
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            return "timeout"
        ready, _, _ = select.select([in_fd, out_pipe], [], [], min(0.2, remaining))
        if in_fd in ready:
            chunk = os.read(in_fd, 65536)
            if not chunk:
                # 控制端关掉了 stdin：容器里的服务端会在 EOF 上自己收尾。
                return "client_eof"
            _write_all(in_pipe, chunk)
        if out_pipe in ready:
            chunk = os.read(out_pipe, 65536)
            if not chunk:
                return "container_eof"
            _write_all(out_fd, chunk)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _write_json_line(fd: int, obj) -> None:
    _write_all(fd, json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n")


def list_cards() -> list:
    """宿主上的卡：序号、物理 UUID、名字、空闲显存、利用率。

    选卡发生在启动器这一侧，理由与租约同一个：**入场券在它手里**（§5.4）。
    控制端拿到的是一份可比较的列表，不需要也不允许自己去问宿主。
    """
    done = subprocess.run([NVIDIA_SMI, "--query-gpu=index,uuid,name,memory.free,utilization.gpu",
                           "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=30)
    if done.returncode != 0:
        return []
    cards = []
    for line in done.stdout.splitlines():
        parts = [piece.strip() for piece in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            index, free, util = int(parts[0]), int(parts[3]), int(parts[4])
        except ValueError:
            continue
        cards.append({"index": index, "uuid": parts[1], "name": parts[2],
                      "free_mb": free, "util_pct": util})
    return cards


#: 宿主的计数器授权策略。`RmProfilingAdminOnly=1` 时**只有 root** 能读性能计数器，
#: 而候选必须是非 root —— 两条要求直接冲突，NCU 采集在沙箱里就不可用（§5.8）。
PROFILING_PARAMS = "/proc/driver/nvidia/params"


def profiling_policy() -> dict:
    """读宿主策略。读不到就记 `unknown` —— 不猜成允许。"""
    try:
        with open(PROFILING_PARAMS, "r", encoding="utf-8") as handle:
            for line in handle:
                key, _, value = line.partition(":")
                if key.strip() == "RmProfilingAdminOnly":
                    admin_only = value.strip() == "1"
                    return {"allowed_for_candidate": not admin_only,
                            "param": "RmProfilingAdminOnly", "value": value.strip(),
                            "remediation": "" if not admin_only else
                            "需要管理员设置 NVreg_RestrictProfilingToAdminUsers=0 并重载 nvidia "
                            "模块（会影响同机其他租户，需挑窗口）"}
    except OSError as error:
        return {"allowed_for_candidate": None, "param": "RmProfilingAdminOnly",
                "value": "", "remediation": f"读不到 {PROFILING_PARAMS}: {error}"}
    return {"allowed_for_candidate": None, "param": "RmProfilingAdminOnly",
            "value": "", "remediation": "参数缺失，无法判断"}


def run_ready(request: dict, config: dict) -> dict:
    """只读自检。不碰容器、不写文件、不取租约。

    注意**没有 `state` 字段**：`state` 说的是「这一次执行的隔离落实了没有」，而这里
    什么也没执行。用一个专门的 `ready` 回答，就不用让「没跑过」假装成 `enforced`。
    """
    profile = config["profile"]
    checks = {
        "runner_dir": os.path.isdir(config["runner_dir"]),
        "receipts_dir": os.path.isdir(config["receipts_dir"]),
        # 运行负载是可选件：没配就是空串，用镜像自带的解释器。
        "runtime_dir": (not config.get("runtime_dir")) or os.path.isdir(config["runtime_dir"]),
    }
    cards = list_cards()
    ready = all(checks.values()) and bool(cards)
    return {"sandbox": {"action": ACTION_READY, "ready": ready, "checks": checks,
                        "cards": cards, "profiling": profiling_policy(),
                        "profile": profile.profile,
                        "image": profile.image,
                        "runtime_pin": getattr(profile, "runtime_pin", ""),
                        "reason": "" if ready else
                                  ("没有可用 GPU" if not cards else
                                   "部署不完整: " + ",".join(k for k, v in checks.items() if not v))},
            "result": None}


def run_receipt(request: dict, config: dict) -> dict:
    """取一份已落盘的回执（会话结束后用）。

    只读：不改任何状态、不起容器。它存在的理由是会话的最终回执不能挤进转发流。
    """
    task_id = str(request.get("task_id") or "")
    if not task_id:
        return _refusal(request, config, LaunchError(STATE_UNAVAILABLE, "缺 task_id"))
    path = os.path.join(config["receipts_dir"], f"{task_id}.json")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        return _refusal(request, config,
                        LaunchError(STATE_UNAVAILABLE, f"回执读不到: {error}"))


def main() -> int:
    # 入口由 authorized_keys 钉死；SSH_ORIGINAL_COMMAND 非空说明有人想借这把钥匙
    # 执行别的命令 —— 直接拒，不做「尽力而为」。
    try:
        if os.environ.get("SSH_ORIGINAL_COMMAND", "").strip():
            print(json.dumps({"sandbox": {"state": STATE_UNAVAILABLE,
                                          "reason": "拒绝带原命令的连接"},
                              "result": None}, ensure_ascii=False))
            return 2
        config = load_config(os.environ.get(
            "OPERATOR_AGENT_SANDBOX_CONFIG", os.path.join(_HERE, "sandbox_profile.json")))
        request = validate_request(json.loads(sys.stdin.readline() or "null"))
        if request["action"] == ACTION_SESSION:
            receipt = run_session(request, config)
        elif request["action"] == ACTION_RECEIPT:
            receipt = run_receipt(request, config)
        elif request["action"] == ACTION_READY:
            receipt = run_ready(request, config)
        elif request["action"] == ACTION_NCU:
            receipt = run_once(request, config)
        else:
            receipt = run_once(request, config)
        print(json.dumps(receipt, ensure_ascii=False))
        if request["action"] in (ACTION_RECEIPT, ACTION_READY):
            return 0
        if request["action"] == ACTION_SESSION:
            return 0 if receipt["sandbox"]["state"] == STATE_ENFORCED else 1
        ok = (receipt["sandbox"]["state"] == STATE_ENFORCED
              and receipt["result"] is not None)
        return 0 if ok else 1
    except LaunchError as error:
        print(json.dumps({"sandbox": {"state": error.state, "reason": error.reason},
                          "result": None}, ensure_ascii=False))
        return 1
    except (OSError, ValueError) as error:
        print(json.dumps({"sandbox": {"state": STATE_UNAVAILABLE,
                                      "reason": f"{type(error).__name__}: {error}"},
                          "result": None}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())