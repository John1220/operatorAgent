"""
远程代码执行器
支持两种连接模式:
  1. SSH 模式 (推荐): 通过 SSH 连接远程 GPU 服务器，自动部署并执行脚本
  2. 本地模式: fallback 到本地 CPU 执行

HTTP 传输已退役（2026-12-07）：`HTTPExecutor` 没有产品调用方 —— `hitl_tools._backend`
只构造 `mode="local"` 与 `mode="ssh"`，且显式拒绝 auto 降级。它的能力集恒为空、
`get_hardware_info()` 抛 `HardwareProbeFailed`、服务端也没有硬件端点。`mode="http"`
现在会抛 `BackendUnavailable`。

环境变量 (platform="nvidia"):
  REMOTE_SSH_HOST     - SSH 主机或 ~/.ssh/config 里的 Host 别名 (默认 algorithm-h20)
  REMOTE_SSH_PORT     - SSH 端口 (默认不设, 交由 ssh config 的 Port 解析)
  REMOTE_SSH_USER     - SSH 用户名 (默认不设, 交由 ssh config 的 User 解析)
  REMOTE_SSH_KEY      - SSH 私钥路径 (默认不设, 交由 ssh config 的 IdentityFile 解析)
  REMOTE_WORK_DIR     - 远程工作目录 (默认 ~/operator_agent)
  REMOTE_RUNNER_PATH  - 远程脚本路径 (默认 {work_dir}/run_kernel.py)
  LLM_BASE_URL        - LLM 端点 (必填, 见 llm_client.py)

  真实地址/端口/用户名/密钥一律不写进仓库, 统一放在 ~/.ssh/config 与环境变量里。

环境变量 (platform="kunlunxin", 服务器已下线, 保留作为接入其他 GPU 平台的范例):
  REMOTE_SSH_HOST_KL / REMOTE_SSH_PORT_KL / REMOTE_SSH_USER_KL / REMOTE_SSH_KEY_KL
  REMOTE_WORK_DIR_KL / REMOTE_RUNNER_PATH_KL / REMOTE_PYTHON_KL
  脱敏约定与 nvidia 分支一致: host 默认只是 ssh 别名 kunlunxin-p800,
  port / user / key 默认不设, 交由 ~/.ssh/config 的 Host 块解析。
"""

import os
import base64
import zlib
import atexit
import json
import shlex
import subprocess
import tempfile
import threading
import queue
import collections
import hashlib
import re
import secrets
import selectors
import time
import math
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Optional

from ..core import tolerance
from ..core.environment import EnvironmentChecker, DependencyAnalyzer, EnvironmentReport, CheckItem
from ..core.backend_caps import Backend, Cap
from ..execute.exec_guard import (MODE_COMPILE, STATUS_CRASHED, Limits, candidate_error,
                         limits_for, refusal_from, run_compile)
from ..core.hardware_caps import detect_hardware_caps
from ..decide.measurement import (TRANSPORT_ANSWERED, TRANSPORT_KEY, safe_error_text,
                          transport_outcome)
from ..decide.remote_input_fidelity import encode_json_inputs, InputFidelityError
from ..decide.session_inputs import (PreparedInputs, prepare_inputs, PROTOCOL as INPUT_CACHE_PROTOCOL,
                             CHUNK_BYTES, manifest_body, SessionInputError)


# 按执行目标串行化 execute/benchmark, 防止并发任务共用同一 GPU 互相污染 benchmark
_EXEC_LOCKS: dict[str, threading.Lock] = {}
_EXEC_LOCKS_GUARD = threading.Lock()
CLEANUP_GRACE_S = 20.0


def _get_exec_lock(key: str) -> threading.Lock:
    with _EXEC_LOCKS_GUARD:
        return _EXEC_LOCKS.setdefault(key, threading.Lock())


def _transport_outcome_of(exc) -> str:
    """一次调用失败时, 归到「听到回答」/「没听到回答」那一格 (单一实现, 四个出口共用)

    `ssh_rc` 是 `_ssh_exec` 挂在异常上的那个码: 255 是 ssh 自己失败的保留码, 正落在
    「命令没跑 / 跑了但回执丢了 / 还在飞」这三种对客户端同形的世界里 (#102 第 1 片,
    依据 Limbo `2609.29095v1` 行 226-232)。判据放在 `measurement.transport_outcome` 里,
    因为读它的报表与写它的执行侧必须共用一套词表 (I22 那一族)。

    ⚠️ 第二读的那个 `returncode` 是 #102 第 2 片补的: 部署那一路走的是
    `subprocess.run(scp_cmd, check=True)`, 它打的是 `CalledProcessError` —— **码就在异常上,
    只是名字不叫 `ssh_rc`**。在那之前 `scp` 以 255 失败 (ssh 自己连不上, 上传到底有没有发生
    无从知道) 会被读成 `answered`, 而这正是第 1 片要区分的那两种世界。
    """
    return transport_outcome(
        exc, remote_rc=getattr(exc, "ssh_rc", getattr(exc, "returncode", None)))


def _transport_failure(exc) -> dict:
    """三个「返回 dict」的远程出口共用的失败载荷形状"""
    result = {"success": False, "error": safe_error_text(exc),
              TRANSPORT_KEY: _transport_outcome_of(exc)}
    if getattr(exc, "session_state", None):
        result.update(session_state=exc.session_state, session_phase=exc.session_phase,
                      request_id=exc.request_id, bytes_sent=exc.bytes_sent)
    return result


def cleanup_profile_transport(path) -> str:
    """Best-effort remote process-group cleanup from a profile transport record."""
    path = Path(path)
    if not path.is_file():
        return 'not_started'
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, UnicodeError):
        return 'failed:unreadable_transport'
    if not isinstance(data, dict):
        return 'failed:unreadable_transport'
    if data.get('cleanup'):
        return data['cleanup']
    remote_dir, host = data.get('remote_dir'), data.get('host')
    if not isinstance(remote_dir, str) or not isinstance(host, str):
        return 'failed:incomplete_transport'
    pid = shlex.quote(f'{remote_dir}/pid')
    command = (f'if [ -f {pid} ]; then kill -TERM -$(cat {pid}) 2>/dev/null || true; '
               f'sleep 1; kill -KILL -$(cat {pid}) 2>/dev/null || true; fi; true')
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no']
    if data.get('port'):
        ssh += ['-p', str(data['port'])]
    if data.get('key_path'):
        ssh += ['-i', os.path.expanduser(str(data['key_path']))]
    target = f'{data["user"]}@{host}' if data.get('user') else host
    ssh += [target, command]
    try:
        subprocess.run(ssh, capture_output=True, text=True, timeout=15, check=True)
        status = 'attempted'
    except (OSError, subprocess.SubprocessError) as error:
        status = f'failed:{type(error).__name__}'
    data['cleanup'] = status
    data['cleanup_at'] = time.time()
    try:
        path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True), encoding='utf-8')
    except OSError:
        pass
    return status


@dataclass
class RemoteExecutionResult:
    """远程执行结果"""
    success: bool = True
    output_shape: Optional[list] = None
    output_sample: Optional[list] = None
    execution_time_ms: float = 0.0
    gflops: float = 0.0
    memory_bandwidth_gbs: float = 0.0
    error: str = ""
    device: str = ""
    #: 「听到回答」/「没听到回答」那一格 (#102 第 1 片, 依据 Limbo `2609.29095v1` 行 226-232)。
    #: 默认 `answered` 不是猜的 —— 能构造出这个对象就说明手里有一份远端返回; 只有 except 分支
    #: 会把它改成 `outcome_unknown`。默认选**不报警**那一侧, 因为下游拿它做的是幂等清点。
    transport_outcome: str = TRANSPORT_ANSWERED
    #: 反作弊命中 (spine-review P1-4 的生产者之一)。LocalExecutor 的 shield_torch
    #: 拦到库回退时置 True, 上游搬进 metrics["lib_fallback"]。
    lib_fallback: bool = False


@dataclass
class Resolution:
    """门面「到底解析成了什么」的记录 —— 降级必须是**数据**, 不是一行 print

    `attempts` 保留每一级探测的 `(label, reason)`: 旧的 `check_connection() -> bool`
    把异常吞成 False, 于是「连不上」在日志里只剩一行 print, 而**为什么**连不上
    (DNS / 认证 / 超时) 永远查不到 (DSH postmortem 0004: 保留下层拥有的结构化失败)。
    """

    requested: str                       # 请求的 mode
    resolved: str = ""                   # 解析到的后端 label; 抛 BackendUnavailable 时为空
    degraded: bool = False               # 请求的与实际拿到的不一致
    attempts: list = field(default_factory=list)


class BackendUnavailable(RuntimeError):
    """请求的执行侧连不上。**不降级**

    `mode="ssh"` 以前只是**偏好**: 连不上就试别的传输, 再连不上就无条件落到 LocalExecutor,
    唯一的信号是一行 `print("回退到本地 CPU 模式")` —— 不抛异常、不存标志、没有 strict
    模式 (doc 49 §3.3 S3)。加上 `LocalExecutor.check_connection()` 恒 True (S4),
    这个梯子**永远以「成功」结束**。于是驱动只能靠 `"LocalExecutor" in remote.name`
    这种显示名子串去猜到底连上没有 (A3), 猜错时**凭空造一台 SM 数是真的假 H20**。

    现在: `"ssh"` 是承诺, 兑现不了就在**第一次访问执行侧时**抛这个异常;
    `"auto"` 仍是偏好, 可以一路降到 CPU, 但降级写进 `Resolution.degraded` 并由
    `capabilities` 变成空集暴露出来。DSH `2026-08-19` 笔记的三条要求正好对上:
    "configuration errors must fail explicitly"、"explicit first-access failure …
    without allowing silent degradation"、"it never degrades to a default value"。
    """

    def __init__(self, resolution: Resolution):
        self.resolution = resolution
        detail = "; ".join(f"{label}: {reason or '未知原因'}"
                           for label, reason in resolution.attempts) or "没有可用的探测目标"
        super().__init__(
            f"mode={resolution.requested!r} 是一次承诺, 但执行侧不可用 —— {detail}。"
            f"不降级到 CPU: 那会把「没有加速卡」翻译成「有一个更慢的」, 而产物里看不出区别。"
            f"要显式跑本机 CPU 请写 mode=\"local\", 要允许降级请写 mode=\"auto\"。")


class HardwareProbeFailed(RuntimeError):
    """硬件信息**探测不到**, 而且这里没有「退一步给个保守值」这种退路 (doc 49 §3.3 S1/S2)。

    旧写法在失败路径上返回一整套 A100 量级的虚构字典 (128 SM / 40GB / 2TB/s /
    128KB/SM / 19TB/s), 而它唯一的读者是 Designer 的 tiling 约束
    (`agents.py` 读 `memory.local.size`) —— 于是「没探测过硬件」在产物里长得和
    「这是一台 A100」一模一样, 而 H20 的共享内存是 228KB/SM: 编造的**更小**,
    所以 tiling 会朝保守方向收缩, 不会报错, 只会一直不快。

    与 `BackendUnavailable` 的分工: 那个回答「执行侧连不上」(mode 承诺兑现不了),
    这个回答「连上了, 但问不到它是谁」。合用一个类会让日志里「SSH 不通」和
    「SSH 通了但 runner 输出不是 JSON」看不出区别 —— 这正是 postmortem 0004 的形状。
    """

    def __init__(self, backend_label: str, reason: str, endpoint_hint: str = ""):
        self.backend_label = backend_label
        self.reason = reason
        msg = (f"后端 {backend_label} 探测不到硬件信息 ({reason}) —— "
               f"不返回虚构规格: 编造一台 A100 会把「不知道这台卡是什么」变成"
               f"一个能被 Designer 当约束用的假分母。")
        if endpoint_hint:
            msg += endpoint_hint
        else:
            msg += ("先跑一次 `probe_connection()` 看传输层是否可达, "
                    "再看远端 runner 的 `gpu_info` 为什么没返回字段。")
        super().__init__(msg)


class SessionError(RuntimeError):
    """常驻会话上的一次调用没有拿到可归因的回答。

    `session_state` 区分超时、EOF、错位和失效恢复阻断，而不是一个笼统的「失败」——
    这正是常驻会话相对
    「每次新起进程」多出来的那一格 (doc 60 §二点名: 一次性路径把「超时」与「跑完了但
    输出不对」折成同一个 `success=False`):

    - `"timeout"` —— 全程截止时间到；phase 区分 lock/serialize/send/response。
      没有完整回答时，远端是否执行/完成仍未知，不能当候选数值失败。
    - `"eof"` —— 本地通道结束，不保证远端 runner 已退出。
    - `"desync"` —— 回显的 id 不是这一次发的。流已经错位, 之后每一格都不可信。
    - `"broken"` —— 不许复用/重建旧会话；先独立确认 owned runner 静默。

    继承 `RuntimeError` 是有意的: 文件里有三处 `except RuntimeError` 靠类型走探测分支,
    换类型会静默改掉它们的行为 (同 `_ssh_exec` 把 rc 挂在异常上而不是换类型的理由)。
    """

    def __init__(self, state: str, detail: str, *, phase: str = "", request_id=None,
                 bytes_sent: int = 0):
        self.session_state = state
        self.session_phase = phase
        self.request_id = request_id
        self.bytes_sent = bytes_sent
        super().__init__(f"常驻会话 [{state}]: {safe_error_text(detail)}")


class _RemoteSession:
    """一条 SSH 连接 + 一个常驻远端进程, 行分隔 JSON 请求/响应。

    四个必须的附件, 少一个就会以「难查」的方式坏掉:

    1. **读线程**: `stdout.readline()` 上没法带超时, 而一个卡住的远端会让整个控制端
       一起卡住。读线程把行推进队列, 调用侧用 `queue.get(timeout=...)` 拿。
    2. **stderr 排水线程**: 远端 stderr 也是管道, 写满 64KB 没人读, 远端就**阻塞在
       print 上** —— 表现成「测量突然全部超时」, 与真正的慢完全同形。
    3. **id 回显校验**: 不校验就只能按「收到一行 JSON」当回答, 于是错位之后每一条
       都是错答案。
    4. **发送截止时间**: 非阻塞管道写入，锁/编码/发送/等待共用 monotonic deadline；
       序列化线程只产字节，超时后的迟到结果绝不能写入流。
    """

    _EOF = object()

    def __init__(self, argv: list, timeout: float, label: str, *, owner_token=None):
        self.argv = argv
        self.timeout = timeout
        self.label = label
        self._proc: Optional[subprocess.Popen] = None
        self._queue: "queue.Queue" = queue.Queue()
        self._stderr_tail: "collections.deque" = collections.deque(maxlen=40)
        self._noise_tail: "collections.deque" = collections.deque(maxlen=20)
        self._next_id = 0
        self.state = "new"          # new | ready | broken
        self.state_detail = ""
        # 一条会话就是一个共享通道: 两个并发调用会互相读走对方的回显。锁在这里而不是
        # 靠调用方守纪律 —— `RemoteExecutor` 那层有 per-host 锁, 但直接用 `SSHExecutor`
        # 的人没有 (本轮的测量脚本就是直接用的)。
        self._lock = threading.Lock()
        self.owner_token = owner_token
        self.identity = None
        self._bytes_sent = 0
        self._readers = []
        self.input_cache = None

    # ── 生命周期 ────────────────────────────────────────────────
    def start(self) -> None:
        self._proc = subprocess.Popen(
            self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1,
        )
        # Never use buffered TextIO.write/flush here: a full pipe can block both
        # call() and close(). Only nonblocking os.write owns this descriptor.
        os.set_blocking(self._proc.stdin.fileno(), False)
        self.state = "ready"
        for target in (self._read_stdout, self._drain_stderr):
            thread = threading.Thread(target=target, daemon=True)
            self._readers.append(thread)
            thread.start()

    def _read_stdout(self) -> None:
        try:
            for line in self._proc.stdout:          # type: ignore[union-attr]
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    # uv / triton 的杂音走 stdout 是常见的; 它不是回答, 也不是错位。
                    # 真错位会以「id 对不上」的形式出现 (下面), 那一条才判死。
                    self._noise_tail.append(line[:200])
                    continue
                if isinstance(obj, dict) and "session_identity" in obj and self.owner_token:
                    if self.identity is None:
                        self.identity = obj["session_identity"]
                elif isinstance(obj, dict) and "result" in obj:
                    self._queue.put(obj)
                else:
                    self._noise_tail.append(line[:200])
        except Exception as e:                       # pragma: no cover - 管道异常
            self._stderr_tail.append(f"<stdout reader: {type(e).__name__}: {e}>")
        finally:
            self._queue.put(self._EOF)

    def _drain_stderr(self) -> None:
        try:
            for line in self._proc.stderr:          # type: ignore[union-attr]
                self._stderr_tail.append(line.rstrip()[:300])
        except Exception:                           # pragma: no cover
            pass

    @property
    def alive(self) -> bool:
        return self.state == "ready" and self._proc is not None \
            and self._proc.poll() is None

    def close(self, grace: float = 5.0) -> dict:
        """Bounded local teardown. Local SSH exit is NOT remote quiescence.

        A broken stream may contain a partial JSON line: never append shutdown
        to it. Remote ownership cleanup belongs to SSHExecutor's control channel.
        """
        deadline = time.monotonic() + max(0.0, grace)
        proc = self._proc
        ack = False
        if proc is None:
            self.state = "broken"
            self.input_cache = None
            return {"local_quiescent": True, "shutdown_ack": False}
        acquired = self._lock.acquire(timeout=max(0.0, min(grace * .2, .2)))
        try:
            if acquired and self.alive:
                try:
                    ack = self._call_locked({"action": "shutdown"},
                        deadline=min(deadline, time.monotonic() + max(0.001, grace * .2))).get("shutdown") is True
                except Exception:
                    pass
            self.state = "broken"
            self.input_cache = None
            if proc.stdin:
                proc.stdin.close()   # No buffered writes exist, so no blocking flush.
        finally:
            if acquired:
                self._lock.release()
        for action in (None, proc.terminate, proc.kill):
            if proc.poll() is not None:
                break
            if action:
                try:
                    action()
                except ProcessLookupError:
                    pass
            remaining = max(0.0, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining if action == proc.kill else remaining * .5)
            except subprocess.TimeoutExpired:
                continue
        for thread, stream in zip(self._readers, (proc.stdout, proc.stderr)):
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if not thread.is_alive():
                stream.close()
        return {"local_quiescent": proc.poll() is not None, "shutdown_ack": ack}

    # ── 一次调用 ────────────────────────────────────────────────
    def call(self, payload: dict, timeout: Optional[float] = None) -> dict:
        budget = self.timeout if timeout is None else timeout
        if not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget <= 0:
            raise ValueError("RPC timeout must be finite and positive")
        deadline = time.monotonic() + budget
        if not self._lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            # This request was not sent; do not poison the request holding the lock.
            raise SessionError("timeout", "等待会话锁超时; 本请求未发送", phase="lock")
        try:
            prepared = payload.get("inputs")
            if isinstance(prepared, PreparedInputs):
                return self._call_with_inputs(payload, prepared, deadline)
            return self._call_locked(payload, deadline=deadline)
        finally:
            self._lock.release()

    def _remaining(self, deadline, phase):
        left = deadline - time.monotonic()
        if left <= 0:
            self.state = "broken"
            self.state_detail = f"请求 {self._next_id} 全程截止时间已到 (phase={phase}, bytes_sent={self._bytes_sent})"
            raise SessionError("timeout", self.state_detail, phase=phase,
                               request_id=self._next_id, bytes_sent=self._bytes_sent)
        return left

    def _encode(self, req, deadline):
        # A slow encoder must not hold the controller past its deadline. The
        # daemon only produces bytes; even a late completion cannot touch stdin.
        done = queue.Queue(maxsize=1)
        def encode():
            try:
                done.put((True, (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")))
            except Exception as exc:
                done.put((False, exc))
        threading.Thread(target=encode, daemon=True, name="rpc-json-encode").start()
        while True:
            if self.state != "ready":
                raise SessionError("eof", "序列化期间会话已关闭", phase="serialize", request_id=self._next_id)
            try:
                ok, value = done.get(timeout=min(.1, self._remaining(deadline, "serialize")))
                break
            except queue.Empty:
                self._remaining(deadline, "serialize")
        self._remaining(deadline, "serialize")
        if not ok:
            raise value
        return value

    def _send(self, data, deadline):
        fd = self._proc.stdin.fileno()
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_WRITE)
            view = memoryview(data)
            while self._bytes_sent < len(view):
                left = self._remaining(deadline, "send")
                if self.state != "ready":
                    raise SessionError("eof", "发送期间会话已关闭", phase="send")
                if not selector.select(timeout=min(left, .1)):
                    continue
                try:
                    n = os.write(fd, view[self._bytes_sent:self._bytes_sent + 65536])
                except BlockingIOError:
                    continue
                if n <= 0:
                    raise BrokenPipeError("zero-byte pipe write")
                self._bytes_sent += n
        self._remaining(deadline, "send")

    def _call_locked(self, payload: dict, *, deadline: float) -> dict:
        if not self.alive:
            raise SessionError("eof", f"会话不可用 (state={self.state} {self.state_detail}); "
                                      f"stderr 末尾: {list(self._stderr_tail)[-5:]}")
        self._next_id += 1
        req_id = self._next_id
        req = dict(payload)
        req["id"] = req_id
        self._bytes_sent = 0
        data = self._encode(req, deadline)
        try:
            self._send(data, deadline)
        except SessionError:
            raise
        except Exception as e:
            self.state = "broken"
            self.state_detail = f"写请求失败: {type(e).__name__}: {e}"
            raise SessionError("eof", self.state_detail, phase="send", request_id=req_id,
                               bytes_sent=self._bytes_sent) from e
        try:
            obj = self._queue.get(timeout=self._remaining(deadline, "response"))
        except queue.Empty:
            # 没回显而进程还活着: 世界未知。**不能**当失败 —— 失败可归因, 这个不行。
            self._remaining(deadline, "response")
        self._remaining(deadline, "response")
        if obj is self._EOF:
            self.state = "broken"
            self.state_detail = f"请求 {req_id} 收到 EOF"
            raise SessionError("eof", f"{self.state_detail}; stderr 末尾: "
                                      f"{list(self._stderr_tail)[-5:]}", phase="response",
                               request_id=req_id, bytes_sent=self._bytes_sent)
        if type(obj.get("id")) is not int or obj.get("id") != req_id:
            self.state = "broken"
            self.state_detail = f"回显 id={obj.get('id')!r} 但发的是 {req_id}"
            raise SessionError("desync", self.state_detail, phase="response",
                               request_id=req_id, bytes_sent=self._bytes_sent)
        if not isinstance(obj.get("result"), dict):
            self.state = "broken"
            self.state_detail = f"请求 {req_id} 回显 result 不是 JSON 对象"
            raise SessionError("desync", self.state_detail, phase="response", request_id=req_id)
        result = obj["result"]
        if payload.get("action") == "ping":
            self.input_cache = result.get("input_cache")
        return result

    def _input_unknown(self, detail):
        self.state = "broken"
        raise SessionError("broken", detail, phase="input_cache", request_id=self._next_id,
                           bytes_sent=self._bytes_sent)

    def _call_with_inputs(self, payload, prepared, deadline):
        """Upload + candidate RPC share one lock/deadline; never retry chunks.

        Missing/invalid cache receipts poison the stream just like missing RPC
        attribution. No fallback to generated inputs or giant inline payloads.
        """
        self._remaining(deadline, "input_cache")
        if self.input_cache is None:
            self._call_locked({"action": "ping"}, deadline=deadline)
        info = self.input_cache
        if (not isinstance(info, dict) or info.get("protocol") != INPUT_CACHE_PROTOCOL
                or type(info.get("session_id")) is not str or len(info["session_id"]) != 32
                or any(c not in "0123456789abcdef" for c in info["session_id"])
                or info.get("chunk_bytes") != CHUNK_BYTES
                or info.get("chunk_encodings") != ["raw", "zlib"]):
            self._input_unknown("input cache handshake absent/incompatible")
        session_id = info["session_id"]
        manifest = dict(prepared)
        try:
            manifest_body(manifest)
        except (SessionInputError, ValueError, TypeError) as exc:
            self._input_unknown("invalid input descriptor: " + type(exc).__name__)
        sha = manifest["hash"]
        if (len(manifest["storages"]) != len(prepared.raw_storages)
                or any(type(raw) is not bytes or len(raw) != ref["bytes"]
                    or hashlib.sha256(raw).hexdigest() != ref["sha256"]
                    for ref, raw in zip(manifest["storages"], prepared.raw_storages))):
            self._input_unknown("prepared storage changed before upload")

        def receipt(request):
            self._remaining(deadline, "input_cache")
            result = self._call_locked(request, deadline=deadline)
            if (result.get("success") is not True or result.get("session_id") != session_id
                    or result.get("manifest_hash") != sha):
                self._input_unknown("input cache acknowledgement absent/mismatched")
            return result

        begin = receipt({"action": "input_begin", "session_id": session_id, "manifest": manifest})
        missing = begin.get("missing")
        raw_by_sha = {ref["sha256"]: raw for ref, raw in zip(manifest["storages"], prepared.raw_storages)}
        expected_sizes = {ref["sha256"]: ref["bytes"] for ref in manifest["storages"]}
        if not isinstance(missing, list):
            self._input_unknown("input cache missing-list absent")
        seen, uploaded, chunks, wire_bytes = set(), 0, 0, 0
        encodings = {"raw": 0, "zlib": 0}
        for ref in missing:
            if (not isinstance(ref, dict) or set(ref) != {"sha256", "bytes"}
                    or type(ref["sha256"]) is not str or ref["sha256"] in seen
                    or ref["sha256"] not in expected_sizes
                    or type(ref["bytes"]) is not int or ref["bytes"] != expected_sizes[ref["sha256"]]):
                self._input_unknown("input cache requested unknown/duplicate storage")
            storage_hash = ref["sha256"]
            seen.add(storage_hash)
            raw = raw_by_sha[storage_hash]
            for offset in range(0, len(raw), CHUNK_BYTES):
                self._remaining(deadline, "input_cache")
                block = raw[offset:offset + CHUNK_BYTES]
                compressed = zlib.compress(block, level=1)
                encoding = "zlib" if len(compressed) < len(block) else "raw"
                encoded = compressed if encoding == "zlib" else block
                ack = receipt({"action": "input_chunk", "session_id": session_id,
                    "manifest_hash": sha, "storage_hash": storage_hash, "offset": offset,
                    "encoding": encoding, "data": base64.b64encode(encoded).decode("ascii")})
                if ack.get("storage_hash") != storage_hash or type(ack.get("next_offset")) is not int or ack["next_offset"] != offset + len(block):
                    self._input_unknown("input chunk offset/digest acknowledgement mismatch")
                uploaded += len(block)
                chunks += 1
                wire_bytes += self._bytes_sent  # Actual complete JSON request bytes, not estimated.
                encodings[encoding] += 1
        receipt({"action": "input_commit", "session_id": session_id, "manifest_hash": sha})
        self._remaining(deadline, "input_cache")
        result = self._call_locked(dict(payload, inputs=dict(manifest, session_id=session_id)), deadline=deadline)
        proof = result.get("input_transfer")
        if (result.get("input_identity_unknown") or not isinstance(proof, dict)
                or proof.get("protocol") != INPUT_CACHE_PROTOCOL or proof.get("session_id") != session_id
                or proof.get("manifest_hash") != sha or proof.get("content_verified") is not True
                or type(proof.get("storage_count")) is not int or proof["storage_count"] != len(manifest["storages"])
                or type(proof.get("storage_bytes")) is not int or proof["storage_bytes"] != sum(r["bytes"] for r in manifest["storages"])):
            self._input_unknown("candidate RPC input reference absent/mismatched")
        result["input_transfer"] = dict(proof, uploaded_bytes=uploaded, uploaded_chunks=chunks,
            uploaded_wire_bytes=wire_bytes, chunk_encodings=encodings,
            reused_storages=len(expected_sizes) - len(seen))
        return result


class SSHExecutor(Backend):
    """
    通过 SSH 在远程 GPU 服务器上执行 kernel 代码。
    
    工作原理:
    1. 首次连接时自动将 remote_scripts/run_kernel.py 部署到远程
    2. 后续调用通过 SSH stdin 传入 JSON payload，远程脚本执行后 stdout 返回结果
    3. 支持 torch GPU 加速 (远程有 A100)，无 torch 时回退 numpy
    
    依赖: 本机需要 ssh 命令行工具 (macOS/Linux 自带)
    """

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        user: Optional[str] = None,
        key_path: Optional[str] = None,
        remote_runner_path: Optional[str] = None,
        work_dir: Optional[str] = None,
        timeout: int = 300,
        platform: str = "nvidia",  # 接入其他 GPU 平台时在此增加分支
        persistent: bool = False,
    ):
        self.platform = platform
        if persistent and platform != "nvidia":
            # 不给它一条「悄悄退化成一次性」的路: 常驻服务与 run_action 分派是同一条
            # 契约 (run_kernel_xpu.py 用 dispatch 字典, 没有 run_action), 静默退化会让
            # 「我开了常驻」变成一句没有读者的声明。
            raise ValueError(
                f"常驻会话暂只支持 nvidia 平台 (runner_server.py 依赖 run_kernel.run_action); "
                f"platform={platform!r}")
        if platform == "kunlunxin":
            # 昆仑芯 P800 (服务器已下线)。分支保留作为"非 NVIDIA 平台"的接入范例:
            # 不走 uv, 用厂商预装 conda python + 专用 runner, 且需要额外的 LD_LIBRARY_PATH
            #
            # 连接信息与下面 nvidia 分支同一套脱敏约定: host 只给 ~/.ssh/config 里的
            # 别名, port / user / key_path 默认 None 交由该 Host 块解析, 仓库中因此
            # 不出现真实 IP、端口、用户名或密钥路径。
            self.host = host or os.environ.get("REMOTE_SSH_HOST_KL", "kunlunxin-p800")
            _env_port_kl = os.environ.get("REMOTE_SSH_PORT_KL", "")
            self.port = port or (int(_env_port_kl) if _env_port_kl else None)
            self.user = user or os.environ.get("REMOTE_SSH_USER_KL") or None
            self.key_path = key_path or os.environ.get("REMOTE_SSH_KEY_KL") or None
            self.work_dir = work_dir or os.environ.get(
                "REMOTE_WORK_DIR_KL", "~/operator_agent_runner"
            )
            self.remote_runner_path = remote_runner_path or os.environ.get(
                "REMOTE_RUNNER_PATH_KL", f"{self.work_dir}/run_kernel_xpu.py"
            )
            self._python_cmd = os.environ.get(
                "REMOTE_PYTHON_KL", "/data1/miniconda3/envs/vllm_xpu/bin/python"
            )
            self._runner_script = "run_kernel_xpu.py"
        else:
            # 默认走 ~/.ssh/config 里的 Host 别名: 端口 / 用户名 / 密钥由该 Host 块提供,
            # 仓库中因此不出现真实 IP、端口、用户名或密钥路径。
            # 换机器只需改 ssh config, 或用 REMOTE_SSH_* 环境变量覆盖。
            self.host = host or os.environ.get("REMOTE_SSH_HOST", "algorithm-h20")
            _env_port = os.environ.get("REMOTE_SSH_PORT", "")
            self.port = port or (int(_env_port) if _env_port else None)
            self.user = user or os.environ.get("REMOTE_SSH_USER") or None
            self.key_path = key_path or os.environ.get("REMOTE_SSH_KEY") or None
            self.work_dir = work_dir or os.environ.get(
                "REMOTE_WORK_DIR", "~/operator_agent"
            )
            self.remote_runner_path = remote_runner_path or os.environ.get(
                "REMOTE_RUNNER_PATH", f"{self.work_dir}/run_kernel.py"
            )
            self._python_cmd = None  # nvidia 走 uv run python
            self._runner_script = "run_kernel.py"
        self.timeout = timeout
        self.name = f"SSHExecutor@{self._ssh_target()}({platform})"
        self._deployed = False
        self._uv_setup = False
        # Quality preflight may prove an existing environment and complete
        # runner hashes. This opt-in path never invokes uv provisioning/sync.
        self._verified_python: Optional[str] = None
        self._gpu_info_cache: Optional[dict] = None
        # 固定的 GPU 卡号: None=未解析, -1=解析过但不固定, >=0=固定该卡
        self._gpu_pin: Optional[int] = None
        self._gpu_uuid: Optional[str] = None
        self._gpu_name: Optional[str] = None
        self._absolute_work_dir: Optional[str] = None
        self._profile_deadline: Optional[float] = None
        self._uv_path = "~/.local/bin/uv"   # ensure_environment 复用
        # 常驻会话 (默认关): 每次调用新起一个远端进程的固定开销实测 ≈4.5 s, 而测量本身
        # 只有毫秒级 (doc 62)。开着它省的是这笔固定开销, 一次性的那条路一行没动。
        self._persistent = persistent
        self._session: Optional[_RemoteSession] = None
        self._pending_session: Optional[_RemoteSession] = None
        self._session_init_lock = threading.Lock()
        self.last_session_cleanup = None
        self._session_atexit_registered = False
        #: 会话钉住的那张卡 (握手时读数; 一次性路径下恒为 None)
        self.session_gpu: Optional[int] = None

    @property
    def label(self) -> str:
        return self.name

    @property
    def capabilities(self) -> frozenset:
        """真卡 + 全套远端协议能力

        ⚠️ 词汇表里刻意**没有**「硬件信息是真探测的」这一项, 而且 S1 修好之后仍然不加。
        doc 49 §3.3 原本写的是「等 S1 改成『要么真探测、要么抛』再加」—— 那个条件
        现在满足了, 但满足了不等于该加: 加一项能力必须有**读者**按它分支, 而这里没有
        任何调用方会写 `if Cap.HARDWARE_PROBED in capabilities` —— 旧内层循环无论
        如何都必须拿到硬件信息, 拿不到就该抛。一个没有读者的 Cap 就是「算了没人读」
        的又一个副本, 而 `raise` 已经让坏状态**不可表达**, 不需要再多一层声明。
        """
        caps = {Cap.REAL_DEVICE, Cap.REMOTE_VERIFY, Cap.SAME_DEVICE_BASELINE,
                Cap.ENV_PROVISION, Cap.DEPLOY, Cap.DEP_ANALYSIS}
        if self.platform == "nvidia":
            # `_pinned_gpu()` 对非 nvidia 平台第一行就 return None (它依赖 nvidia-smi),
            # 于是「跨轮固定同一张卡」在那个平台上根本不发生 —— 不声明就是不说谎
            caps.add(Cap.GPU_PINNING)
            caps.add(Cap.REFERENCE_IDENTITY)
            caps.update((Cap.NCU_PROFILE, Cap.NSYS_PROFILE))
            caps.add(Cap.READONLY_QUALITY_PREFLIGHT)
            if self._persistent:
                caps.add(Cap.NATIVE_CUDA_CALIBRATION)
        return frozenset(caps)

    def quality_preflight(self) -> dict:
        self.require(Cap.READONLY_QUALITY_PREFLIGHT)
        from .ssh.preflight import _preflight_ssh
        return _preflight_ssh(self)

    def _ssh_target(self) -> str:
        """连接目标。user 为空时只给 host, 用户名交由 ~/.ssh/config 的 Host 块解析。"""
        return f"{self.user}@{self.host}" if self.user else self.host

    def _build_ssh_base(self) -> list:
        # port / user / key_path 未显式给出时不写进命令行, 由 ~/.ssh/config 解析。
        # 这样仓库里只需保留一个 ssh 别名, 不必写死真实 IP、端口、用户名和密钥路径。
        cmd = ["ssh", "-o", "StrictHostKeyChecking=no",
               "-o", "ConnectTimeout=10", "-o", "BatchMode=yes"]
        if self.port:
            cmd.extend(["-p", str(self.port)])
        if self.key_path:
            cmd.extend(["-i", os.path.expanduser(self.key_path)])
        cmd.append(self._ssh_target())
        return cmd

    def _ssh_exec(self, remote_cmd: str, stdin_data: Optional[str] = None,
                  timeout: Optional[int] = None, *,
                  beyond_business_deadline: bool = False) -> str:
        """执行远程命令并返回 stdout

        说明:
        - 远端 uv / triton 会往 stderr 打 deprecation 或 JIT warning，这类输出
          并不影响结果，并且即便 rc != 0 只要 stdout 里有可用 JSON 通常也可接受。
          因此 rc != 0 时我们先把 stderr/stdout 都拿到 (不直接抛错)，
          由上层 _ssh_exec_json 根据 stdout 自行解析，只有 JSON 解析失败才报错。
        """
        active = None if beyond_business_deadline else self._profile_deadline
        if active is not None:
            remaining = max(1, int(active - time.monotonic()))
            timeout = remaining if timeout is None else min(timeout, remaining)
        full_cmd = self._build_ssh_base() + [remote_cmd]
        proc = subprocess.run(
            full_cmd,
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=timeout if timeout is not None else self.timeout,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
        # ── rc != 0 时: 仅当 stdout 完全空才抛错 ──
        stderr_out = proc.stderr.strip()
        stdout_out = proc.stdout.strip()
        if not stdout_out:
            combined = []
            if stderr_out:
                tail = stderr_out[-3000:] if len(stderr_out) > 3000 else stderr_out
                combined.append(f"[stderr ({len(stderr_out)} chars, tail shown)]\n{tail}")
            detail = ("\n\n".join(combined) if combined else "(no output captured)")
            err = RuntimeError(
                f"SSH exec failed [rc={proc.returncode}]: {detail}"
            )
            # rc 挂在异常上而不是换异常类型: 文件里有三处 `except RuntimeError` 靠这个类型
            # 走探测分支, 换类型会静默改掉它们的行为。而 rc=255 是 ssh **自己**失败的保留码
            # (远端命令的返回码不会被它覆盖) —— 那一格恰恰是「命令可能没跑、也可能跑完了
            # 但回执丢了」, 所以 `transport_outcome` 要能看见它 (#102 第 1 片)。
            err.ssh_rc = proc.returncode
            raise err
        # stdout 非空时，把 stderr 以 "warning:" 前缀附加到 stdout 末尾，
        # 方便 _ssh_exec_json 或调用方在 JSON 解析失败后诊断真正原因。
        if stderr_out:
            tail = stderr_out[-1500:] if len(stderr_out) > 1500 else stderr_out
            # 用 JSON 安全的前缀把 stderr 诊断信息塞进输出
            # _ssh_exec_json 会按行找最底部 "{"，这些 #// 前缀会被自动跳过
            diagnostics = (
                "\n# [_ssh_exec rc={} diagnostics, stderr tail]:\n".format(proc.returncode)
                + "\n".join(f"# {ln}" for ln in tail.splitlines()[-30:])
            )
            stdout_out = stdout_out + diagnostics
        return stdout_out

    def confirm_shared_gpu(self, card, minimum_mib):
        """Recheck the admitted device under lease before any runner can start."""
        from .search_policy.shared_gpu import Unavailable, check
        if (self.platform != 'nvidia' or self._gpu_pin is not None or any(
                os.environ.get(k, '').strip() != v for k, v in card.environment().items())):
            raise Unavailable('gpu_identity_mismatch')
        issue, free, util = check(self, card, minimum_mib, min(5, self.timeout))
        if issue:
            raise Unavailable(issue, free_mib=free, util_pct=util)
        self._gpu_pin, self._gpu_uuid, self._gpu_name = card.index, card.uuid, card.name

    def _required_gpu(self, command, required):
        """Only re-read availability before dispatch, never retry a runner request."""
        uuid = os.environ.get('OPERATOR_AGENT_REQUIRED_GPU_UUID', '').strip()
        name = os.environ.get('OPERATOR_AGENT_REQUIRED_GPU_NAME', '').strip()
        def fail(reason):
            return HardwareProbeFailed('NVIDIA', 'required GPU preflight ' + reason)

        if not required.isdecimal() or not uuid or not name:
            raise fail('gpu_pin_invalid')
        index = int(required)
        deadline = time.monotonic() + min(30, self.timeout)
        if self._profile_deadline is not None:
            deadline = min(deadline, self._profile_deadline)
        reason = 'gpu_probe_deadline'
        for attempt, delay in enumerate((0, 2, 4, 8), 1):
            if deadline - time.monotonic() <= delay:
                break
            if delay:
                time.sleep(delay)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                output = self._ssh_exec(command, timeout=remaining)
            except Exception as exc:
                raise fail('gpu_probe_error') from exc
            rows = [[v.strip() for v in line.split(',')] for line in output.splitlines()]
            matches = [r for r in rows if r[0] == str(index)]
            if not matches:
                raise fail('gpu_missing' if any(r[0].isdecimal() for r in rows) else 'gpu_probe_invalid')
            if len(matches) != 1 or len(matches[0]) != 5:
                raise fail('gpu_probe_invalid')
            _, free, util, seen_uuid, seen_name = matches[0]
            if (seen_uuid, seen_name) != (uuid, name):
                raise fail('gpu_identity_mismatch')
            if not free.isdecimal() or not util.isdecimal() or int(util) > 100:
                raise fail('gpu_probe_invalid')
            free, util = int(free), int(util)
            if free >= 1024 and util <= 5:
                return ((-util, free), index, util, free, uuid, name)
            reason = ('gpu_memory_low' if free < 1024 else 'gpu_busy') + (
                f' (probe={attempt}, util={util}%, free={free}MiB)')
            print(f"  [SSHExecutor] GPU {index} {reason}", flush=True)
        raise fail(reason)

    def _pinned_gpu(self) -> Optional[int]:
        """选定一张卡并在本 executor 生命周期内固定使用。

        run_kernel.py 每次调用都是独立进程、会各自重新选卡; 共享机器上
        L1/L2/L3 落在不同卡会让加速比不可比, 故由控制端选定后下发。
        返回 None 表示不固定, 交由远端自动选择。
        """
        required = os.environ.get('OPERATOR_AGENT_REQUIRED_GPU', '').strip()
        if self._gpu_pin is not None:
            if required and self._gpu_pin < 0:
                raise HardwareProbeFailed(self.name, 'required GPU selection previously failed')
            return self._gpu_pin if self._gpu_pin >= 0 else None
        self._gpu_pin = -1
        # 依赖 nvidia-smi, 非 NVIDIA 平台不适用, 交由 runner 自行选卡
        if self.platform != "nvidia":
            return None
        command = ("nvidia-smi --query-gpu=index,memory.free,utilization.gpu,uuid,name "
                   "--format=csv,noheader,nounits")
        best = self._required_gpu(command, required) if required else None
        try:
            lines = () if required else self._ssh_exec(command).strip().splitlines()
            for line in lines:
                parts = [p.strip() for p in line.split(",")]
                try:
                    idx, free, util = map(int, parts[:3])
                except ValueError:
                    continue
                if len(parts) < 5:
                    continue
                # 利用率优先: 显存余量大但被跑满的卡测不出可信加速比
                key = (-util, free)
                if best is None or key > best[0]:
                    best = (key, idx, util, free, parts[3], parts[4])
            if best:
                self._gpu_pin = best[1]
                self._gpu_uuid, self._gpu_name = best[4], best[5]
                print(f"  [SSHExecutor] 固定使用 GPU {best[1]} "
                      f"(util={best[2]}%, free={best[3] / 1024:.1f}GB)")
                # P2-3 (generation-side-review): 本地设的 OPERATOR_AGENT_GPU 只会被
                # 远端 runner 读到, SSHExecutor 从不读它 —— 选卡意图被静默覆盖是实验污染
                # (doc 49 §851: 本地设 2、实际跑 7, 全程无报错)。不一致必须 WARN 一行,
                # 不能让用户以为自己在测指定的那张卡。只提醒, 不改选卡行为:
                # 「按利用率选卡」是共享机器上的既定设计, 不由这个环境变量推翻。
                requested = os.environ.get("OPERATOR_AGENT_GPU", "").strip()
                if requested:
                    try:
                        want = int(requested)
                    except ValueError:
                        print(f"  [SSHExecutor] ⚠️ 本地 OPERATOR_AGENT_GPU={requested!r} "
                              f"不是合法卡号, 已忽略 (选卡仍按利用率自动)")
                    else:
                        if want != self._gpu_pin:
                            print(f"  [SSHExecutor] ⚠️ 本地设了 OPERATOR_AGENT_GPU={want}, "
                                  f"但自动选卡实际用 GPU {self._gpu_pin} —— "
                                  f"本地环境变量不影响控制端选卡, 实测卡号以上面那行为准")
        except Exception as e:
            if required:
                raise
            print(f"  [SSHExecutor] 选卡失败, 交由远端自动选择: {e}")
        return self._gpu_pin if self._gpu_pin >= 0 else None

    def _ssh_exec_json(self, payload: dict) -> dict:
        """通过 SSH 在远程执行 runner 脚本并解析 JSON 结果

        开着常驻会话时走会话 (`runner_server.py`), 否则每次调用新起一个远端进程。
        两条路**共用远端同一份分派** (`run_kernel.run_action`)。
        """
        if self._persistent:
            return self._session_call(payload)
        json_str = json.dumps(payload, ensure_ascii=False)
        if self.platform != "nvidia":
            # 非 NVIDIA 平台: 用厂商预装 conda python, 需要额外的 LD_LIBRARY_PATH
            remote_cmd = (
                f"mkdir -p {self.work_dir} && "
                f"export LD_LIBRARY_PATH=/data1/miniconda3/envs/vllm_xpu/xcudart/lib:"
                f"/data1/miniconda3/envs/vllm_xpu/lib:$LD_LIBRARY_PATH && "
                f"{self._python_cmd} {self.remote_runner_path}"
            )
        else:
            gpu = self._pinned_gpu()
            env = f"OPERATOR_AGENT_GPU={gpu} " if gpu is not None else ""
            verified_python = getattr(self, '_verified_python', None)
            if verified_python is not None:
                if verified_python != '.venv/bin/python':
                    raise ValueError('unrecognized preflight Python command')
                if type(gpu) is not int or gpu < 0:
                    raise ValueError('verified environment requires the preflight GPU pin')
                def shell_path(path):
                    return ('"$HOME"/' + shlex.quote(path[2:]) if path.startswith('~/')
                            else shlex.quote(path))
                remote_cmd = (f"cd {shell_path(self.work_dir)} && CUDA_VISIBLE_DEVICES={gpu} {env}"
                              f"{verified_python} {shell_path(self.remote_runner_path)}")
            else:
                remote_cmd = (
                    f"cd {self.work_dir} && {env}"
                    f"~/.local/bin/uv run python {self.remote_runner_path}"
                )
        output = self._ssh_exec(remote_cmd, stdin_data=json_str)
        for line in reversed(output.split("\n")):
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)
        raise ValueError(f"No JSON found in remote output: {output[:500]}")

    def _ncu_exec(self, payload: dict, remote_cmd: str, *, timeout: int) -> str:
        """SSH stdin -> NCU -> a fresh runner process, bypassing persistent sessions."""
        return self._ssh_exec(remote_cmd, stdin_data=json.dumps(payload, ensure_ascii=False),
                              timeout=timeout)

    def _remote_size(self, remote_path: str, timeout: int = 30):
        try:
            output = self._ssh_exec(f'stat -c %s {shlex.quote(remote_path)}',
                                    timeout=timeout)
        except Exception:                        # noqa: BLE001 - size is an extra check
            return None
        text = output.strip().splitlines()[-1] if output.strip() else ''
        return int(text) if text.isdigit() else None

    def _scp_fetch(self, remote_path: str, local: Path, timeout: int = 120) -> None:
        """Publish a fetched artifact only after completion and size verification."""
        local = Path(local)
        temporary = local.with_name(local.name + '.part')
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        scp_cmd = ["scp", "-o", "StrictHostKeyChecking=no"]
        if self.port:
            scp_cmd.extend(["-P", str(self.port)])
        if self.key_path:
            scp_cmd.extend(["-i", os.path.expanduser(self.key_path)])
        scp_cmd.extend([f"{self._ssh_target()}:{shlex.quote(remote_path)}", str(temporary)])
        active = self._profile_deadline
        if active is not None:
            timeout = max(1, min(timeout, int(active - time.monotonic())))
        try:
            subprocess.run(scp_cmd, capture_output=True, text=True, timeout=timeout, check=True)
            expected = self._remote_size(remote_path)
            actual = temporary.stat().st_size
            if expected is not None and actual != expected:
                raise OSError(f'remote size {expected} != fetched size {actual}')
            os.replace(temporary, local)
        except BaseException:
            try:
                temporary.unlink()
            except OSError:
                pass
            raise

    def _resolved_work_dir(self) -> str:
        """Resolve the remote work directory once so cleanup never depends on `~`."""
        if self._absolute_work_dir:
            return self._absolute_work_dir
        path = str(self.work_dir or '~/operator_agent')
        if not path.startswith('~'):
            self._absolute_work_dir = path
            return path
        from .ssh.paths import _remote_path
        output = self._ssh_exec('cd ' + _remote_path(path) + ' && pwd')
        resolved = output.strip().splitlines()[-1] if output.strip() else ''
        if not resolved.startswith('/'):
            raise RuntimeError('remote work dir did not resolve to an absolute path')
        self._absolute_work_dir = resolved
        return resolved

    def _cleanup_profile(self, remote_dir: str, grace: Optional[float] = None) -> str:
        """Terminate the remote profiler process group with a cleanup-only grace period."""
        budget = CLEANUP_GRACE_S if grace is None else max(0.0, float(grace))
        if budget <= 0:
            return 'skipped:no_grace'
        directory = shlex.quote(remote_dir)
        command = (f'if [ -f {directory}/pid ]; then '
                   f'kill -TERM -$(cat {directory}/pid) 2>/dev/null || true; sleep 1; '
                   f'kill -KILL -$(cat {directory}/pid) 2>/dev/null || true; fi; true')
        try:
            self._ssh_exec(command, timeout=max(1, int(budget)),
                           beyond_business_deadline=True)
            return 'attempted'
        except Exception as error:               # noqa: BLE001 - reported, not raised
            return f'failed:{type(error).__name__}'

    def cleanup_profile(self, artifact_dir) -> str:
        return cleanup_profile_transport(Path(artifact_dir) / 'transport.json')

    def profile(self, kernel_code: str, input_spec: dict, *, artifact_dir: Path,
                timeout: int = 300, ncu_path: Optional[str] = None,
                range_name: str = "candidate", metric_group: str = "basic", kind: str = "ncu",
                deadline: Optional[float] = None) -> dict:
        """Capture one NCU or NSYS report under a single absolute deadline."""
        from .profiling.ncu_profile import METRIC_GROUPS
        if self.platform != "nvidia":
            return dict(ok=False, error='profile_unsupported',
                        detail='NCU profile currently requires the NVIDIA runner',
                        started_at=time.time(), finished_at=time.time())
        timeline = kind == 'nsys'
        self.require(Cap.NSYS_PROFILE if timeline else Cap.NCU_PROFILE)
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        deadline = float(deadline) if deadline is not None else time.monotonic() + timeout
        cleanup = None
        cleanup_s = None
        remote_dir = None
        previous_deadline = self._profile_deadline
        self._profile_deadline = deadline
        try:
            if deadline - time.monotonic() < 5:
                return dict(ok=False, error='profile_timeout',
                            detail='deadline exhausted before deployment',
                            started_at=started, finished_at=time.time())
            if not self._deployed and not self.deploy():
                return dict(ok=False, error='deploy_failed',
                            detail='remote runner deployment failed')
            if deadline - time.monotonic() < 5:
                return dict(ok=False, error='profile_timeout',
                            detail='deadline exhausted during deployment',
                            started_at=started, finished_at=time.time())
            ncu = (os.environ.get('REMOTE_NSYS_PATH', '/usr/local/cuda/bin/nsys')
                   if timeline else ncu_path or os.environ.get('REMOTE_NCU_PATH'))
            if not ncu:
                ncu = self._ssh_exec(
                    'if test -x /usr/local/cuda/bin/ncu; then echo /usr/local/cuda/bin/ncu; '
                    'else command -v ncu || echo MISSING; fi').strip()
                ncu = ncu.splitlines()[0] if ncu else ''
                if ncu == 'MISSING':
                    return dict(ok=False, error='ncu_missing', detail='NCU unavailable on target')
                ncu = ncu or '/usr/local/cuda/bin/ncu'
            work_dir = self._resolved_work_dir()
            token = secrets.token_hex(8)
            remote_dir = f'{work_dir}/profile-{artifact_dir.name}-{token}'
            self._ssh_exec(f'mkdir -p {shlex.quote(remote_dir)}')
            transport = dict(
                schema='operator-profile-transport-v1', host=self.host,
                port=self.port, user=self.user, key_path=self.key_path, work_dir=work_dir,
                remote_dir=remote_dir, pid_path=f'{remote_dir}/pid',
                created_at=time.time())
            try:
                (artifact_dir / 'transport.json').write_text(
                    json.dumps(transport, ensure_ascii=False, sort_keys=True),
                    encoding='utf-8')
            except OSError:
                pass
            if input_spec.get('protocol') == 'qwen-bf16-capture-v1':
                from ..decide.bench_cases import QWEN_TIMING, SWIGLU_SAMPLES
                shape = tuple(input_spec['shape'])
                if shape in QWEN_TIMING:
                    stem = f'{shape[0]}x{shape[1]}'
                elif shape in SWIGLU_SAMPLES.values() and shape[1] != 1:
                    stem = f'swiglu-{shape[1]}-prefill'
                else:
                    raise ValueError('Unknown captured shape')
                local = Path(os.environ['OPERATOR_AGENT_QWEN_CASES']) / (stem+'.bf16')
                self._scp(local, remote_dir + '/inputs.bf16', timeout=max(1, int(deadline-time.monotonic())))
            payload = {"action": "profile", "code": kernel_code,
                       "inputs_spec": input_spec,
                       "result_path": f'{remote_dir}/result.json',
                       "range_name": range_name, "warmup": 3, "decoy": True}
            gpu = self._pinned_gpu()
            capture_identity = {}
            if type(gpu) is int:
                details = self._ssh_exec(
                    'id -u; nvidia-smi -i ' + str(gpu) +
                    ' --query-gpu=uuid,driver_version --format=csv,noheader').splitlines()
                if len(details) >= 2 and details[0].isdigit() and ',' in details[1]:
                    observed, driver = map(str.strip, details[1].split(',', 1))
                    capture_identity = dict(uid=details[0], driver=driver, uuid=observed)
            exports = []
            if type(gpu) is int:
                exports.append(f'CUDA_VISIBLE_DEVICES={gpu}')
                exports.append(f'OPERATOR_AGENT_GPU={gpu}')
            export_cmd = ('export ' + ' '.join(exports) + '; ') if exports else ''
            python_cmd = ('.venv/bin/python'
                          if getattr(self, '_verified_python', None) == '.venv/bin/python'
                          else '~/.local/bin/uv run python')
            metrics = ','.join(METRIC_GROUPS[metric_group])
            report = f'{remote_dir}/report'
            tmp_dir = shlex.quote(remote_dir + '/tmp')
            inner = (
                f'echo $$ > {shlex.quote(remote_dir + "/pid")}; '
                f'cd {shlex.quote(work_dir)} || exit 1; {export_cmd}'
                f'mkdir -p {tmp_dir}; export TMPDIR={tmp_dir}; '
                f'exec {shlex.quote(ncu)} --target-processes all --nvtx '
                f'--nvtx-include {shlex.quote(range_name + "/")} --metrics {metrics} '
                f'--cache-control none --clock-control none -o {shlex.quote(report)} '
                f'--csv --page raw --print-units base {python_cmd} {shlex.quote(self.remote_runner_path)}'
            )
            if timeline:
                args = [ncu, 'profile', '--sample=none', '--cpuctxsw=none',
                        '--trace=cuda,nvtx', '--output=' + report]
                inner = (f'echo $$ > {shlex.quote(remote_dir + "/pid")}; '
                         f'cd {shlex.quote(work_dir)} || exit 1; {export_cmd}'
                         f'mkdir -p {tmp_dir}; export TMPDIR={tmp_dir}; '
                         f'exec {shlex.join(args)} {python_cmd} {shlex.quote(self.remote_runner_path)}')
            command = (f'setsid bash -c {shlex.quote(inner)} '
                       f'> {shlex.quote(remote_dir + "/raw.csv")} '
                       f'2> {shlex.quote(remote_dir + "/ncu.log")}; '
                       f'echo $? > {shlex.quote(remote_dir + "/rc")}')
            remaining = max(1, deadline - time.monotonic())
            try:
                self._ncu_exec(payload, command, timeout=int(remaining))
            except subprocess.TimeoutExpired:
                cleanup_started = time.monotonic()
                cleanup = self._cleanup_profile(remote_dir)
                cleanup_s = time.monotonic() - cleanup_started
                return dict(ok=False, error='profile_timeout',
                            detail='Profiler capture exceeded the task deadline',
                            cleanup=cleanup, cleanup_s=cleanup_s,
                            cleanup_grace_s=CLEANUP_GRACE_S,
                            started_at=started, finished_at=time.time())
            remaining = max(1, deadline - time.monotonic())
            post = (f'{shlex.quote(ncu)} --version > '
                    f'{shlex.quote(remote_dir + "/ncu-version.txt")} 2>&1; '
                    f'{shlex.quote(ncu)} --import {shlex.quote(report + ".ncu-rep")} '
                    f'--csv --page raw --print-units base > {shlex.quote(remote_dir + "/reexport.csv")} '
                    f'2>> {shlex.quote(remote_dir + "/ncu.log")}')
            if timeline:
                post = (f'cd {shlex.quote(remote_dir)} && '
                        f'{shlex.quote(ncu)} --version > version.txt && '
                        f'{shlex.quote(ncu)} export --type=sqlite --output=report.sqlite '
                        'report.nsys-rep >>raw.csv 2>>ncu.log; echo $? > export.rc')
            try:
                self._ssh_exec(post, timeout=int(min(60, remaining)))
            except subprocess.TimeoutExpired:
                cleanup_started = time.monotonic()
                cleanup = self._cleanup_profile(remote_dir)
                cleanup_s = time.monotonic() - cleanup_started
                return dict(ok=False, error='profile_timeout',
                            detail='post-capture export exceeded the task deadline',
                            cleanup=cleanup, cleanup_s=cleanup_s,
                            cleanup_grace_s=CLEANUP_GRACE_S,
                            started_at=started, finished_at=time.time())
            required = ('raw.csv', 'report.ncu-rep', 'reexport.csv', 'result.json', 'rc')
            optional = ('ncu.log', 'ncu-version.txt')
            if timeline:
                required = ('rc', 'export.rc', 'version.txt', 'result.json',
                            'report.nsys-rep', 'report.sqlite')
                optional = ('ncu.log', 'raw.csv')
                sizes = self._ssh_exec(f'cd {shlex.quote(remote_dir)} && stat -c %s * 2>/dev/null',
                                       timeout=max(1, int(deadline - time.monotonic())))
                if not sizes.strip() or sum(map(int, sizes.split())) > 64 << 20:
                    return dict(ok=False, error='nsys_size', detail='Invalid or oversized NSYS output')
            fetch_failed = []
            for name in required + optional:
                left = deadline - time.monotonic()
                if left < 1:
                    break
                try:
                    self._scp_fetch(f'{remote_dir}/{name}', artifact_dir / name,
                                    timeout=int(min(120, left)))
                except (OSError, subprocess.SubprocessError) as error:
                    if name in required:
                        fetch_failed.append(f'{name}:{type(error).__name__}')
            missing = [name for name in required if not (artifact_dir / name).is_file()]
            if timeline:
                def read(name):
                    path = artifact_dir / name
                    return path.read_text(errors='replace').strip() if path.is_file() else ''
                log = (read('ncu.log') + read('raw.csv')).lower()
                return dict(ok=not missing and read('rc') == read('export.rc') == '0',
                            error='nsys_permission' if 'permission' in log else 'nsys_capture',
                            detail=log[-400:], capture_identity=capture_identity,
                            version=read('version.txt'), command=args, missing=missing)
            if fetch_failed:
                return dict(ok=False, error='profile_fetch_failed',
                            detail='required artifact fetch failed: ' + ', '.join(fetch_failed),
                            missing=missing, remote_dir=remote_dir, cleanup=cleanup,
                            started_at=started, finished_at=time.time())
            rc_text = ((artifact_dir / 'rc').read_text().strip()
                       if (artifact_dir / 'rc').is_file() else '')
            version_text = ((artifact_dir / 'ncu-version.txt').read_text()
                            if (artifact_dir / 'ncu-version.txt').is_file() else '')
            version = next((line.strip() for line in version_text.splitlines()
                            if 'NVIDIA Nsight Compute' in line or line.strip().startswith('Version')),
                           None)
            return dict(ok=(rc_text == '0' and not missing), rc=rc_text,
                        missing=missing, remote_dir=remote_dir,
                        cleanup=cleanup, cleanup_s=cleanup_s,
                        cleanup_grace_s=CLEANUP_GRACE_S if cleanup is not None else None,
                        ncu=ncu, ncu_version=version, gpu=gpu, capture_identity=capture_identity,
                        command=['ncu', '--target-processes', 'all', '--nvtx',
                                 '--nvtx-include', range_name + '/',
                                 '--metrics', metrics, '--cache-control', 'none',
                                 '--clock-control', 'none', '-o', 'report',
                                 '--csv', '--page', 'raw', '--print-units', 'base'],
                        started_at=started, finished_at=time.time(),
                        artifact_dir=str(artifact_dir))
        except subprocess.TimeoutExpired:
            if remote_dir is not None and cleanup is None:
                cleanup_started = time.monotonic()
                cleanup = self._cleanup_profile(remote_dir)
                cleanup_s = time.monotonic() - cleanup_started
            return dict(ok=False, error='profile_timeout',
                        detail=f'NCU run exceeded {timeout}s', cleanup=cleanup,
                        cleanup_s=cleanup_s, started_at=started, finished_at=time.time())
        except Exception as error:               # noqa: BLE001 - reported, not raised
            if remote_dir is not None and cleanup is None:
                cleanup_started = time.monotonic()
                cleanup = self._cleanup_profile(remote_dir)
                cleanup_s = time.monotonic() - cleanup_started
            return dict(ok=False, error='profile_transport',
                        detail=f'{type(error).__name__}: {error}', cleanup=cleanup,
                        cleanup_s=cleanup_s, started_at=started, finished_at=time.time())
        finally:
            if remote_dir and input_spec.get('protocol') == 'qwen-bf16-capture-v1':
                try:
                    self._ssh_exec('rm -f -- ' + shlex.quote(remote_dir + '/inputs.bf16'),
                                   timeout=5, beyond_business_deadline=True)
                except Exception as error:
                    import warnings
                    warnings.warn(f'Profile input cleanup failed: {error}', RuntimeWarning)
            self._profile_deadline = previous_deadline

    # ── 常驻会话 (可选路径, 默认关闭) ──────────────────────────────
    def _session_server_path(self) -> str:
        """服务端脚本与 runner 同目录 (部署清单里它排在 runner 之后)"""
        return str(PurePosixPath(self.remote_runner_path).parent / "runner_server.py")

    def _session_argv(self, remote_cmd: str) -> list:
        """会话进程的 argv。

        单独一个方法是为了留一条**离线可测的接缝**: 用例把「远端」换成本地一段进程,
        就能把握手/超时/错位/EOF 四态全试出来, 不必有 SSH 或 GPU。
        """
        return self._build_ssh_base() + [remote_cmd]

    def _start_session(self) -> _RemoteSession:
        if not self._session_init_lock.acquire(timeout=self.timeout):
            raise SessionError("timeout", "等待会话启动锁超时", phase="startup")
        try:
            return self._start_session_locked()
        finally:
            self._session_init_lock.release()

    def _start_session_locked(self) -> _RemoteSession:
        if self._pending_session is not None:
            raise SessionError("broken", "旧会话尚未确认远端静默; 禁止新建/重试", phase="recovery")
        if self._session is not None and self._session.alive:
            return self._session
        if self._session is not None:
            raise SessionError("broken", "会话已失效; 先 close 并确认远端静默，禁止自动重试",
                               phase="recovery")
        if not self._deployed:
            self.deploy()               # 服务端脚本必须先到远端
        gpu = self._pinned_gpu()
        token = secrets.token_hex(16)
        env = f"OPERATOR_AGENT_SESSION_TOKEN={token} "
        env += f"OPERATOR_AGENT_GPU={gpu} " if gpu is not None else ""
        # `-u` 不是可选项: 行协议上任何缓冲都会表现成「第一次调用就超时」。
        if getattr(self, '_verified_python', None) == '.venv/bin/python':
            from .ssh.paths import _remote_path
            remote_cmd = (f"cd {_remote_path(self.work_dir)} && {env}.venv/bin/python -u "
                          f"{_remote_path(self._session_server_path())}")
        else:
            remote_cmd = (f"cd {self.work_dir} && {env}"
                          f"~/.local/bin/uv run python -u {self._session_server_path()}")
        sess = _RemoteSession(self._session_argv(remote_cmd),
                              timeout=self.timeout, label=self.name, owner_token=token)
        from ..execute.backend_ownership import session_starting, session_ready
        session_starting()
        sess.start()
        self._session = sess  # Own the process even if the handshake fails.
        if not self._session_atexit_registered:
            atexit.register(self.close)
            self._session_atexit_registered = True
        # 握手: 确认服务端真的起来了, 并把它**钉住的那张卡**记下来。选卡发生在 runner
        # import 时 (它在那儿设 CUDA_VISIBLE_DEVICES), 所以一次会话固定在同一张卡上 ——
        # 对可比性是好事, 但「固定在哪张」必须是个读数, 不能是推断。
        try:
            hello = sess.call({"action": "ping"})
            if not hello.get("pong"):
                raise SessionError("eof", f"服务端没有应答握手: {hello!r}")
            required = os.environ.get('OPERATOR_AGENT_REQUIRED_GPU', '').strip()
            if required and (type(hello.get('selected_gpu')) is not int
                             or hello['selected_gpu'] != gpu):
                raise SessionError('broken', '远端握手所选 GPU 不符合固定设备', phase='startup')
            session_ready(sess.identity)
        except BaseException:
            self._session, self._pending_session = None, sess
            sess.close(grace=.2)
            raise
        self.session_gpu = hello.get("selected_gpu")
        self._session = sess
        return sess

    def _session_call(self, payload: dict) -> dict:
        return self._start_session().call(payload)

    def _exact_inputs(self, inputs):
        return prepare_inputs(inputs) if self._persistent and self.platform == "nvidia" else encode_json_inputs(inputs)

    def _cleanup_session_owner(self, sess, grace):
        if not sess.identity:
            return {"quiescent": False, "reason": "runner identity unavailable; no remote signal sent"}
        control = str(PurePosixPath(self.remote_runner_path).parent / "session_control.py")
        if getattr(self, '_verified_python', None) == '.venv/bin/python':
            from .ssh.paths import _remote_path
            prefix = f"cd {_remote_path(self.work_dir)} && .venv/bin/python {_remote_path(control)} "
        else:
            prefix = f"cd {self.work_dir} && ~/.local/bin/uv run --no-sync python {control} "
        cmd = (prefix +
               f"--identity {shlex.quote(json.dumps(sess.identity))} "
               f"--token {shlex.quote(sess.owner_token)} --grace {max(.01, grace * .5)}")
        try:
            proc = subprocess.run(self._session_argv(cmd), capture_output=True,
                                  text=True, timeout=grace)
            if proc.returncode != 0:
                return {"quiescent": False, "reason": "ownership control command failed"}
            result = json.loads(proc.stdout)
            if not isinstance(result, dict) or type(result.get("quiescent")) is not bool:
                raise ValueError("invalid ownership cleanup response")
            return result
        except Exception as exc:
            # Never expose control argv (session token / connection secrets).
            return {"quiescent": False, "reason": f"ownership control failed: {type(exc).__name__}"}

    def close(self, grace: float = 10.0) -> dict:
        """Bounded local + independently verified owned-remote teardown.

        Failed cleanup is latched: a later close may retry ONLY lifecycle control,
        never the uncertain GPU request. No identity => no broad kill / no proof.
        """
        deadline = time.monotonic() + max(0.0, grace)
        if not self._session_init_lock.acquire(timeout=max(0.0, grace)):
            return {"quiescent": False, "reason": "session startup still in progress"}
        try:
            sess = self._session or self._pending_session
            if sess is None:
                return self.last_session_cleanup or {"quiescent": True, "session_created": False}
            self._session, self._pending_session = None, sess
            self.session_gpu = None
            local = sess.close(grace=max(0.0, (deadline - time.monotonic()) * .25))
            remaining = deadline - time.monotonic()
            remote = (self._cleanup_session_owner(sess, remaining) if remaining > 0
                      else {"quiescent": False, "reason": "cleanup deadline reached"})
            result = {**local, "remote": remote,
                      "quiescent": local["local_quiescent"] is True and remote.get("quiescent") is True}
            self.last_session_cleanup = result
            if result["quiescent"] is True:
                self._pending_session = None
            return result
        finally:
            self._session_init_lock.release()

    def _setup_uv_env(self) -> bool:
        """在远程工作目录下自动配置 uv 环境 (nvidia)，或使用厂商预装 conda 环境 (其他平台)"""
        if self._uv_setup:
            return True

        if self.platform != "nvidia":
            # 非 NVIDIA 平台使用预装 conda 环境，只需创建工作目录和修复 JIT 缓存权限
            print(f"  [SSHExecutor] {self.platform} 平台，使用预配置 conda 环境: {self.work_dir}")
            try:
                self._ssh_exec(f"mkdir -p {self.work_dir}")
                fix_cmd = (
                    "mkdir -p /tmp/xpujitc-temp /tmp/kXPU3 /tmp/.xblas_cache; "
                    "sudo -n chmod -R 777 /tmp/xpujitc-temp /tmp/kXPU3 /tmp/.xblas_cache 2>/dev/null; "
                    "touch /tmp/.xblas_jit.lock && chmod 777 /tmp/.xblas_jit.lock 2>/dev/null; "
                    "true"
                )
                self._ssh_exec(fix_cmd)
                self._uv_setup = True
                return True
            except Exception as e:
                # 旧写法在这里 print 一行「警告」然后 `_uv_setup = True; return True`
                # (doc 49 §3.3 S7): 工作目录建不起来 = 后面每一次 scp 都会失败, 而
                # `deploy()` 读的是本函数的返回值, 于是它先被告知「环境就绪」。
                # 更糟的是 `_uv_setup = True` 会把这句谎话**缓存住** —— 第二次调用在
                # 函数第一行就 return True, 连再试一次都没有。
                # `fix_cmd` 以 `; true` 收尾, 它自己不会失败; 走到这里就是传输层坏了。
                print(f"  [SSHExecutor] {self.platform} 环境配置失败, 不报成功: {e}")
                return False

        if os.environ.get("OPERATOR_AGENT_INSTALLED_PY312") == "1":
            from ..core.runtime_pin import matches
            from .ssh.paths import _remote_path
            observed = self._ssh_exec(
                f"cd {_remote_path(self.work_dir)} && .venv/bin/python -I -c "
                "'import sys,torch; print(sys.version_info[:2] == (3,12), torch.__version__)'"
            ).strip().splitlines()[-1].split()
            if len(observed) != 2 or observed[0] != 'True' or not matches(observed[1]):
                raise RuntimeError('Installed Python 3.12 or pinned torch mismatch')
            self._verified_python = '.venv/bin/python'
            self._uv_setup = True
            return True

        print(f"  [SSHExecutor] 开始配置远程 uv 环境: {self.work_dir}")

        try:
            self._ssh_exec(f"mkdir -p {self.work_dir}")
            print(f"  [SSHExecutor] 创建工作目录: {self.work_dir}")
        except Exception as e:
            print(f"  [SSHExecutor] 创建目录失败: {e}")
            return False

        try:
            self._ssh_exec("test -f ~/.local/bin/uv")
            print(f"  [SSHExecutor] uv 已安装")
        except RuntimeError:
            print(f"  [SSHExecutor] 安装 uv...")
            try:
                self._ssh_exec("curl -LsSf https://astral.sh/uv/install.sh | sh")
                print(f"  [SSHExecutor] uv 安装成功")
            except Exception as e:
                print(f"  [SSHExecutor] uv 安装失败: {e}")
                return False

        try:
            self._ssh_exec(f"test -f {self.work_dir}/pyproject.toml")
            print(f"  [SSHExecutor] uv 项目已初始化")
        except RuntimeError:
            print(f"  [SSHExecutor] 初始化 uv 项目...")
            try:
                python_path = self._ssh_exec("which python3").strip()
                self._ssh_exec(
                    f"cd {self.work_dir} && ~/.local/bin/uv init --python {python_path}"
                )
                print(f"  [SSHExecutor] uv 项目初始化成功")
            except Exception as e:
                print(f"  [SSHExecutor] uv 项目初始化失败: {e}")
                return False

        # .python-version 必须在 uv add 之前与 uv init 所用的解释器对齐。
        # 放后面会导致残留的错误 pin 先让 uv add 失败并 return，本段永远执行不到。
        # 写死 3.12 会让 uv 去下载不存在的 CPython 3.12 (镜像 404) 而全盘失败。
        try:
            pyver = self._ssh_exec(
                "python3 -c 'import sys;print(\"%d.%d\"%sys.version_info[:2])'"
            ).strip().splitlines()[-1]
            self._ssh_exec(
                f"echo '{pyver}' > {self.work_dir}/.python-version"
            )
            print(f"  [SSHExecutor] 固定 .python-version = {pyver} (与远端解释器一致)")
        except Exception as e:
            # 同 S7 的第 5 处: 这一段的**全部意义**是把 `.python-version` 对齐到远端
            # 解释器 (上一段注释记着残留错误 pin 会让 `uv add` 全盘失败)。写不进去却
            # 继续往下走、最后 `return True`, 等于「防某个已知失败的步骤没做成, 而
            # 调用方被告知环境已就绪」。这里没有「保守值」可用 —— 不知道 uv 实际用了
            # 哪个解释器, 就是不知道。
            print(f"  [SSHExecutor] 固定 .python-version 失败, 不继续装依赖: {e}")
            return False

        # ── 依赖必须钉版本 ──
        # 原来这里是 `uv add numpy torch triton`，没有约束: 每次新建/复用工作目录都会
        # 装到当时最新的 patch。2026-11-08 在 H20 上就是这一步把 2.14.0 升成了 2.14.1,
        # 参考身份门随即 fail closed, attention 与 layernorm v2 整条链停在 L2 之前。
        # 版本号只能从 `core.runtime_pin` 读 —— 与 `reference_contract.PINNED_RUNTIME`
        # 同一个真源, 部署侧不许自己记一份。
        from ..core.runtime_pin import TORCH_VERSION, matches, torch_requirement
        try:
            requirement = torch_requirement()
        except Exception as e:
            print(f"  [SSHExecutor] 读不到运行时 pin, 不装依赖: {e}")
            return False
        try:
            self._ssh_exec(
                f"cd {self.work_dir} && ~/.local/bin/uv add numpy {requirement} triton"
            )
            print(f"  [SSHExecutor] 依赖安装成功 ({requirement})")
        except Exception as e:
            print(f"  [SSHExecutor] 依赖安装失败: {e}")
            return False

        # 装上不等于装对: 需求串是 `torch==2.14.0`, 身份门认的是 `2.14.0+cu130`。
        # 中间还隔着镜像、wheel 构建与残留锁文件, 所以回读一次再放行 —— 宁可部署失败,
        # 也不要让"以为环境就绪"变成三分钟后的一个 identity mismatch。
        try:
            observed = self._ssh_exec(
                f"cd {self.work_dir} && .venv/bin/python -c "
                f"'import torch; print(torch.__version__)'"
            ).strip().splitlines()[-1].strip()
        except Exception as e:
            print(f"  [SSHExecutor] 回读 torch 版本失败: {e}")
            return False
        if not matches(observed):
            print(f"  [SSHExecutor] 装到的 torch 不是受信版本: {observed!r} != "
                  f"{TORCH_VERSION!r} —— 拒绝把环境标记为就绪")
            return False
        print(f"  [SSHExecutor] torch 版本已核对: {observed}")

        self._uv_setup = True
        print(f"  [SSHExecutor] uv 环境配置完成: {self.work_dir}")
        return True

    def _remote_files(self) -> list:
        """需要部署到远端的 (本地路径, 远端路径) 列表, 按推送顺序排列

        runner 的同级依赖必须排在 runner 前面: 这样一次部署即使中途失败, 也只会
        出现「新依赖 + 旧 runner」(能跑), 不会出现「新 runner + 缺依赖」(直接
        ImportError)。
        """
        repo_root = Path(__file__).resolve().parents[2]
        remote_dir = str(PurePosixPath(self.remote_runner_path).parent)
        files = [
            # L2 数值门的容差表与判定式, runner 以同级模块 import
            (repo_root / "operator_agent" / "core" / "tolerance.py",
             f"{remote_dir}/tolerance.py"),
            # 静态守卫的「适用性」判据 (CHECKLOG I65): anticheat 顶层 import 它,
            # 所以必须排在 anticheat **前面** —— 否则远端会得到「新 anticheat + 缺依赖」
            (repo_root / "operator_agent" / "core" / "source_lang.py",
             f"{remote_dir}/source_lang.py"),
            # 运行时反作弊屏蔽, 与控制端 static_audit 共用同一份禁用清单
            (repo_root / "operator_agent" / "decide" / "anticheat.py",
             f"{remote_dir}/anticheat.py"),
            # I68 跨进程占卡声明: run_kernel 顶层 import 它 ⇒ 排在 runner 前面
            # (半途失败只会「新依赖 + 旧 runner」, 不会「新 runner + 缺依赖」)
            (repo_root / "remote_scripts" / "gpu_claim.py",
             f"{remote_dir}/gpu_claim.py"),
        ]
        if self.platform == "nvidia":
            # Exact L2 JSON/storage codecs are shared sources, before their consumer.
            # 2026-10-31: operator_agent/ 分了层，本地路径带子目录、远端部署名仍是裸名
            # (runner 按裸模块名 import)。这两个身份不能混成一个变量。
            files.extend((repo_root / "operator_agent" / rel, f"{remote_dir}/{rel.split('/')[-1]}")
                         for rel in ("decide/input_fidelity.py", "decide/remote_input_fidelity.py",
                                     "decide/session_inputs.py", "decide/cuda_ruler_profile.py",
                                     "decide/cuda_calibration.py", "decide/compile_evidence.py"))
            files.append((repo_root / "remote_scripts" / "session_control.py",
                          f"{remote_dir}/session_control.py"))
            files.extend((repo_root / "operator_agent" / rel, f"{remote_dir}/{rel.split('/')[-1]}")
                         for rel in ("decide/builtin_layernorm.py",
                                     "decide/builtin_fused_layernorm_residual.py",
                                     "decide/reference_contract.py"))
        files.append((repo_root / "remote_scripts" / self._runner_script,
                      self.remote_runner_path))
        if self.platform == "nvidia":
            # 常驻服务排在 runner **之后**: 它 import run_kernel 并调 `run_action`, 所以
            # 半途失败时必须是「新 runner + 无服务端」(一次性路径照跑), 不能反过来
            # (服务端在而 `run_action` 不在 ⇒ 会话一开就炸)。非 nvidia 不加:
            # run_kernel_xpu.py 用 dispatch 字典, 没有 run_action。
            files.append((repo_root / "remote_scripts" / "runner_server.py",
                          f"{remote_dir}/runner_server.py"))
        return files

    def _remote_hashes(self, paths: list) -> dict:
        """一次 SSH 往返取回多个远端文件的 sha256 前 12 位; 不存在的记为空串"""
        py = self._python_cmd if self._python_cmd else "python3"
        script = (
            "import hashlib, os\n"
            f"for p in {paths!r}:\n"
            # 远端路径默认是 ~/operator_agent/... 形式。shell 与 scp 会展开 ~,
            # 但 python 的 open() 不会 —— 少了这一行 hash 查询会恒定失败, 于是
            # 每个任务都白推一次脚本 (改动前的实现就是这个状态)。
            "    q = os.path.expanduser(p)\n"
            "    try:\n"
            "        with open(q, 'rb') as f:\n"
            "            print(p, hashlib.sha256(f.read()).hexdigest()[:12])\n"
            "    except OSError:\n"
            "        print(p, '')\n"
        )
        try:
            out = self._ssh_exec(f"{py} -c {shlex.quote(script)}")
        except RuntimeError:
            return {p: "" for p in paths}
        hashes = {}
        for line in out.splitlines():
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                hashes[parts[0]] = parts[1]
        return hashes

    def _scp(self, local: Path, remote_path: str, *, timeout=60) -> None:
        scp_cmd = ["scp", "-o", "StrictHostKeyChecking=no"]
        if self.port:
            scp_cmd.extend(["-P", str(self.port)])
        if self.key_path:
            scp_cmd.extend(["-i", os.path.expanduser(self.key_path)])
        scp_cmd.extend([str(local), f"{self._ssh_target()}:{remote_path}"])
        subprocess.run(scp_cmd, capture_output=True, text=True, timeout=timeout, check=True)

    def deploy(self) -> bool:
        """部署 runner 及其同级依赖到远程服务器 (逐文件按内容 hash 判断是否需要更新)"""
        if os.environ.get('OPERATOR_AGENT_EXISTING_REMOTE_ONLY') == '1':
            # Frozen S4 admission: inspect the existing environment, never mkdir,
            # install, sync or overwrite remote files. A mismatch is a hard stop.
            from .ssh.paths import _remote_path
            if self.platform != 'nvidia' or self._pinned_gpu() is None:
                raise HardwareProbeFailed(self.name, 'existing remote requires a pinned NVIDIA GPU')
            self._ssh_exec(f'test -x {_remote_path(self.work_dir)}/.venv/bin/python')
            files = self._remote_files()
            expected = {remote: hashlib.sha256(Path(local).read_bytes()).hexdigest()
                        for local, remote in files}
            paths = list(expected)
            source = ('import hashlib,os\n'
                      f'for p in {paths!r}:\n'
                      ' try:\n'
                      '  with open(os.path.expanduser(p),"rb") as f: print(p,hashlib.sha256(f.read()).hexdigest())\n'
                      ' except OSError: print(p, "")\n')
            output = self._ssh_exec('python3 -c '+shlex.quote(source))
            actual = {}
            for line in output.splitlines():
                pieces = line.rsplit(' ', 1)
                if len(pieces) == 2:
                    actual[pieces[0]] = pieces[1]
            if not expected or any(actual.get(path) != digest for path, digest in expected.items()):
                raise HardwareProbeFailed(self.name, 'existing runner files missing or changed')
            self._verified_python = '.venv/bin/python'
            self._uv_setup = self._deployed = True
            return True
        if not self._setup_uv_env():
            print(f"  [SSHExecutor] 环境配置失败，跳过部署")
            return False

        files = self._remote_files()
        missing = [str(local) for local, _ in files if not local.exists()]
        if missing:
            print(f"  [SSHExecutor] 本地脚本不存在: {', '.join(missing)}")
            return False

        local_hashes = {
            remote: hashlib.sha256(local.read_bytes()).hexdigest()[:12]
            for local, remote in files
        }
        remote_hashes = self._remote_hashes([remote for _, remote in files])

        stale = [remote for remote in local_hashes
                 if remote_hashes.get(remote, "") != local_hashes[remote]]
        if not stale:
            self._deployed = True
            print(f"  [SSHExecutor] 远程脚本已是最新 "
                  f"(hash={local_hashes[self.remote_runner_path]}): {self.remote_runner_path}")
            return True

        try:
            # 按 _remote_files() 的顺序推: 依赖先于 runner
            for local, remote in files:
                if remote in stale:
                    action = "更新" if remote_hashes.get(remote) else "部署"
                    self._scp(local, remote)
                    print(f"  [SSHExecutor] 脚本已{action}到 {self.host}:{remote} "
                          f"(hash={local_hashes[remote]})")
            self._deployed = True
            return True
        except Exception as e:
            print(f"  [SSHExecutor] 部署失败: {e}")
            return False

    def probe_connection(self) -> tuple:
        """探一次连通性, 返回 `(ok, reason)`

        `reason` 必须带出来: 旧的 `check_connection() -> bool` 把异常吞成一个 False,
        于是「连不上」在日志里只剩一行 print, 而**为什么**连不上 (DNS? 认证? 超时?)
        永远查不到。降级梯子的每一级都要把这个 reason 记进 `Resolution.attempts`
        (doc 49 §3.3 S3/S4; DSH postmortem 0004: 保留下层拥有的结构化失败)。
        """
        try:
            self._ssh_exec("echo ok")
            return True, ""
        except Exception as e:
            # `reason` 会进 `Resolution.attempts` 并被打印 (doc 49 §7.8 末那条 ⚠️ 说的就是
            # 这一格: 「谁要把解析结果入库, 必须先剥路径」)。这里先过掩码, 那条尾巴就不会
            # 在被入库的那天变成第一次泄漏 (#102 第 2 片)。
            return False, safe_error_text(e, with_class=True)

    @property
    def selected_gpu(self) -> Optional[int]:
        """`_pinned_gpu()` 已经解析出来的那张卡; 没解析出来就回 None

        刻意**不**在这里触发一次选卡: 这是一个给报表读的只读视图, 触发往返会让「问它在用
        哪张卡」变成「再花一次 ssh」。`_gpu_pin` 的三态 (None 未解析 / -1 解析过但不固定 /
        >=0 固定该号) 在这里折叠成两态, 因为 -1 与「还没解析」对读者的意思是一样的:
        **这一轮没有固定卡号** (doc 49 §7.12)。
        """
        pin = self._gpu_pin
        return pin if pin is not None and pin >= 0 else None

    @property
    def selected_gpu_uuid(self) -> Optional[str]:
        return self._gpu_uuid if self._gpu_pin is not None and self._gpu_pin >= 0 else None

    def lock_identity(self) -> str:
        """按**目标机器**取键, 不带 platform: 锁保护的是那张卡, 不是那份配置"""
        return f"ssh:{self._ssh_target()}"

    def ensure_environment(self, required_pips: Optional[list] = None) -> tuple:
        """
        前置环境自检 + 自动配置 + 返回依赖清单

        流程:
        1. deploy() 安装 uv + 基础依赖 + 同步 run_kernel.py (已含 hash 同步)
        2. EnvironmentChecker 全链路自检 (ssh→uv→python→torch→triton→cuda→gpu)
        3. 缺失依赖按需 uv add 自动安装
        4. 仍失败则返回 (False, 依赖清单文本) 供用户人工配置

        Returns:
            (all_passed, manifest_text)
        """
        # 步骤 1: uv 环境 + 脚本部署 (deploy 内部会按 hash 同步)
        if not self.deploy():
            report = EnvironmentReport()
            report.add(CheckItem("deploy", False, "uv 环境配置或脚本部署失败",
                                 fix_hint=f"检查远程工作目录 {self.work_dir} 权限与网络"))
            return False, report.dependency_manifest()

        # 步骤 2: 全链路自检
        checker = EnvironmentChecker(self._ssh_exec, self._uv_path, self.work_dir)
        report = checker.check(required_pips=required_pips or [])

        # 步骤 3: 缺失的 pip 依赖尝试自动安装
        missing = [it.name.split("dep:")[1] for it in report.items
                   if not it.passed and it.name.startswith("dep:")]
        if missing:
            print(f"  [SSHExecutor] 尝试自动安装缺失依赖: {missing}")
            try:
                self._ssh_exec(
                    f"cd {self.work_dir} && {self._uv_path} add {' '.join(missing)}"
                )
                print(f"  [SSHExecutor] 依赖安装成功, 重新自检")
                report = checker.check(required_pips=required_pips or [])
            except Exception as e:
                print(f"  [SSHExecutor] 自动安装失败: {e}")

        if report.all_passed:
            print(f"  [SSHExecutor] 环境自检通过:\n{report.summary()}")
        else:
            print(f"  [SSHExecutor] 环境自检未通过:\n{report.summary()}")

        return report.all_passed, report.dependency_manifest()

    def analyze_dependencies(self, kernel_code: str) -> list:
        """从生成的 kernel 代码提取所需 pip 依赖名"""
        modules = DependencyAnalyzer.extract_imports(kernel_code)
        return DependencyAnalyzer.to_pip_names(modules)

    def get_gpu_info(self) -> dict:
        """获取远程 GPU 信息"""
        if self._gpu_info_cache:
            return self._gpu_info_cache
        try:
            if not self._deployed:
                self.deploy()
            result = self._ssh_exec_json({"action": "gpu_info"})
            if self.platform != "nvidia":
                # 非 NVIDIA 平台: runner 字段名与语义都不同 (无 compute_capability / triton)。
                # 带宽与共享内存取不到就标 unknown, 不要写死某个具体型号的数值 ——
                # 这个分支是接入下一个平台的模板, 写死会让新平台拿到错的硬件约束。
                self._gpu_info_cache = {
                    "name": result.get("device_name", "Unknown"),
                    "vendor": result.get("vendor", self.platform),
                    "host": self.host,
                    "compute_units": result.get("multiprocessor_count", 0),
                    "warp_size": result.get("warp_size", 32),
                    "vector_width": 128,
                    "memory": {
                        "global": {
                            "size": f"{result.get('total_memory_gb', 0)}GB",
                            "bandwidth": "unknown",
                        },
                        "local": {"size": "unknown", "bandwidth": "unknown"},
                    },
                    "device": result.get("device", f"{self.platform}_accelerator"),
                    "compute_capability": result.get("compute_capability", "unknown"),
                    "torch_version": result.get("torch_version", "unknown"),
                    "triton_version": "not_supported",
                    "device_count": result.get("device_count", 1),
                    "selected_gpu": result.get("selected_gpu", 0),
                    "gpu_memory": result.get("gpu_memory", []),
                }
            else:
                # runner 不上报带宽/共享内存, 从 hardware_caps 取 (单一真源)。
                # 此前写死 "2TB/s" + "128KB/SM" 是 A100 量级, 会误导 Designer 的 tiling:
                # H20 实为 4.0TB/s + 228KB/SM。取不到就标 unknown, 不再编造数字。
                caps = detect_hardware_caps(result)
                bw_gbs = caps.global_mem_bandwidth_gbs
                smem_kb = caps.shared_mem_per_sm_kb
                self._gpu_info_cache = {
                    "name": result.get("name", "Unknown GPU"),
                    "host": self.host,
                    "compute_units": result.get("multiprocessor_count") or caps.sm_count,
                    "warp_size": caps.sub_group_size or 32,
                    "vector_width": (caps.vector_width_bytes or 16) * 8,
                    "memory": {
                        "global": {
                            "size": f"{result.get('total_memory_gb', 0)}GB",
                            "bandwidth": f"{bw_gbs / 1000:.1f}TB/s" if bw_gbs else "unknown",
                        },
                        "local": {
                            "size": f"{smem_kb}KB/SM" if smem_kb else "unknown",
                            # L1/共享内存带宽在**两个真源里都没有字段**: runner 的 gpu_info 不报,
                            # HardwareCaps 只有 `shared_mem_bank_count`。以前这里写死 "19TB/s"
                            # (doc 49 §3.3 第 4 处, 就在「取不到就标 unknown, 不再编造数字」
                            # 那行注释的下面两行) —— 编造值唯一的读者本来没有, 它的作用只是让
                            # 日志看起来像探测过。
                            "bandwidth": "unknown",
                        },
                    },
                    "device": result.get("device", "unknown"),
                    "compute_capability": result.get("compute_capability", "unknown"),
                    "torch_version": result.get("torch_version", "unknown"),
                    "triton_version": result.get("triton_version", "unknown"),
                    "device_count": result.get("device_count", 1),
                    "selected_gpu": result.get("selected_gpu", 0),
                    "gpu_memory": result.get("gpu_memory", []),
                }
            # runner 自描述的硬件事实（每 SM 共享内存 / 块 opt-in / L2 / 每 SM 线程数 …）
            # **必须原样透传**：`agents.smem_budget()` 读的就是这个键，而这里是它唯一的
            # 生产者。2026-11-01 在 RTX 3080（cc 8.6）上实测踩到：runner 明明回了
            # `hardware_report.shared_memory_per_sm_kb=100`，但上面两个分支都是「按字面量
            # 重建一个新字典」，把它丢了 ⇒ `smem_budget()` 落到 cc 常量表（没有 8.6 行）
            # ⇒ legacy 字段是 "unknown" ⇒ `HardwareProbeFailed`，于是一个**环境事实**
            # 被记成候选侧失败。半成品升级比不升级更难查：两侧各自都有用例，唯独中间
            # 这一跳没人看。
            report = result.get("hardware_report")
            if report:
                self._gpu_info_cache["hardware_report"] = report
            # 打印 GPU 选择日志
            gpu_log = result.get("gpu_selection_log", "")
            if gpu_log:
                for line in gpu_log.split("\n"):
                    print(f"  [SSHExecutor] {line}")
            return self._gpu_info_cache
        except Exception as e:
            print(f"  [SSHExecutor] 获取 GPU 信息失败, 抛出而不是编造规格: {e}")
            raise HardwareProbeFailed(self.label, f"{type(e).__name__}: {e}") from e

    def get_hardware_info(self) -> dict:
        """返回硬件信息供 Designer Agent 使用（兼容 MockGPU 接口）"""
        return self.get_gpu_info()

    def compile(self, kernel_code: str) -> bool:
        try:
            if not self._deployed:
                self.deploy()
            result = self._ssh_exec_json({"action": "compile", "code": kernel_code})
            if not result.get("success", False):
                raise SyntaxError(result.get("error", "Remote compile failed"))
            return True
        except SessionError:
            raise  # Not a candidate SyntaxError; preserve unknown transport state.
        except Exception as e:
            raise SyntaxError(f"Remote compile error via SSH: {e}")

    def execute(self, kernel_code: str, inputs: dict) -> RemoteExecutionResult:
        try:
            if not self._deployed:
                self.deploy()
            payload = {
                "action": "execute",
                "code": kernel_code,
                "inputs": self._serialize_inputs(inputs),
            }
            result = self._ssh_exec_json(payload)
            return RemoteExecutionResult(
                success=result.get("success", False),
                output_shape=result.get("output_shape"),
                output_sample=result.get("output_sample"),
                execution_time_ms=result.get("execution_time_ms", 0),
                gflops=result.get("gflops", 0),
                memory_bandwidth_gbs=result.get("memory_bandwidth_gbs", 0),
                error=result.get("error", ""),
                device=result.get("device", ""),
            )
        except Exception as e:
            # 异常**原文**不过落盘边界 (#102 第 2 片): `TimeoutExpired` 那句带着整条 ssh argv,
            # 而这一路的结果会进 `result.json`、Fixer prompt 与失败签名三个读者。
            return RemoteExecutionResult(success=False, error=safe_error_text(e),
                                   transport_outcome=_transport_outcome_of(e))

    def benchmark(self, kernel_code: str, inputs: dict, warmup: int = 3, repeat: int = 10) -> dict:
        try:
            if not self._deployed:
                self.deploy()
            payload = {
                "action": "benchmark",
                "code": kernel_code,
                "inputs": self._serialize_inputs(inputs),
                "warmup": warmup,
                "repeat": repeat,
            }
            return self._ssh_exec_json(payload)
        except Exception as e:
            return _transport_failure(e)   # 带「有没有听到回答」那一格 (见 _transport_failure)

    def verify_function(self, kernel_code: str, inputs: dict, kernel_type: str,
                        max_error: float, precision: str = "",
                        reference_source: str = "", reference_contract=None,
                        input_seed=None, frozen_tolerance=None) -> dict:
        """Compare candidate/reference on the remote GPU and return a compact summary.

        `reference_source` 非空时, 远端用它做参考 (新架构算子), 不再按 kernel_type
        查内建表。空串 = 保持旧行为。

        `input_seed`（2026-10-20）是**可选**的「这组输入可以从 seed 复算」凭据：
        给了就只传描述 + digest，远端物化后核 digest；**核不过**就自动退回传字节，
        并在回包里留 `input_seed_fallback=True`。所以它是纯优化，不改判定语义。

        `frozen_tolerance` 要求 NVIDIA 普通 L2 的数值回执确认 prepare 时的三项容差。
        """
        try:
            expected_ruler = None
            if self.platform == "nvidia" and reference_contract is None and frozen_tolerance is not None:
                expected_ruler = tolerance.l2_ruler(frozen_tolerance, precision, max_error)
            if not self._deployed:
                self.deploy()
            base = {
                "action": "verify", "code": kernel_code, "kernel_type": kernel_type,
                "max_error": max_error, "precision": precision,
                "reference_source": reference_source or "",
                **({"reference_contract": reference_contract} if reference_contract is not None else {}),
                **({"frozen_tolerance": frozen_tolerance} if expected_ruler is not None else {}),
            }
            out = None
            # v2 契约**只走精确字节**（2026-12-08 修）：runner 在 `run_action` 里对
            # `reference_contract is not None` 要求 `protocol == JSON_PROTOCOL` 且明写
            # `fallback forbidden`。seed 路在 v2 下拿到的不是 `input_seed_mismatch` 而是
            # `ReferenceIdentityError`，旧写法只在 mismatch 时回退，于是那条拒绝被直接
            # 返回、L2 再也走不到精确字节。`verifier._remote_inputs_identity` 对 v2 也
            # 恒返回 `INPUTS_BYTES` —— 设计意图本来就是「v2 不走 seed」。
            seed_attempted = input_seed is not None and reference_contract is None
            if seed_attempted:
                # 只传描述：正常情况比传字节少几个数量级（90 MB → 几百字节）。
                out = self._ssh_exec_json({**base, "inputs_spec": input_seed})
            if not seed_attempted or (isinstance(out, dict) and out.get("input_seed_mismatch")):
                wire_inputs = (self._exact_inputs(inputs) if self.platform == "nvidia"
                               else self._serialize_inputs(inputs))
                out = self._ssh_exec_json({**base, "inputs": wire_inputs})
                if isinstance(out, dict) and seed_attempted:
                    out = {**out, "input_seed_fallback": True}
            if (expected_ruler is not None and isinstance(out, dict)
                    and (out.get("success") or "max_error" in out)):
                applied = tuple(out.get(key) for key in ("atol", "rtol", "required_matched_ratio"))
                if ("max_error" not in out or applied != expected_ruler
                        or any(type(value) not in (int, float) for value in applied)):
                    reason = "远端 L2 回执未能确认准备时冻结的容差"
                    return {"success": False, "error": reason, "correctness_execution_error": reason}
            return out
        except InputFidelityError as e:
            return {"success": False, "error": str(e), "input_fidelity_error": str(e)}
        except Exception as e:
            return _transport_failure(e)   # 带「有没有听到回答」那一格 (见 _transport_failure)

    def correctness_input_support(self, kernel_code: str, layout: str) -> tuple:
        if self.platform != "nvidia":
            return False, "XPU runner 尚未接通原值/storage 回读协议"
        if layout not in ("contiguous", "strided", "broadcast"):
            return False, "未知 layout，不能声明输入保真"
        return True, "NVIDIA L2 原值/storage 协议；须核实际 Torch 回读，readonly/负 stride 不支持"

    def reference_identity(self, reference_contract):
        self.require(Cap.REFERENCE_IDENTITY)
        try:
            if not self._deployed:
                self.deploy()
            return self._ssh_exec_json({"action": "gpu_info", "reference_contract": reference_contract})
        except HardwareProbeFailed as exc:
            # The runner was never dispatched. Preserve SSH timeout/255 uncertainty
            # without publishing the host, command line or raw stderr.
            result = _transport_failure(exc.__cause__ or exc)
            result['reference_error'] = result['error'] = exc.reason
            return result
        except Exception as exc:
            return _transport_failure(exc)

    def calibration_probe(self, mode="heartbeat"):
        self.require(Cap.NATIVE_CUDA_CALIBRATION)
        from ..decide.cuda_calibration import validate_request, validate_probe
        validate_request(mode, {"mode": mode})
        try:
            if not self._deployed:
                self.deploy()
            payload = self._ssh_exec_json({"action": "cuda_calibration_probe", "mode": mode})
            validate_probe(payload, mode=mode, selected_gpu=self.selected_gpu)
            return payload
        except Exception as exc:
            return _transport_failure(exc)

    def benchmark_with_baselines(self, kernel_code: str, inputs: dict,
                                 kernel_type: str, warmup: int = 10,
                                 repeat: int = 30, precision: str = "",
                                 baseline_priority=None,
                                 reference_source: str = "", reference_contract=None,
                                 input_seed=None) -> dict:
        """Time candidate vs one interleaved baseline on the same remote device.

        `baseline_priority` 是控制端的有序偏好, 远端只测第一个能跑的基线 —— 谁公平
        是个策略问题 (fp16 候选该比 cuBLAS fp16), 但「能不能跑」只有远端知道。
        `reference_source` 同 `verify_function`；`input_seed` 同 `verify_function`
        （传描述而不是字节，核不过 digest 就回退）。
        """
        try:
            if not self._deployed:
                self.deploy()
            base = {
                "action": "benchmark_with_baselines", "code": kernel_code,
                "kernel_type": kernel_type,
                "warmup": warmup, "repeat": repeat, "precision": precision,
                "baseline_priority": list(baseline_priority or []),
                "reference_source": reference_source or "",
                **({"reference_contract": reference_contract} if reference_contract is not None else {}),
            }
            # v2 契约**只走精确字节**（2026-12-08 修）：runner 在
            # `run_benchmark_with_baselines` 里对 `reference_contract is not None` 要求
            # `protocol == JSON_PROTOCOL` 且明写 `fallback forbidden`。seed 路在 v2 下拿到的
            # 不是 `input_seed_mismatch` 而是 `ReferenceIdentityError`，旧写法只在 mismatch
            # 时回退，于是那条拒绝被直接返回、L3 再也走不到精确字节 —— 计时直接失败。
            seed_attempted = input_seed is not None and reference_contract is None
            if seed_attempted:
                seeded = self._ssh_exec_json({**base, "inputs_spec": input_seed})
                if not (isinstance(seeded, dict) and seeded.get("input_seed_mismatch")):
                    # 正面凭据：请求**确实**走了 `inputs_spec`，且远端没有报 digest 不匹配
                    # （runner 在 `run_action` 里核过 `seed_input_digest`）。没有这一格，
                    # 「没有回退标记」会被读成「走过 seed」—— 2026-12-08 那个假 seed_verified
                    # 就是这么来的。
                    return {**seeded, "input_seed_used": True} if isinstance(seeded, dict) else seeded
            out = self._ssh_exec_json({
                **base,
                "inputs": (self._exact_inputs(inputs) if reference_contract is not None
                           or (kernel_type in ('rmsnorm', 'swiglu') and precision == 'bf16')
                           else self._serialize_inputs(inputs)),
            })
            if isinstance(out, dict) and seed_attempted:
                out = {**out, "input_seed_fallback": True}
            return out
        except Exception as e:
            return _transport_failure(e)   # 带「有没有听到回答」那一格 (见 _transport_failure)

    @staticmethod
    def _serialize_inputs(inputs: dict) -> dict:
        """将输入序列化为轻量级描述 (shape+dtype+seed), 远程端按描述本地生成数据。
        避免大矩阵 JSON 序列化/传输瓶颈 (如 4096x4096 单矩阵 ~67MB JSON)。

        seed 用 zlib.crc32 而非内建 hash(): 后者受 PYTHONHASHSEED 随机化, 每次进程
        都不同, 会让跨运行的输入不可复现、L3 加速比不可比。键名必须参与派生, 否则
        同 shape+dtype 的两个输入 (方阵 matmul 的 A/B) 会生成出同一份数据。

        ⚠️ **标量 / 布尔 / 字符串走 `scalars` 按值直传**, 不进 `specs`。这不是优化,
        是修一个真机实测到的静默错值 (2026-10-01, algorithm-h20): 标量若也按
        「shape+dtype+seed 重新生成」, 它的**值会被一个 N(0,1) 抽样顶掉**再按 dtype
        截断 —— `causal=False` 到远端成了 `np.True_` (布尔被翻转), `eps=1e-5` 成了
        `-0.0223`, `repeats=8` 成了 `0`。后果不是「数不好看」: 带 `causal`/`eps`
        这类标量参数的候选核在真机上验的是**另一个算子**, 而 L2 会照样给出通过/不通过。
        """
        import zlib
        import numpy as np
        specs, scalars = {}, {}
        for k, v in inputs.items():
            arr = np.asarray(v)
            if arr.ndim == 0:
                # 0 维没有「数据」可言 (形状为空), 按值直传才是它本来该有的语义。
                # `np.generic` 要落到 Python 标量才能过 JSON; str/float/bool 原样。
                scalars[k] = v.item() if hasattr(v, "item") else v
                continue
            ident = f"{k}|{arr.shape}|{arr.dtype}".encode()
            specs[k] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "seed": zlib.crc32(ident) % (2 ** 31 - 1),
            }
        return {"_generate": True, "specs": specs, "scalars": scalars}


class LocalExecutor(Backend):
    """
    本地 CPU 执行 (fallback)
    """

    def __init__(self, *, compile_limits: Optional[Limits] = None):
        self.name = "LocalExecutor (CPU)"
        #: §22.2 的编译期上限（与 `MockGPU.compile_limits` 同一档语义；`None` ⇒ `exec_guard`
        #: 的编译默认值）。这一段是传递链的消费端。
        #: ⚠️ 只声明了**编译**这一档：本后端的 `execute` / `benchmark` 仍在 harness 进程里
        #: `exec`（见 `compile()` 的注释与状态文档的 §22 行），运行那一档的上限今天在这里
        #: **没有消费端** —— 加一个没人读的 `exec_limits` 字段就是「声明 + 无消费」。
        self.compile_limits = compile_limits

    @property
    def label(self) -> str:
        return self.name

    @property
    def capabilities(self) -> frozenset:
        """**空集**: CPU 回退, 不是加速卡, 也不提供任何远端协议能力

        空集让降级后的门面**在能力上看得出来**是降级了 —— 调用方不必再去
        `"LocalExecutor" in remote.name` 里做子串匹配 (doc 49 §3.1 A3, 三个驱动各抄了一遍)。
        """
        return frozenset()

    def lock_identity(self) -> str:
        return "local"

    # 这里**故意没有** `check_connection` / `probe_connection`。
    # 它以前恒返回 True (doc 49 §3.3 S4), 与降级梯子 (S3) 合起来的结果是「梯子永远以
    # 成功结束」: 任何一级探测失败都会被它兜住, 于是「连不上」与「连上了一个 CPU 回退」
    # 在返回值上无法区分。对 CPU 回退问「能不能连上」本身没有意义 —— 它不是一个远端。
    # 删掉而不是改成返回 False: 降级到它是**梯子的终点**, 不是一次探测的结果。

    def get_hardware_info(self) -> dict:
        return {
            "name": "Local CPU",
            "host": "localhost",
            "compute_units": 1,
            "warp_size": 1,
            "vector_width": 1,
            "memory": {"global": {"size": "N/A", "bandwidth": "N/A"},
                       "local": {"size": "N/A", "bandwidth": "N/A"}},
        }

    def compile(self, kernel_code: str) -> bool:
        """L1 编译：在 §22.2 的**受控子进程**里 `exec`（与 `MockGPU.compile` 同一档）

        WHY（2026-10-06）: 这一处原先与 `MockGPU.compile` 一样是 harness 进程内
        `exec(kernel_code, ns)` —— 没有墙钟、没有 rlimit、没有进程组，候选在模块顶层写一个
        死循环就能在「进 L1 之前」把评测进程拖死。本后端是**降级梯子的终点**（远端连不上
        就是它），所以这条路上没有任何别的门兜着。

        逐字保持的契约: 候选抛什么类型就重抛什么类型（`SyntaxError` 就是 `SyntaxError`，
        与搬走之前一致 —— 本方法**不**做 `MockGPU` 那种 `RuntimeError("Compile error: …")`
        包装）；`"kernel"` 缺失或不可调用仍是 `SyntaxError("Missing 'kernel' function")`。
        **新增**的一档: 执行器自己拦下（超时 / 撞上限 / 盾命中）⇒ 抛 `GuardRefusal`，
        与「候选自己编译失败」分开报（把撞上限读成语法错正是 I65/I11 那一族）。
        """
        guard = run_compile(kernel_code,
                            limits=limits_for(MODE_COMPILE, self.compile_limits))
        if guard.ok:
            if not (guard.metrics.get("has_kernel")
                    and guard.metrics.get("kernel_callable")):
                raise SyntaxError("Missing 'kernel' function")
            return True
        if guard.status == STATUS_CRASHED:
            raise candidate_error(guard)
        raise refusal_from(guard, where="编译期")

    def execute(self, kernel_code: str, inputs: dict) -> RemoteExecutionResult:
        import numpy as np
        import time
        from ..decide.anticheat import CheatDetectedError, lib_fallback_metrics, shield_torch
        result = RemoteExecutionResult(device="cpu")
        try:
            # 反作弊: 执行期间屏蔽 torch 原生算子回退
            with shield_torch():
                ns = {}
                exec(kernel_code, ns)
                kernel_func = ns["kernel"]
                start = time.perf_counter()
                output = kernel_func(**inputs)
                elapsed = time.perf_counter() - start
            out_arr = np.asarray(output)
            result.output_shape = list(out_arr.shape)
            flat = out_arr.flatten()
            # 全量返回输出样本，确保 L2 功能验证 100% 覆盖
            result.output_sample = flat.tolist()
            result.execution_time_ms = elapsed * 1000
            if "A" in inputs and "B" in inputs:
                a = np.asarray(inputs["A"]); b = np.asarray(inputs["B"])
                m, k = a.shape; k2, n = b.shape
                flops = 2 * m * n * k
                result.gflops = (flops / elapsed / 1e9) if elapsed > 0 else 0
                bytes_moved = (m * k + k * n + m * n) * 4
                result.memory_bandwidth_gbs = (bytes_moved / elapsed / 1e9) if elapsed > 0 else 0
            result.success = True
        except CheatDetectedError as e:
            # lib_fallback 生产者 (spine-review P1-4)
            result.success = False
            result.error = str(e)
            result.lib_fallback = True
            lib_fallback_metrics()  # 清掉记录, 避免泄漏到下一次执行
        except Exception as e:
            result.success = False
            result.error = str(e)
            if lib_fallback_metrics().get("lib_fallback"):
                result.lib_fallback = True
        return result

    def benchmark(self, kernel_code: str, inputs: dict, warmup: int = 3, repeat: int = 10) -> dict:
        import numpy as np
        import time
        ns = {}
        exec(kernel_code, ns)
        kernel_func = ns["kernel"]
        for _ in range(warmup):
            kernel_func(**inputs)
        times = []
        for _ in range(repeat):
            start = time.perf_counter()
            kernel_func(**inputs)
            times.append(time.perf_counter() - start)
        avg_time = sum(times) / len(times)
        gflops = 0.0
        bandwidth = 0.0
        if "A" in inputs and "B" in inputs:
            a = np.asarray(inputs["A"]); b = np.asarray(inputs["B"])
            m, k = a.shape; k2, n = b.shape
            flops = 2 * m * n * k
            gflops = (flops / avg_time / 1e9) if avg_time > 0 else 0
            bytes_moved = (m * k + k * n + m * n) * 4
            bandwidth = (bytes_moved / avg_time / 1e9) if avg_time > 0 else 0
        return {
            "success": True,
            "avg_time_ms": round(avg_time * 1000, 4),
            "min_time_ms": round(min(times) * 1000, 4),
            "max_time_ms": round(max(times) * 1000, 4),
            "gflops": round(gflops, 4),
            "memory_bandwidth_gbs": round(bandwidth, 4),
            "runs": repeat,
            "device": "cpu",
        }


#: 已接线的后端名。后端工厂的词表 —— `hitl_tools._backend` 与 `run_autonomous` 都读它，
#: 不再各自存一份。
BACKENDS = ("mock", "local", "ssh", "fake")


class BackendNotWired(ValueError):
    """后端名不在 `BACKENDS` 里。`hitl_tools._backend` 把它映射成 `ToolError('backend_not_wired')`。

    工具面的错误码是给宿主读的稳定 token，不该由执行层决定 —— 所以这里只给异常类型，
    由工具面负责映射（2026-12-08 下沉）。
    """


class HostRequired(ValueError):
    """`backend="ssh"` 缺 host。`hitl_tools._backend` 映射成 `ToolError('host_required')`。"""


def make_backend(name: str, *, host=None, port=None, user=None, key_path=None,
                 work_dir=None, timeout: int = 300, persistent: bool = False):
    """按名字造后端。**显式失败，不静默降级**（doc 49 §3.3 S3 的三态语义）。

    2026-12-08 从 `app/hitl_tools.py` 下沉：后端构造属于执行层。原来 `decide/quality_evaluation`
    为了造后端要向上导入 `app`，那条 `decide → app` 依赖由此消失。
    """
    if name not in BACKENDS:
        raise BackendNotWired(f"backend={name!r} 未接线（已接线：{list(BACKENDS)}）")
    if name == "fake":
        from .fake_backend import FakeBackend
        return FakeBackend()
    if name == "mock":
        from .mock_gpu import MockGPU
        return MockGPU()
    if name == "local":
        return RemoteExecutor(mode="local")
    if not host:
        # `mode="auto"` 会一路降到 CPU —— 那正是「以为在真机上、其实在控制机」的形状。
        raise HostRequired("backend=ssh 需要 host（~/.ssh/config 的别名即可）；"
                           "本层不提供 auto 降级")
    from .backend_ownership import register_backend
    return register_backend(RemoteExecutor(mode="ssh", host=host, port=port, user=user,
                          key_path=key_path, work_dir=work_dir,
                          timeout=int(timeout), persistent=bool(persistent)),
                          persistent=bool(persistent))


class RemoteExecutor(Backend):
    """
    统一远程执行入口 —— `mode` 决定「连不上」意味着什么

    * `mode="ssh"`：**承诺**。探测失败就抛 `BackendUnavailable`, 不降级。
    * `mode="http"`：已退役（HTTP 传输没有产品调用方），抛 `BackendUnavailable`。
    * `mode="auto"`（默认）：**偏好**。SSH → 本地 CPU 一路降, 但降级会记进
      `resolution.degraded`, 并由 `capabilities` 变成空集暴露出来。
    * `mode="local"`：显式选择本机 CPU。

    能力与锁的标识都**派生自解析后的内层后端**, 门面自己一个都不加 —— 所以「解析成了
    什么」是可读的数据 (`resolution`), 不需要靠显示名子串去猜。

    使用方式:
        # SSH 模式 (推荐) — 默认连 ~/.ssh/config 里的 algorithm-h20 Host 别名,
        # 端口 / 用户名 / 密钥均由该 Host 块提供, 仓库中不出现真实值
        executor = RemoteExecutor(mode="ssh")

        # 自动检测模式
        executor = RemoteExecutor()  # 尝试 SSH -> Local, 降级留痕
    """

    def __init__(
        self,
        mode: str = "auto",
        host: Optional[str] = None,
        port: Optional[int] = None,
        user: Optional[str] = None,
        key_path: Optional[str] = None,
        http_url: Optional[str] = None,  # 已退役（2026-12-07）；**只为占住旧参数位**而留着
        work_dir: Optional[str] = None,
        timeout: int = 300,
        platform: str = "nvidia",  # 接入其他 GPU 平台时透传给 SSHExecutor
        persistent: bool = False,  # 常驻会话 (doc 62); 只对 SSH 生效
    ):
        # HTTP 传输退役后，`http_url` 这个形参**必须留在原位**（2026-12-08 修）：
        # 删掉它会让后面 4 个形参整体前移，于是旧的位置参数调用
        # `RemoteExecutor("ssh", h, p, u, k, None, "/work", 300, "nvidia")`
        # 静默错位成 `work_dir=None, timeout="/work", platform=300, persistent="nvidia"`
        # —— 构造照样成功，没有任何东西会响。宁可显式报错，不要静默错配。
        if http_url is not None:
            raise ValueError(
                "HTTP 传输已退役（2026-12-07）：`http_url` 不再被接受。"
                "请改用 mode=\"ssh\"（或 mode=\"local\"）；"
                "旧调用若只是用 None 占位，把那个 None 删掉即可 —— 形参位置没有变。")
        self._mode = mode
        self._backend = None
        self._resolution: Optional[Resolution] = None
        self._platform = platform
        self._host = host
        self._port = port
        self._user = user
        self._key_path = key_path
        self._work_dir = work_dir
        self._timeout = timeout
        self._persistent = persistent

    def _init_backend(self):
        """延迟解析执行侧, 并把解析结果记成 `Resolution` 数据

        `mode` 的语义 (doc 49 §3.3 S3): `"ssh"` 是**承诺** —— 探测失败就抛
        `BackendUnavailable`, 不试别的传输、不落到 CPU; `"auto"` 是**偏好** —— 可以一路
        降到 LocalExecutor, 但降级会写进 `Resolution.degraded`; `"local"` 是显式选择本机 CPU。
        """
        if self._backend is not None:
            return

        if self._mode == "local":
            self._backend = LocalExecutor()
            self._resolution = Resolution("local", self._backend.label)
            print(f"  [RemoteExecutor] 使用本地 CPU 模式")
            return

        attempts = []
        if self._mode in ("ssh", "auto"):
            ssh = SSHExecutor(
                host=self._host,
                port=self._port,
                user=self._user,
                key_path=self._key_path,
                work_dir=self._work_dir,
                timeout=self._timeout,
                platform=self._platform,
                persistent=self._persistent,
            )
            ok, reason = ssh.probe_connection()
            if ok:
                self._backend = ssh
                self._resolution = Resolution(self._mode, ssh.label, attempts=attempts)
                print(f"  [RemoteExecutor] SSH 连接成功: {ssh.name}")
                return
            attempts.append((ssh.label, reason))
            print(f"  [RemoteExecutor] SSH 不可用 ({ssh.host}): {reason}")

        if self._mode != "auto":
            # 承诺没兑现。这里**不**给 self._backend 赋值, 于是下一次访问会再抛一次 ——
            # 「失败状态」不该被缓存成一个能用的对象 (DSH: it never degrades to a default)。
            raise BackendUnavailable(Resolution(self._mode, degraded=True, attempts=attempts))

        self._backend = LocalExecutor()
        self._resolution = Resolution("auto", self._backend.label, degraded=True,
                                      attempts=attempts)
        print(f"  [RemoteExecutor] auto 模式降级到本地 CPU 模式 "
              f"(试过 {len(attempts)} 个远端: {', '.join(l for l, _ in attempts) or '无'})")

    @property
    def backend(self):
        self._init_backend()
        return self._backend

    @property
    def resolution(self) -> Resolution:
        """解析结果 (会触发延迟初始化)。降级是**数据**, 不是一行 print"""
        self._init_backend()
        return self._resolution

    @property
    def name(self) -> str:
        return self.backend.name

    @property
    def label(self) -> str:
        return self.name

    @property
    def capabilities(self) -> frozenset:
        """**派生自解析后的内层后端**, 门面自己一个都不加

        这是「把解析结果记成数据」的落点: `mode="auto"` 降级到 LocalExecutor 之后,
        这里返回的就是空集 —— 降级**在能力上看得出来**, 而不是靠调用方去
        `"LocalExecutor" in remote.name` 里做子串匹配 (doc 49 §3.1 A3, 三个驱动各抄了一遍)。
        与 `name` 一样会触发延迟初始化。
        """
        return self.backend.capabilities

    def correctness_input_support(self, kernel_code: str, layout: str) -> tuple:
        return self.backend.correctness_input_support(kernel_code, layout)

    @property
    def selected_gpu(self) -> Optional[int]:
        """转发内层的实际用卡 (#52): 报表问的是「跑在哪张卡上」, 那只有执行侧知道

        门面**不**自己记一份: 以前 `knobs.gpu` 读的是本地环境变量 (用户想的那张卡),
        于是「记录」与「事实」不同源。与 `capabilities` 一样会触发延迟初始化。
        """
        return self.backend.selected_gpu

    @property
    def selected_gpu_uuid(self) -> Optional[str]:
        return self.backend.selected_gpu_uuid

    def get_hardware_info(self) -> dict:
        return self.backend.get_hardware_info()

    def quality_preflight(self) -> dict:
        return self.backend.quality_preflight()

    def close(self, grace: float = 10.0) -> dict:
        """Close only a resolved provider; cleanup must not initialize SSH."""
        if self._backend is None:
            return {"quiescent": True, "session_created": False,
                    "backend_resolved": False, "scope": "owned_backend_sessions"}
        return self._backend.close(grace=grace)

    def ensure_environment(self, required_pips: Optional[list] = None) -> tuple:
        """前置环境自检 + 自动配置。**只转发**

        旧写法在内层没有这个方法时返回 `(True, "")`, 理由是「没有要 provision 的东西
        就是就绪的诚实答案」。对 LocalExecutor 诚实, 对一个没有 provision 能力的后端
        不诚实 —— 它把「这个后端没法准备自己的环境」上报成了「环境已就绪」(doc 49 §3.2 B1)。
        现在: 内层没有 ⇒ 基类存根抛 `CapabilityMissing`; 要不要调用由消费方按
        `Cap.ENV_PROVISION in backend.capabilities` 决定。

        Returns:
            (all_passed, manifest_text)
        """
        return self.backend.ensure_environment(required_pips=required_pips)

    def deploy(self) -> bool:
        """把 runner 及其同级依赖同步到远端。只转发, 不再把「没东西可部署」当成「部署成功」"""
        return self.backend.deploy()

    def profile(self, kernel_code: str, input_spec: dict, *, artifact_dir,
                timeout: int = 300, ncu_path=None, range_name: str = "candidate", metric_group: str = "basic", kind: str = "ncu",
                deadline=None) -> dict:
        with _get_exec_lock(self._lock_key()):
            return self.backend.profile(kernel_code, input_spec, artifact_dir=artifact_dir,
                                        timeout=timeout, ncu_path=ncu_path,
                                        range_name=range_name, metric_group=metric_group, kind=kind, deadline=deadline)

    def cleanup_profile(self, artifact_dir) -> str:
        with _get_exec_lock(self._lock_key()):
            return self.backend.cleanup_profile(artifact_dir)

    def compile(self, kernel_code: str) -> bool:
        return self.backend.compile(kernel_code)

    def _lock_key(self) -> str:
        """执行锁键: 同一执行侧的 execute/benchmark 进程内串行

        按**解析后的**后端取键 (doc 49 §3.3 S6)。旧写法按请求的 `self._mode`:
        `mode="auto"` 降级到本地之后键是 `auto:<host>`, 而 `if self._mode == "local"`
        永远不触发 ⇒ 一个真跑在本机 CPU 上的后端与另一个 `mode="local"` 的后端拿到
        **两把不同的锁**, 于是它们可以并发争同一份 CPU。
        顺带的好处: 取键会触发解析, 所以 `mode="ssh"` 连不上时在**取锁那一步**就抛,
        而不是等到锁里面。
        """
        return self.backend.lock_identity()

    def execute(self, kernel_code: str, inputs: dict) -> RemoteExecutionResult:
        with _get_exec_lock(self._lock_key()):
            return self.backend.execute(kernel_code, inputs)

    def benchmark(self, kernel_code: str, inputs: dict, warmup: int = 3, repeat: int = 10) -> dict:
        with _get_exec_lock(self._lock_key()):
            return self.backend.benchmark(kernel_code, inputs, warmup, repeat)

    def verify_function(self, kernel_code: str, inputs: dict, kernel_type: str,
                        max_error: float, precision: str = "",
                        reference_source: str = "", reference_contract=None,
                        input_seed=None, frozen_tolerance=None) -> Optional[dict]:
        """远端紧凑比对协议。**只转发, 不判断内层有没有这个方法**

        旧写法是 `fn = getattr(self.backend, "verify_function", None); return fn(...) if fn else None`,
        于是「内层不支持」与「内层支持但返回了 None」共用一个值, 而 verifier 把 None 读成
        「走旧执行器兼容路径」—— doc 49 §3.2 B3/B4。现在内层是 `Backend`, 不支持时
        基类存根会抛 `CapabilityMissing`, 异常里带着**内层**的身份。
        """
        with _get_exec_lock(self._lock_key()):
            return self.backend.verify_function(
                kernel_code, inputs, kernel_type, max_error,
                precision=precision, input_seed=input_seed, reference_source=reference_source,
                **({"reference_contract": reference_contract} if reference_contract is not None else {}),
                **({"frozen_tolerance": frozen_tolerance} if frozen_tolerance is not None else {}),
            )

    def reference_identity(self, reference_contract):
        with _get_exec_lock(self._lock_key()):
            return self.backend.reference_identity(reference_contract)

    def calibration_probe(self, mode="heartbeat"):
        with _get_exec_lock(self._lock_key()):
            return self.backend.calibration_probe(mode=mode)

    def benchmark_with_baselines(self, kernel_code: str, inputs: dict,
                                 kernel_type: str, warmup: int = 10,
                                 repeat: int = 30, precision: str = "",
                                 baseline_priority=None,
                                 reference_source: str = "", reference_contract=None,
                                 input_seed=None) -> Optional[dict]:
        """同机同卡基准协议。同上: 只转发

        `input_seed` **必须转发**（2026-12-08 修）：旧写法收下这个形参却没往下传，于是
        内层 `SSHExecutor` 收不到 seed、请求改走传字节，又因为 `input_seed is None` 而
        不盖 `input_seed_fallback` —— 回执于是既没有回退标记、控制端又还握着 `seed_spec`，
        `verifier._remote_inputs_identity` 就把「传了字节」标成 `seed_verified`。
        现有的 `test_seeded_ssh_l3_records_the_runner_protocol` 抓不到它：那条用例把
        `ht._backend` 换成内层 `SSHExecutor`，绕过了这个门面。
        """
        with _get_exec_lock(self._lock_key()):
            return self.backend.benchmark_with_baselines(
                kernel_code, inputs, kernel_type, warmup, repeat,
                precision=precision, baseline_priority=baseline_priority,
                reference_source=reference_source,
                **({"reference_contract": reference_contract} if reference_contract is not None else {}),
                **({"input_seed": input_seed} if input_seed is not None else {}))

    def analyze_dependencies(self, kernel_code: str) -> list:
        """解析源码里缺失的 import (L1 编译失败后的按需补装要用)

        **门面此前根本没有这个方法**, 而旧内层循环的守卫是
        `hasattr(self.backend, "analyze_dependencies")` ⇒ 那条恢复路径在生产里从来没跑过
        (doc 49 §3.2 B6, 与已修好的 B5 完全同型)。基类存根 + 转发一起装上之后,
        `hasattr` 恒为真, 能力判断改由 `Cap.DEP_ANALYSIS in backend.capabilities` 承担。
        """
        return self.backend.analyze_dependencies(kernel_code)

    def __repr__(self) -> str:
        return self.name
