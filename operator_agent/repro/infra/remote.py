"""把一次执行推上评测主机、跑完再取回来的那点管道。

评测器（跑测试）与观测器（按规格造输入）用的是同一条路：`ssh` + `scp`，一次性的远端
目录，跑完就删。两份各写一遍的话，"远端目录谁来清理"、"fetch 失败算不算执行失败"
这些细节会各自漂 —— 所以收在这里。

不引第三方库：`ssh`/`scp` 是评测机上唯一确定存在的东西，paramiko 不是。
"""
from __future__ import annotations

import ipaddress
import math
import re
import shlex
import subprocess
import uuid
from pathlib import Path, PurePosixPath
from time import monotonic


_SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_PATH = re.compile(r"/[A-Za-z0-9_./-]*")
_ENV_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CLEANUP_TIMEOUT = 2.0

# A broken SSH connection may leave its command running remotely. Use the same
# interpreter as the runner to cap its lifetime without relying on GNU timeout.
_TIMED_RUNNER = """\
import os
import signal
import subprocess
import sys

def interrupted(number, frame):
    raise SystemExit(128 + number)

signal.signal(signal.SIGHUP, interrupted)
signal.signal(signal.SIGTERM, interrupted)
process = subprocess.Popen([sys.executable, *sys.argv[2:]], start_new_session=True)
try:
    try:
        sys.exit(process.wait(timeout=float(sys.argv[1])))
    except subprocess.TimeoutExpired:
        sys.exit(124)
finally:
    if process.returncode is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
"""


def _target(host, user=None, *, scp=False) -> str:
    if not isinstance(host, str) or not host:
        raise ValueError("SSH requires a host name or address")
    address = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    if ":" in address:
        if not re.fullmatch(r"[A-Fa-f0-9:.]+(?:%[A-Za-z0-9_.-]+)?", address):
            raise ValueError("invalid SSH host")
        ipaddress.IPv6Address(address)
        host = f"[{address}]" if scp else address
    elif not _SAFE_NAME.fullmatch(host):
        raise ValueError("invalid SSH host")
    if user is not None and (not isinstance(user, str) or not _SAFE_NAME.fullmatch(user)):
        raise ValueError("invalid SSH user")
    return f"{user}@{host}" if user else host


def _base(program, port, key_path):
    base = [program, "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    if port is not None:
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("SSH port must be an integer from 1 to 65535")
        base.extend(["-p" if program == "ssh" else "-P", str(port)])
    if key_path:
        base.extend(["-i", str(key_path)])
    return base


def ssh_base(host, port=None, user=None, key_path=None) -> list:
    return [*_base("ssh", port, key_path), "--", _target(host, user)]


def scp_base(port=None, key_path=None) -> list:
    return [*_base("scp", port, key_path), "-q"]


def remaining(deadline: float) -> float:
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise subprocess.TimeoutExpired("repro SSH", 0)
    return seconds


def shell(remote_argv, command: str, *, timeout: float):
    return subprocess.run(remote_argv + [command], capture_output=True, text=True,
                          timeout=timeout)


def push(scratch: Path, scp_argv, target: str, remote_dir: str, *, deadline: float) -> None:
    subprocess.run(scp_argv + ["-r", "--", f"{scratch}/.", f"{target}:{remote_dir}/"],
                   capture_output=True, text=True, timeout=remaining(deadline), check=True)


def fetch(scp_argv, target: str, remote_dir: str, names, scratch: Path, *, deadline: float) -> list:
    """取回指定的文件；取不到的不报错，由调用方判断缺的是哪一份。"""
    fetched = []
    for name in names:
        completed = subprocess.run(
            scp_argv + ["--", f"{target}:{remote_dir}/{name}", str(scratch / name)],
            capture_output=True, text=True, timeout=remaining(deadline))
        if completed.returncode == 0:
            fetched.append(name)
    return fetched


def cleanup(remote_argv, remote_dir: str, *, deadline: float) -> bool:
    try:
        result = shell(remote_argv, f"rm -rf -- {shlex.quote(remote_dir)}",
                       timeout=min(_CLEANUP_TIMEOUT, remaining(deadline)))
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _remote_directory(remote_root) -> str:
    # Use literal paths that both the current SFTP client and legacy SCP handle
    # identically. Shell quoting alone is not portable between those modes.
    root = str(remote_root)
    if not _PATH.fullmatch(root) or root.startswith("//") or ".." in PurePosixPath(root).parts:
        raise ValueError("SSH repro root must be an absolute path using letters, digits, /, _, . or -")
    return str(PurePosixPath(root) / f"operator-repro-{uuid.uuid4().hex}")


def run(scratch: Path, *, command: str, fetch_names, backend, host, port=None,
        user=None, key_path=None, remote_root, remote_python, timeout, env=None,
        deadline=None) -> dict:
    """在远端跑一条命令并把产物取回本地 scratch。返回状态与运行身份。

    `backend="local"` 时不走这条路（本地由调用方直接 subprocess），这里只认 ssh。
    """
    identity = {"host": host, "remote_python": str(remote_python)}
    created = False
    try:
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("SSH timeout must be a finite positive number")
        if deadline is not None and (type(deadline) not in (int, float) or not math.isfinite(deadline)):
            raise ValueError("SSH deadline must be finite")
        end = monotonic() + timeout
        if deadline is not None:
            end = min(end, deadline)
        work_deadline = end - min(_CLEANUP_TIMEOUT, remaining(end) * 0.1)
        if backend != "ssh":
            raise ValueError("remote repro transport requires SSH")
        scratch = Path(scratch).resolve(strict=True)
        target = _target(host, user, scp=True)
        remote_argv = ssh_base(host, port, user, key_path)
        scp_argv = scp_base(port, key_path)
        remote_dir = _remote_directory(remote_root)
        identity["remote_dir"] = remote_dir
        fetch_names = tuple(fetch_names)
        if any(not isinstance(name, str) or not _SAFE_NAME.fullmatch(name)
               for name in fetch_names):
            raise ValueError("SSH repro artifact names must be simple filenames")
        argv = shlex.split(command)
        if not argv or any("\0" in arg for arg in argv):
            raise ValueError("SSH repro runner command is invalid")
        interpreter = str(remote_python)
        if not interpreter or interpreter.startswith("-") or "\0" in interpreter:
            raise ValueError("SSH repro requires a remote Python interpreter")
        # Isolate JIT artifacts under this execution's private scratch directory.
        assignments = ["TRITON_CACHE_DIR="+shlex.quote(remote_dir+"/triton-cache"),
                       "CUDA_CACHE_PATH="+shlex.quote(remote_dir+"/cuda-cache")]
        for key, value in (env or {}).items():
            value = str(value)
            if not isinstance(key, str) or not _ENV_KEY.fullmatch(key) or "\0" in value:
                raise ValueError("SSH repro environment contains an invalid variable")
            assignments.append(f"{key}={shlex.quote(value)}")

        parent = shlex.quote(str(PurePosixPath(remote_dir).parent))
        directory = shlex.quote(remote_dir)
        setup = shell(remote_argv, f"mkdir -p -- {parent} && mkdir -m 700 -- {directory}",
                      timeout=remaining(work_deadline))
        setup.check_returncode()
        created = True
        push(scratch, scp_argv, target, remote_dir, deadline=work_deadline)
        runner_timeout = remaining(work_deadline)
        run_args = [interpreter, "-c", _TIMED_RUNNER, str(runner_timeout), *argv]
        full = f"cd {directory} && " + " ".join([*assignments, shlex.join(run_args)])
        completed = shell(remote_argv, full, timeout=runner_timeout)
        if completed.returncode == 124:
            raise subprocess.TimeoutExpired("repro runner", runner_timeout)
        if completed.returncode == 255:
            completed.check_returncode()
        fetched = fetch(scp_argv, target, remote_dir, fetch_names, scratch, deadline=work_deadline)
        return {"status": "ok", "returncode": completed.returncode,
                "stdout": completed.stdout, "stderr": completed.stderr,
                "stderr_tail": (completed.stderr or "")[-1500:],
                "fetched": fetched, "identity": identity}
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip()[-500:]
        return {"status": "infra", "reason": f"ssh/scp 失败 ({exc.returncode}): {detail}",
                "identity": identity}
    except subprocess.TimeoutExpired:
        return {"status": "infra", "reason": f"远端执行超时 ({timeout}s)",
                "identity": identity}
    except (OSError, ValueError) as exc:
        return {"status": "infra", "reason": f"SSH 复现执行准备失败: {exc}",
                "identity": identity}
    finally:
        if created:
            identity["scratch_removed"] = cleanup(remote_argv, remote_dir, deadline=end)
