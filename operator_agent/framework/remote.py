"""把框架验收**送到 GPU 主机上跑**，只把回执带回来。

为什么需要这一层（2026-12-07）：框架验收跑在 MCP 主进程里，而 MCP 跑在 DSH 所在的机器上
—— 一台没有卡的 Mac。于是要么在 Mac 上装 4.7 GB 的 CUDA torch，要么这个能力只在仓库树里
存在。两条都不是「日常能用」。

这里选第三条：**判据留在本地，测量送到有卡的那台机器**。分工是硬的 ——

    本地（控制面）                      远端（执行面）
    ├─ 冻结契约逐字段核对               ├─ 按本地给的字节造输入
    ├─ 证据绑定（哈希 / 契约 / L2）      ├─ 两臂按块交错测量
    ├─ 收到回执后核对源码哈希           └─ 回执里带环境与量具
    └─ 决定入账（账本只在本地）

**代码也跟着源码一起送**：远端不依赖装过哪个版本的包。同一次调用里 tar 出去的
`operator_agent/` 就是本地那一份，于是「谁测的」和「谁判的」不会因为版本不同而分叉。
代价是每次调用几 MB 的传输 —— 比版本漂移便宜。
"""
from __future__ import annotations

import json
import secrets
import shlex
import subprocess
import tarfile
import tempfile
import io
from pathlib import Path

#: 远端跑完之后把回执写在文件里（stdout 可能被驱动/库污染，文件更干净）。
RESULT_NAME = 'framework-receipt.json'
RUNNER_NAME = 'framework_runner.py'

#: 随包一起送到远端的模块（只要框架层，不带 benchmarks/ 与测试）。
SHIPPED = ('operator_agent',)

RUNNER = '''"""远端入口：从冻结证据跑一次框架验收，把回执写进文件。由 `remote.py` 生成。"""
import argparse, json, sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--verification-round", type=int, required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--min-forward-gain-pct", type=float, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from operator_agent.framework import from_run
    source = from_run.load_candidate(args.run_dir, args.verification_round)
    receipt = from_run.run_from_source(
        source, args.inputs, adapter=args.adapter, warmup=args.warmup,
        repeat=args.repeat, min_forward_gain_pct=args.min_forward_gain_pct)
    Path(args.out).write_text(json.dumps(receipt, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(ok=True, source_hash=source.source_hash,
                          contract_hash=source.contract_hash)))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


class RemoteError(RuntimeError):
    """远端没跑成。带稳定 code，调用方据此决定是重试还是放弃。"""

    def __init__(self, code, detail=''):
        self.code, self.detail = code, detail or code
        super().__init__(f'{code}: {self.detail}')


def _remote_work_dir(run, verification_round) -> str:
    """远端工作目录：名字**不可预测**、权限 0700，并在用完后拆掉。

    为什么不按 `run.name + 轮次` 定名：那台机器是多用户的，可预测的目录名等于把
    「我们跑的那份代码」交给别人先占位（同一族失效见 `tests/unit/test_shared_host_scratch_paths.py`）。
    后缀来自 `secrets` —— 不是 pid（换个机器就撞），也不是时间戳（可猜）。
    """
    stem = f'operator-framework-{run.name}-{int(verification_round)}'
    return f'/tmp/{stem}-{secrets.token_hex(4)}'


def _ssh_argv(host, *, user=None, port=None, key_path=None):
    argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
            '-o', 'StrictHostKeyChecking=accept-new']
    if port:
        argv += ['-p', str(port)]
    if key_path:
        argv += ['-i', str(key_path)]
    argv.append(f'{user}@{host}' if user else host)
    return argv


def _run(argv, *, stdin=None, timeout=600):
    try:
        return subprocess.run(argv, input=stdin, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise RemoteError('remote_timeout', f'远端执行超过 {timeout}s') from error
    except OSError as error:
        raise RemoteError('remote_unavailable', f'起不了远端命令: {error}') from error


def _package_bytes():
    """把要送过去的代码打成一个 tar（内存里，不落盘）。"""
    buffer = io.BytesIO()
    root = Path(__file__).resolve().parents[2]          # 仓库根 / 安装根
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        for name in SHIPPED:
            directory = root / name
            if not directory.is_dir():
                raise RemoteError('remote_package_missing', f'找不到 {directory}')
            archive.add(directory, arcname=name,
                        filter=lambda info: None if '__pycache__' in info.name else info)
    return buffer.getvalue()


def run_remote(*, host, run_dir, verification_round, inputs, adapter, warmup, repeat,
               min_forward_gain_pct, user=None, port=None, key_path=None,
               work_dir=None, python='python3', timeout=600, cuda_visible_devices=None):
    """把证据与代码送到 `host`，跑一次 `run_from_source`，把回执取回来。

    不做判据判断 —— 冻结契约的核对在本地做（它不需要卡），这里只负责「让同一份代码
    在同一份证据上跑起来」。

    `cuda_visible_devices`：**共享卡上必须显式选卡**。输入清单里的 `device` 是 `cuda`
    （逻辑 0 号），不设它就会落到物理 0 号 —— 那通常是别人的训练任务。它随回执记进
    `measurement`/`candidate.adapter.identity`，事后能对上测的是哪张卡。
    """
    if not host:
        raise RemoteError('remote_host_required', 'backend=ssh 需要一个 host')
    run = Path(run_dir)
    evidence = run / f'verify-{int(verification_round)}'
    if not evidence.is_dir():
        raise RemoteError('evidence_missing', f'没有第 {verification_round} 轮证据: {evidence}')
    remote = work_dir or _remote_work_dir(run, verification_round)
    ssh = _ssh_argv(host, user=user, port=port, key_path=key_path)

    # ① 代码 + 运行器
    payload = _package_bytes()
    make = _run(ssh + [f'mkdir -p {shlex.quote(remote)} && chmod 700 {shlex.quote(remote)}'
                       f' && tar xzf - -C {shlex.quote(remote)}'],
                stdin=payload, timeout=timeout)
    if make.returncode != 0:
        raise RemoteError('remote_upload_failed', make.stderr.decode('utf-8', 'replace')[:400])
    upload_runner = _run(ssh + [f'cat > {shlex.quote(remote + "/" + RUNNER_NAME)}'],
                         stdin=RUNNER.encode('utf-8'), timeout=timeout)
    if upload_runner.returncode != 0:
        raise RemoteError('remote_upload_failed',
                          upload_runner.stderr.decode('utf-8', 'replace')[:400])

    # ② 证据与输入清单（**原样字节**：远了也要是同一份）
    bundle = io.BytesIO()
    with tarfile.open(fileobj=bundle, mode='w:gz') as archive:
        archive.add(evidence, arcname=f'evidence/verify-{int(verification_round)}')
        archive.add(run / 'contract.json', arcname='evidence/contract.json')
        archive.add(Path(inputs), arcname='inputs.json')
    sent = _run(ssh + [f'tar xzf - -C {shlex.quote(remote)}'], stdin=bundle.getvalue(),
                timeout=timeout)
    if sent.returncode != 0:
        raise RemoteError('remote_upload_failed', sent.stderr.decode('utf-8', 'replace')[:400])

    # ③ 跑测量
    device = '' if cuda_visible_devices in (None, '') else (
        f'CUDA_VISIBLE_DEVICES={shlex.quote(str(cuda_visible_devices))}')
    command = ' '.join([part for part in [
        f'cd {shlex.quote(remote)} &&',
        device,
        f'PYTHONPATH={shlex.quote(remote)}',
        shlex.quote(python), RUNNER_NAME,
        '--run-dir', shlex.quote(remote + '/evidence'),
        '--verification-round', str(int(verification_round)),
        '--inputs', shlex.quote(remote + '/inputs.json'),
        '--adapter', shlex.quote(adapter),
        '--warmup', str(int(warmup)), '--repeat', str(int(repeat)),
        '--min-forward-gain-pct', repr(float(min_forward_gain_pct)),
        '--out', shlex.quote(remote + '/' + RESULT_NAME),
    ] if part])
    done = _run(ssh + [command], timeout=timeout)
    if done.returncode != 0:
        detail = (done.stderr or done.stdout).decode('utf-8', 'replace').strip()
        raise RemoteError('remote_measurement_failed', detail[-600:])

    # ④ 取回执
    fetched = _run(ssh + [f'cat {shlex.quote(remote + "/" + RESULT_NAME)}'], timeout=timeout)
    if fetched.returncode != 0:
        raise RemoteError('remote_upload_failed', '回执没有落盘')
    try:
        receipt = json.loads(fetched.stdout.decode('utf-8'))
    except ValueError as error:
        raise RemoteError('remote_receipt_unreadable', str(error)) from error
    # 回执已经在本机了：远端那份临时目录是死的。拆不掉不算失败（回执更值钱），
    # 但**只在回执拿到之后**才拆 —— 否则失败现场没了。
    if not work_dir:
        _run(ssh + [f'rm -rf {shlex.quote(remote)}'], timeout=60)
    return receipt