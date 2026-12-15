"""Launch installed Python 3.12 H20 trials under the existing GPU lease."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time
import uuid

from operator_agent.execute import gpu_lease


def jobs(mode):
    if mode == 'reuse':
        for _ in range(2):
            yield 'C', 1024, 0
        return
    if mode != 'cold':
        yield mode, 0, 0
        return
    for n in (128, 1024, 4096):
        for index, arm in enumerate('ABCBCACAB'):
            for _ in range(2):
                yield arm, n, n*10+index


class UnconfirmedExit(RuntimeError):
    """The private remote job might still be running. Do not launch a replacement."""


def run_once(ssh, command, index, *, wait_s=900, directory="work"):
    # Each launch has a fresh private directory. Cold rounds share it, so use
    # a per-round marker written only after the Python process returns success.
    marker = shlex.quote(f'{directory}/.finished-{index}')
    deadline = time.monotonic() + wait_s
    try:
        ssh(f'(cd {shlex.quote(directory)} && {command}) && touch {marker}')
        return
    except subprocess.CalledProcessError as error:
        if 0 < error.returncode < 255:
            raise
    except subprocess.TimeoutExpired:
        pass
    while True:
        try:
            ssh(f'test -f {marker}', timeout=15)
            return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if time.monotonic() >= deadline:
                raise UnconfirmedExit(f'No exit receipt for {marker}. Retaining the GPU lease.')
            time.sleep(3)


def run(a):
    out = a.output
    out.mkdir(parents=True)
    gpu = 'GPU-'+json.loads(a.plan.read_bytes())['gpu']
    owner = uuid.uuid4().hex
    remote = a.remote.rstrip('/')+'/installed-'+owner
    sha = hashlib.sha256(a.wheel.read_bytes()).hexdigest()

    def ssh(command, timeout=900):
        subprocess.run(['ssh', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=4',
                        a.host, 'cd '+shlex.quote(remote)+' && '+command],
                       check=True, timeout=timeout)

    def copy(src, dst):
        subprocess.run(['scp', '-q', src, dst], check=True, timeout=90)

    gpu_lease.acquire(out, owner=owner, host=a.host, gpu_uuid=gpu, tool='installed',
                      deadline=time.time()+3600)
    active = False
    try:
        subprocess.run(['ssh', a.host, 'mkdir -m700 '+shlex.quote(remote)], check=True, timeout=30)
        copy(a.wheel, f'{a.host}:{remote}/')
        copy(a.plan, f'{a.host}:{remote}/plan.json')
        ssh("echo "+shlex.quote(sha+"  "+a.wheel.name)+" | sha256sum -c - && "
            + shlex.join([a.python, '-I', '-m', 'venv', '--system-site-packages', 'env'])
            + ' && env/bin/python -I -m pip install --no-index --no-deps --force-reinstall ./*.whl'
            + ' && mkdir work && mv plan.json work/')
        for i, (mode, n, cache) in enumerate(jobs(a.mode)):
            args = ['env', 'CUDA_VISIBLE_DEVICES='+gpu, 'HF_HUB_OFFLINE=1',
                    'TOKENIZERS_PARALLELISM=false', 'HF_HUB_DISABLE_PROGRESS_BARS=1',
                    f'TRITON_CACHE_DIR={remote}/jit-{cache}', f'CUDA_CACHE_PATH={remote}/cuda-{cache}',
                    'taskset', '-c', str(a.cpu), '../env/bin/python', '-I', '-u', '-m',
                    'remote_scripts.qwen.run', a.model, mode, str(n)]
            if a.mode == 'reuse':
                args[-4:] = ['remote_scripts.qwen.cache', remote+'/cache', a.model, mode, str(n)]
            active = True
            try:
                run_once(ssh, shlex.join(args), i)
            except subprocess.CalledProcessError:
                active = False  # remote shell returned a known nonzero exit
                raise
            active = False
            print(i, mode, n, cache, flush=True)
            copy(f'{a.host}:{remote}/work/results.jsonl', out)
    finally:
        if not active:
            gpu_lease.release(out, owner)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('model', 'remote', 'python', 'host'):
        p.add_argument('--'+name, required=True)
    for name in ('wheel', 'plan', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--cpu', type=int, required=True)
    p.add_argument('--mode', choices=('full','paired','cold','dispatch','reuse'), required=True)
    run(p.parse_args())
