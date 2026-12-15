"""H11/H13. Profile isolated kernels and one warm request under a common lease."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time
import uuid

from operator_agent.execute import gpu_lease
from .installed import run_once
from .trace_summary import summarize


def run(host, remote, python, model, wheel, plan, capture, output):
    output.mkdir(parents=True)
    owner = uuid.uuid4().hex
    work = remote.rstrip('/')+'/h13-'+owner
    gpu = 'GPU-'+json.loads(plan.read_bytes())['gpu']
    wheel_sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
    expected = hashlib.sha256(capture.read_bytes()).hexdigest()
    if capture.name != 'swiglu-4096-prefill.bf16' or plan.name != 'plan.json':
        raise ValueError('Unexpected input names')

    def ssh(command, timeout=420):
        return subprocess.check_output(['ssh', '-o', 'ServerAliveInterval=15', host,
                                        'cd '+shlex.quote(work)+' && '+command],
                                       text=True, timeout=timeout)

    def copy(*paths):
        subprocess.run(['scp', '-q', *paths], check=True, timeout=120)

    gpu_lease.acquire(output, owner=owner, tool='h13', host=host, gpu_uuid=gpu,
                      deadline=time.time()+2400)
    active = False
    try:
        alias = 'alias-'+owner+'|'+gpu[4:]
        try:
            gpu_lease.acquire_machine(alias, owner=owner, tool='h11')
        except gpu_lease.GpuLeaseBusy:
            pass
        else:
            gpu_lease.release_machine(alias, owner)
            raise RuntimeError('Alias bypassed lease')
        subprocess.run(['ssh', host, 'mkdir -m700 '+shlex.quote(work)], check=True, timeout=20)
        (output/'remote.txt').write_text(work)
        copy(capture, plan, Path(__file__).with_name('diagnostics.py'), wheel, host+':'+work+'/')
        ssh('echo '+shlex.quote(wheel_sha+'  '+wheel.name)+' | sha256sum -c - && '
            + shlex.join([python, '-I', '-m', 'venv', '--system-site-packages', 'env'])
            + ' && env/bin/python -I -m pip install --no-index --no-deps --force-reinstall *.whl')
        evidence = {}
        for mode in ('base', 'fusion', 'timeline', 'fallback'):
            args = ['env', 'CUDA_VISIBLE_DEVICES='+gpu, 'HF_HUB_OFFLINE=1',
                    'TRITON_CACHE_DIR='+work+'/jit', 'CUDA_CACHE_PATH='+work+'/cuda', 'TMPDIR='+work]
            if mode in ('base', 'fusion'):
                args.extend(['/usr/local/cuda/bin/ncu', '--profile-from-start', 'off', '--metrics',
                             'dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum', '--csv',
                             '--page', 'raw', '--print-units', 'base', '--log-file', mode+'.csv'])
            elif mode == 'timeline':
                args.extend(['/usr/local/cuda/bin/nsys', 'profile', '--trace=cuda,nvtx', '--sample=none',
                             '--cpuctxsw=none', '--capture-range=cudaProfilerApi', '--capture-range-end=stop',
                             '--export=sqlite', '-o', 'trace'])
            else:
                args.append('PATH=/usr/bin:/bin')
            command = shlex.join(args+['env/bin/python', '-I', 'diagnostics.py', mode, model, expected])
            active = True
            try:
                run_once(ssh, command+f' > {mode}.log', mode, wait_s=420, directory='.')
            except subprocess.CalledProcessError:
                active = False
                raise
            active = False
            copy(host+':'+work+'/'+mode+'.log', output)
            log = (output/(mode+'.log')).read_text()
            row, = [json.loads(line) for line in log.splitlines() if line.startswith('{"mode":')]
            if row['mode'] != mode or row['gpu'] != gpu[4:]:
                raise ValueError('Wrong worker identity')
            evidence[mode] = row
            if mode != 'fallback':
                name = 'trace.sqlite' if mode == 'timeline' else mode+'.csv'
                copy(host+':'+work+'/'+name, output)
            print(mode, flush=True)
        for key in ('token', 'input_sha'):
            if evidence['timeline'][key] != evidence['fallback'][key]:
                raise ValueError('Unprofiled trajectory drift')
        result = dict(wheel=wheel_sha, alias_refused=True, runs=evidence, metrics=summarize(output))
        (output/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    finally:
        if not active:
            gpu_lease.release(output, owner)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('host', 'remote', 'python', 'model'):
        parser.add_argument('--'+name, required=True)
    for name in ('wheel', 'plan', 'capture', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    run(**vars(parser.parse_args()))
