"""H04-H06 and H09. Use installed local and GPU wheels. No SSH commands from the model."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time
import uuid

from operator_agent.execute import gpu_lease
from operator_agent.app.workloads.swiglu_session import verify
from benchmarks.experiments.v013.swiglu.launch import run as launch


TASK = """先用 swiglu_prepare，随后必须用 swiglu_verify 开发 Qwen3 SwiGLU。
计算 silu(gate)*up。g 和 u 为 gate 和 up 升至 FP32，SiLU 输出必须先舍入 BF16，
再用 FP32 乘 up。工具根据你提交的逐元素表达式生成 Triton 核。expr 只可使用
g、u、乘法、括号、sigmoid(x)、bf16(x)（舍入再升回 FP32），不要写赋值。
自行选 block 和 warps。最多两次开发。通过即调用 swiglu_final，source 使用通过的
源码 SHA256。简报真实结果，不作速度推断。"""


def run(a):
    out = a.output.resolve()
    out.mkdir(parents=True)
    plan = json.loads(a.plan.read_bytes())
    gpu = 'GPU-'+plan['gpu']
    owner = uuid.uuid4().hex
    remote = a.remote.rstrip('/')+'/check-'+owner
    work = remote+'/work'
    digest = hashlib.sha256(a.wheel.read_bytes()).hexdigest()
    local = a.control.absolute()
    profile = Path.home()/'.dsh/profiles/desktop/cordis.patch.yml'

    def ssh(cmd):
        subprocess.run(['ssh',a.host, 'cd '+shlex.quote(remote)+' && '+cmd], check=True, timeout=360)

    def copy(src, dst):
        subprocess.run(['scp','-q',src,dst], check=True, timeout=60)

    def worker(*args):
        ssh('cd work && '+shlex.join(['env','CUDA_VISIBLE_DEVICES='+gpu,'HF_HUB_OFFLINE=1',
            'TOKENIZERS_PARALLELISM=false','TRITON_CACHE_DIR='+remote+'/jit','CUDA_CACHE_PATH='+remote+'/cuda',
            '../env/bin/python','-I',*args]))

    gpu_lease.acquire(out, owner=owner, host=a.host, gpu_uuid=gpu, tool=a.mode,
                      deadline=time.time()+1800)
    try:
        subprocess.run(['ssh',a.host,'mkdir -m700 '+shlex.quote(remote)], check=True, timeout=30)
        copy(a.wheel, f'{a.host}:{remote}/')
        copy(a.plan, f'{a.host}:{remote}/plan.json')
        ssh('echo '+shlex.quote(digest+'  '+a.wheel.name)+' | sha256sum -c - && '+
            shlex.join([a.python,'-I','-m','venv','--system-site-packages','env'])+
            ' && env/bin/python -I -m pip install --no-index --no-deps --force-reinstall ./*.whl'
            ' && mkdir work && mv plan.json work/ && ln -s env .venv')
        (out/'environment.json').write_text(json.dumps(dict(wheel=digest, owner=owner, gpu=gpu)))
        if a.mode == 'fresh':
            copy(Path(__file__).with_name('fresh_swiglu.py'), f'{a.host}:{work}/')
            worker('fresh_swiglu.py',a.model)
            copy(f'{a.host}:{work}/fresh.json',out)
            copy(f'{a.host}:{work}/*.bf16',out)
            manifest = json.loads((out/'fresh.json').read_bytes())
            expected = {f'swiglu-{n}-{phase}.bf16' for n in (128,1024,4096)
                        for phase in ('prefill','decode')}
            if set(manifest) != expected or any(hashlib.sha256((out/k).read_bytes()).hexdigest()
                                                  != v['sha256'] for k,v in manifest.items()):
                raise ValueError('Holdout identity mismatch')
            return
        if a.mode in ('numeric','restore','drift'):
            name = a.mode
            if name == 'restore':
                from operator_agent.decide.workloads.windows import report
                results = report(out.parent)
                numeric = json.loads((out.parent/'numeric/numeric.json').read_bytes())
                approved = {}
                for n, result in results.items():
                    checks = [numeric[f'{n}-{j}-{backend}'] for j in range(2) for backend in ('default','math')]
                    approved[n] = (result['performance_confirmed']
                                   and all(row['BC']['first'] is None for row in checks)
                                   and all(row['BC']['mismatches'] == 0 for row in checks[1::2]))
                (out/'approved.json').write_text(json.dumps(approved))
                copy(out/'approved.json', f'{a.host}:{work}/')

            copy(Path(__file__).with_name(name+'.py'), f'{a.host}:{work}/')
            worker(name+'.py',a.model)
            copy(f'{a.host}:{work}/{name}.json',out)
            return
        worker('-m','remote_scripts.qwen.swiglu','capture',a.model)
        copy(f'{a.host}:{work}/captures.json',out)
        cfg = dict(host=a.host, work=work, gpu=plan['gpu'], fixed=plan['source_hash'],
                   captures=hashlib.sha256((out/'captures.json').read_bytes()).hexdigest(),
                   deadline=time.time()+1200)
        (out/'job.json').write_text(json.dumps(cfg))
        for mode in ('dev','final'):
            row = verify(out, mode)
            print(row, flush=True)
            if not row['ok']:
                raise ValueError('Fixed candidate failed')
        launch(out,profile,python=local,prompt=TASK,
               client_args=['-I','-m','operator_agent.app.workloads.swiglu_session',str(out)])
    finally:
        gpu_lease.release(out, owner)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('model','remote','python','host'):
        p.add_argument('--'+name, required=True)
    for name in ('wheel','plan','output','control'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--mode', choices=('numeric','swiglu','restore','drift','fresh'), required=True)
    run(p.parse_args())
