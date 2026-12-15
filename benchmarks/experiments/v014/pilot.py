"""Host launcher for H20 source pilots."""
import argparse
from pathlib import Path
import shlex
import subprocess
import time
import uuid

from benchmarks.experiments.v013.policy.experiment import EXP, ROOT, KERNELS, prepare, save
from operator_agent.execute import gpu_lease


def run(a):
    norm, activation = KERNELS/'candidate.py', KERNELS/'kernel.py'
    plan = prepare(norm, activation)
    gpu = 'GPU-'+plan['gpu']
    out = a.output
    out.mkdir(parents=True)
    owner = uuid.uuid4().hex
    remote = a.remote.rstrip('/')+'/pilot-'+owner
    save(out/'plan.json', plan)
    files = [norm, activation, out/'plan.json', Path(__file__).with_name('probe.py'),
             ROOT/'operator_agent/core/tolerance.py', ROOT/'operator_agent/decide/workloads/qwen.py',
             EXP/'v013/projection.py', EXP/'v013/policy/trial.py',
             *[EXP/'v012'/f'{m}.py' for m in ('compare_rms','numeric_gate','qwen_baseline','rmsnorm')]]
    def call(*args):
        subprocess.run(args, check=True, timeout=180)
    gpu_lease.acquire(out, owner=owner, host=a.host, gpu_uuid=gpu, tool='pilot', deadline=time.time()+1800)
    try:
        call('ssh', a.host, 'mkdir '+shlex.quote(remote))
        call('scp','-q',*files,f'{a.host}:{remote}/')
        jobs = [(tag,str(n)) for n in (128,1024,4096) for order in ('ABC','BCA','CAB') for tag in order]
        jobs = [('warm',)] + ([] if a.warm_only else jobs)
        if a.cache_check:
            jobs = [(tag, '1024') for tag in 'AABBCC']
        for i, args in enumerate(jobs):
            cache = i//2 if a.cache_check else i
            env = ['env','CUDA_VISIBLE_DEVICES='+gpu,'HF_HUB_OFFLINE=1','TOKENIZERS_PARALLELISM=false',
                   f'TRITON_CACHE_DIR={remote}/jit-{cache}', f'CUDA_CACHE_PATH={remote}/cuda-{cache}']
            cmd = shlex.join([*env,a.python,'-u','probe.py',a.model,*args])
            call('ssh',a.host,'cd '+shlex.quote(remote)+' && '+cmd)
            print(i,args,flush=True)
            if i%3 == 0 or i == len(jobs)-1:
                call('scp','-q',f'{a.host}:{remote}/pilot.jsonl',out)
    finally:
        gpu_lease.release(out,owner)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('model','remote','python','host'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--output',required=True,type=Path)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--warm-only', action='store_true')
    modes.add_argument('--cache-check', action='store_true')
    run(p.parse_args())
