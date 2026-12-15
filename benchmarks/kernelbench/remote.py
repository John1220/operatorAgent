"""Isolated H20 workspace and independent upstream scoring."""
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid

from benchmarks.experiments.v014.audit import final_source, sha
from operator_agent.execute import gpu_lease

REV = '423217d9fda91e0c2d67e4a43bf62f96f6d104f1'


def setup(host, work, *, gpu_index=2):
    if type(gpu_index) is not int or gpu_index < 0:
        raise ValueError('Invalid GPU index')
    if not re.fullmatch(r'[a-zA-Z0-9][\w.@-]*', host):
        raise ValueError('Invalid SSH host')
    remote = '/data3/operator-work/kb-' + uuid.uuid4().hex
    gpu = subprocess.check_output(['ssh', host,
        f'nvidia-smi -i {gpu_index} --query-gpu=uuid,name --format=csv,noheader'], text=True).strip()
    gpu, name = gpu.split(', ')
    if not re.fullmatch('GPU-[a-fA-F0-9-]+', gpu) or name != 'NVIDIA H20':
        raise ValueError(f'Expected H20 on GPU {gpu_index}')
    subprocess.run(['ssh', host, f'mkdir -m700 {remote} && cd {remote} && '
                    '/data/miniconda3/envs/qwenimage/bin/python3.12 -I -m venv --system-site-packages .venv'],
                   check=True)
    (work/'remote').write_text(remote)
    os.environ.update(OPERATOR_AGENT_REQUIRED_GPU=str(gpu_index), OPERATOR_AGENT_REQUIRED_GPU_UUID=gpu,
                      OPERATOR_AGENT_REQUIRED_GPU_NAME=name, REMOTE_WORK_DIR=remote,
                      REMOTE_RUNNER_PATH=remote+'/run_kernel.py')
    return remote, gpu


def score(args, work, remote, gpu):
    source = final_source(work/'run')
    solution = work/'solution.py'
    solution.write_bytes(source.read_bytes() + b'\n\nimport torch as _torch\n'
                         b'class ModelNew(_torch.nn.Module):\n'
                         b'    def forward(self, *args):\n        return kernel(*args)\n')
    subprocess.run(['scp', '-qr', source, solution, work/'problem.py', Path(__file__).with_name('evaluate.py'),
                    args.kernelbench/'src', args.host+':'+remote+'/'], check=True)
    owner = uuid.uuid4().hex
    gpu_lease.acquire(work, owner=owner, tool='mini5', host=args.host, gpu_uuid=gpu, deadline=time.time()+900)
    proc = subprocess.run(['ssh', args.host, f'cd {remote} && TORCHINDUCTOR_CACHE_DIR={remote}/inductor '
        f'.venv/bin/python -I evaluate.py --kernelbench . --revision {REV} --candidate candidate.py '
        f'--source-hash {sha(source)} --solution solution.py --gpu-uuid {gpu} --output score.json'],
        timeout=600)
    if 0 <= proc.returncode < 255:
        gpu_lease.release(work, owner)
    subprocess.run(['scp', '-q', args.host+':'+remote+'/score.json', work], check=True)
    data = json.loads((work/'score.json').read_text())
    if (data['source_hash'], data['solution_sha256'], data['problem_sha256']) != (
            sha(source), sha(solution), sha(work/'problem.py')):
        raise ValueError('Scoring evidence mismatch')
    return dict(status='passed' if proc.returncode == 0 and data['kernelbench']['correctness']
                else 'score_failed', speedup=data['speedup'])
