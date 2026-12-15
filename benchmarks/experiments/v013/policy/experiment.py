"""Plan, execute an isolated H20 A/B experiment, and publish a gated dispatch table."""
import argparse
import hashlib
import json
import shlex
import subprocess
import time
import uuid
from pathlib import Path

from operator_agent.decide.workloads.qwen import decide, plan
from operator_agent.execute import gpu_lease

ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT/'docs/v013'
EXP = ROOT/'benchmarks/experiments'


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


KERNELS = EXP/'v013/kernels'


def prepare(norm, activation):
    profile = load(DOC/'profile.json')
    evidence = load(DOC/'swiglu/evidence.json')
    policy = plan(load(DOC/'ranking.json'), evidence)
    if (profile['uuid'] != policy['gpu'] or profile['source_hash'] != policy['rms_sha']
            or profile['torch'] != evidence['model']['torch']):
        raise ValueError('Discovery workload drift')
    for path, name, key in [(norm, 'candidate.py', 'rms_sha'), (activation, 'kernel.py', 'source_hash')]:
        if path.name != name or hashlib.sha256(path.read_bytes()).hexdigest() != policy[key]:
            raise ValueError('Kernel source mismatch')
    return policy


def run(args):
    policy = prepare(args.norm, args.activation)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(out/'plan.json', policy)
    owner = uuid.uuid4().hex
    gpu = 'GPU-'+policy['gpu']
    remote = args.remote.rstrip('/')+'/trial-'+owner
    files = [args.norm, args.activation, out/'plan.json', Path(__file__).with_name('trial.py'),
             ROOT/'operator_agent/core/tolerance.py', ROOT/'operator_agent/decide/workloads/qwen.py',
             EXP/'v013/projection.py', *[EXP/'v012'/f'{m}.py' for m in
                                       ('compare_rms', 'numeric_gate', 'qwen_baseline', 'rmsnorm')]]
    gpu_lease.acquire(out, owner=owner, host=args.host, gpu_uuid=gpu, tool='qwen_policy',
                      deadline=time.time()+1200)
    try:
        subprocess.run(['ssh', args.host, 'mkdir '+shlex.quote(remote)], check=True, timeout=30)
        subprocess.run(['scp', '-q', *files, f'{args.host}:{remote}/'], check=True, timeout=60)
        command = shlex.join(['env', 'CUDA_VISIBLE_DEVICES='+gpu, 'HF_HUB_OFFLINE=1',
                              'TOKENIZERS_PARALLELISM=false', args.python, '-u', 'trial.py', args.model])
        subprocess.run(['ssh', args.host, f'cd {shlex.quote(remote)} && {command}'], check=True, timeout=900)
        subprocess.run(['scp', '-q', f'{args.host}:{remote}/trial.json', out], check=True, timeout=60)
    finally:
        gpu_lease.release(out, owner)
    trial = load(out/'trial.json')
    if trial['torch'] != load(DOC/'profile.json')['torch']:
        raise ValueError('Trial PyTorch version drift')
    result = decide(policy, trial)
    save(out/'decision.json', result)
    print(result['routes'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--norm', type=Path, default=KERNELS/'candidate.py')
    parser.add_argument('--activation', type=Path, default=KERNELS/'kernel.py')
    parser.add_argument('--output', required=True, type=Path)
    for arg in ('remote', 'model', 'python'):
        parser.add_argument('--'+arg, required=True)
    parser.add_argument('--host', default='h20')
    run(parser.parse_args())
