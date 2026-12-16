"""Paired performance sessions starting from a measured, sealed parent."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .p1 import HERE, PLUGIN, ROOT, inputs, read, require
from .study import execute, policy, setup, target

ARMS = ('standard', 'operator')
TASKS = ('matmul', 'rmsnorm', 'attention')


def fixture(name):
    if name == 'attention':
        d, _ = inputs('attention')
        return dict(d, min_speedup=1.), (ROOT/'docs/v016/p35_candidate.py').read_text()
    if name == 'rmsnorm':
        record = read(ROOT/'docs/v012/repair/evidence.json')['sessions']['r5']
        return (dict(request='qwen3-rmsnorm-bf16-v3', operator=name, precision='bf16', hardware='h20',
                     shapes=[[81920 if os.environ.get('LAB_LARGE_RMS')=='1' else 32768, 2048]], dsl='triton', required_caps=['real_device'], min_speedup=1.),
                record['candidate'])
    require(name == 'matmul', 'Unknown task')
    return (dict(operator=name, request='fp16 4096x4096x4096 matmul, triton', shapes=[[4096]*3],
                 precision='fp16', dsl='triton', hardware='nvidia_gpu', min_speedup=1.2),
            (ROOT/'benchmarks/repro/matmul_strided_20261107/historical_fix.py').read_text())


def begin(work, name, mode, index, budget, *, candidate_sources=None):
    directory, gpu, env, runtime = setup(work, name, mode, budget, index)
    if name == 'rmsnorm':
        runtime['OPERATOR_AGENT_QWEN_CASES'] = str(ROOT/'debug/v012/repair-cases')
    decl, source = fixture(name)
    (work/'seed.py').write_text(source)
    config = dict(declaration=decl, gpu=gpu, budget=budget, tool_version=read(PLUGIN/'manifest.json')['tool_version'])
    if candidate_sources is not None:
        files = []
        for i, candidate in enumerate(candidate_sources, 1):
            path = work/f'{i:02}.py'
            path.write_text(candidate)
            files.append(str(path))
        config['candidate_plan'] = dict(level='L3', files=files)
    (work/'setup.json').write_text(json.dumps(config))
    subprocess.run([sys.executable, str(HERE/'baseline.py'), str(work)], env={**env, **runtime},
                   cwd=runtime['PYTHONPATH'], check=True)
    return directory, gpu, env, runtime


def run(work, name, mode, index):
    budget = policy(22, 5, 3600, **({'attention_experiments': True} if name == 'attention' else {}))
    directory, gpu, env, runtime = begin(work, name, mode, index, budget)
    text = target(work, directory)+f"""
请接续这个已冻结的 {name} 优化任务。第 1 轮已在同一块卡验证起始源码 {work/'seed.py'} 并测量 L3。
在保持完整正确性前提下尽量降低内核延迟。请自己分析瓶颈、登记可检验的优化假设和计数器预测，
用真实 NCU extended 对照父子两版并核对预测，尝试最多三次有依据的单变量修改。不要使用 profiler 时间判定加速。
优先采用账本推荐的最佳实现，退化时回退。保留一次独立 L3 终评。交付代码哈希、实测性能、计数器结论及未决问题。
当前使用 SSH 和 persistent 传输。独立终评可直接引用已通过探索的 candidate.py。
"""
    execute(work, text, mode, budget, gpu, runtime, env)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--execute', required=True, choices=TASKS)
    p.add_argument('--gpu', type=int, required=True)
    args = p.parse_args()
    for mode in ARMS[::-1] if args.execute == 'rmsnorm' else ARMS:
        work = args.root.resolve()/args.execute/mode
        if not (work/'meta.json').exists():
            print('start', work, flush=True)
            run(work, args.execute, mode, args.gpu)
