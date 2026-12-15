"""Evaluate the Mini-5 export on one H20 with the upstream KernelBench evaluator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernelbench', required=True, type=Path)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--source-hash', required=True)
    parser.add_argument('--solution', required=True, type=Path)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    source = args.candidate.read_bytes()
    solution = args.solution.read_bytes()
    if hashlib.sha256(source).hexdigest() != args.source_hash or not solution.startswith(source):
        parser.error('the solution must contain the sealed DSH candidate verbatim')

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_uuid
    os.environ['TORCH_CUDA_ARCH_LIST'] = 'Hopper'
    import torch
    import triton

    sys.path.insert(0, str(args.kernelbench.resolve() / 'src'))
    import types
    def disabled(*args, **kwargs):
        raise RuntimeError('Evaluation only')
    for name, symbol in [('openai','OpenAI'), ('litellm','completion')]:
        stub = types.ModuleType(name)
        setattr(stub,symbol,disabled)
        sys.modules[name] = stub
    from kernelbench.eval import eval_kernel_against_ref
    from kernelbench.timing import measure_ref_program_time

    device = torch.device('cuda:0')
    properties = torch.cuda.get_device_properties(device)
    if str(properties.uuid).removeprefix('GPU-') != args.gpu_uuid.removeprefix('GPU-'):
        raise RuntimeError('KernelBench is not running on the DSH GPU')
    torch.set_float32_matmul_precision('highest')
    problem = args.kernelbench / "problem.py"
    ref = problem.read_text()
    result = eval_kernel_against_ref(
        ref, solution.decode(), num_correct_trials=5, num_perf_trials=100,
        measure_performance=True, timing_method='cuda_event',
        device=device, backend='triton', precision=torch.float32, verbose=True)
    baselines = {}
    for name, compiled in (('eager', False), ('torch_compile', True)):
        try:
            baselines[name] = measure_ref_program_time(
                'KernelBench Mini-5', ref, num_trials=100, use_torch_compile=compiled,
                timing_method='cuda_event', device=device, precision='fp32', verbose=True)
        except (RuntimeError, ValueError) as error:
            baselines[name] = {'error': str(error)}
    ratios = {name: row['mean'] / result.runtime for name, row in baselines.items()
              if result.correctness and result.runtime > 0 and 'mean' in row}
    evidence = dict(kernelbench_revision=args.revision, problem_sha256=hashlib.sha256(problem.read_bytes()).hexdigest(),
                    source_hash=args.source_hash, solution_sha256=hashlib.sha256(solution).hexdigest(),
                    gpu=dict(name=properties.name, uuid=str(properties.uuid)), torch=torch.__version__,
                    triton=triton.__version__, float32_matmul_precision=torch.get_float32_matmul_precision(),
                    correctness_trials=5, performance_trials=100, timing_method='cuda_event',
                    kernelbench=result.model_dump(mode='json'), baselines=baselines, speedup=ratios)
    with args.output.open('x') as stream:
        json.dump(evidence, stream, ensure_ascii=False, indent=2)
    return int(not result.correctness or result.runtime <= 0)


if __name__ == '__main__':
    raise SystemExit(main())
