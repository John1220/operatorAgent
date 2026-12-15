"""Run KernelAgent's generator and one native optimization worker on H20."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import time
from pathlib import Path


TEST = '''from kernel import kernel_function
from pathlib import Path
import runpy
import torch

torch.set_float32_matmul_precision("highest")
problem = runpy.run_path(str(Path(__import__("os").environ["KA_PROBLEM"])))
reference = problem["Model"](*problem["get_init_inputs"]()).cuda().eval()
with torch.no_grad():
    for seed in (137, 283):
        torch.manual_seed(seed)
        A, B = (x.cuda() for x in problem["get_inputs"]())
        expected = reference(A, B)
        actual = kernel_function(A, B)
        assert actual.dtype == torch.float32 and actual.device == A.device
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
print("PASS")
'''


def sha(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


def precision_violation(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return f'Invalid candidate Python at line {error.lineno}: {error.msg}'
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {'float16', 'bfloat16', 'float8e4nv', 'dot_scaled'}:
            return f'{node.attr} does not satisfy this IEEE FP32 task'
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'dot':
            if not any(kw.arg == 'input_precision' and isinstance(kw.value, ast.Constant)
                       and kw.value.value == 'ieee' for kw in node.keywords):
                return 'Triton dot requires explicit input_precision="ieee"'
    return None


def configure(worker, torch):
    from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
        BottleneckResult, OptimizationOrchestrator,
    )

    # Only the standalone benchmark subprocess defaults to BF16 by source text.
    # Use its native CLI with a fixed FP32 default and disable that inference.
    import triton_kernel_agent.opt_worker_component.benchmarking.benchmark as bench_module

    helper = Path(bench_module.__file__).with_name('kernel_subprocess.py')
    source = helper.read_text()
    start = source.find('    # Auto-detect dtype from kernel source')
    if start >= 0:
        stop = source.index('    if not args.quiet:', start)
        helper.write_text(source[:start].replace('default="bfloat16"', 'default="float32"', 1) + source[stop:])
    prepare = bench_module.prepare_pytorch_model

    def prepare_fp32(*args, **kwargs):
        return prepare(*args, **{**kwargs, 'dtype': torch.float32})

    bench_module.prepare_pytorch_model = prepare_fp32
    create_ncu_wrapper = worker.profiler.wrapper_factory.create_ncu_wrapper
    worker.profiler.wrapper_factory.create_ncu_wrapper = (
        lambda *args, **kwargs: create_ncu_wrapper(*args, **{**kwargs, 'dtype_inference': False})
    )
    worker.profiler.ncu_timeout_seconds = 35

    analyze = OptimizationOrchestrator._profile_and_analyze

    def analyze_or_continue(self, code, problem, number):
        results, roofline, metrics = analyze(self, code, problem, number)
        if results:
            return results, roofline, metrics
        self.logger.warning('Continuing this round without a usable NCU diagnosis')
        return [BottleneckResult(
            category='underutilized', summary='No usable NCU diagnosis. Use the timings and source.',
            reasoning='The bottleneck is unknown. Keep IEEE FP32 and try a measurable implementation change.',
            root_causes=[], recommended_fixes=[],
        )], roofline, metrics

    OptimizationOrchestrator._profile_and_analyze = analyze_or_continue
    return worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--problem', type=Path, required=True)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--model', default='GLM-5.3-Flash')
    parser.add_argument('--revision', required=True)
    args = parser.parse_args()
    started = time.monotonic()
    output = args.output.resolve()
    output.mkdir(exist_ok=False)
    problem = args.problem.resolve()
    os.environ.update(KA_PROBLEM=str(problem), NVIDIA_TF32_OVERRIDE='0')

    import torch
    import triton
    from kernel_perf_agent.kernel_opt.diagnose_prompt import gpu_specs
    from triton_kernel_agent import TritonKernelAgent, VerificationWorker
    from triton_kernel_agent.opt_worker import OptimizationWorker

    gpu = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1 or str(gpu.uuid).removeprefix('GPU-') != args.gpu_uuid.removeprefix('GPU-'):
        raise RuntimeError('KernelAgent requires the same pinned H20 as DSH')
    torch.set_float32_matmul_precision('highest')
    if gpu_specs.get_gpu_specs(gpu.name) is None:
        # H20 estimates already used by DSH core/hardware_caps.py, plus probe facts.
        gpu_specs.GPU_SPECS_DATABASE = {**gpu_specs.GPU_SPECS_DATABASE, gpu.name: dict(
            name=gpu.name, architecture='Hopper', peak_fp32_tflops=39.5, peak_fp16_tflops=148.0,
            peak_bf16_tflops=148.0, peak_memory_bw_gbps=4000, sm_count=gpu.multi_processor_count,
            max_threads_per_sm=gpu.max_threads_per_multi_processor, l2_cache_mb=60,
            memory_gb=round(gpu.total_memory / 1024 ** 3), memory_type='HBM3',
        )}

    ledger = output / 'candidates.jsonl'
    ledger.touch()
    phase = 'generate'
    native_verify = VerificationWorker._single_verification_pass

    def verify_with_budget(self, code):
        number = len(ledger.read_text().splitlines()) + 1
        if number > 5:
            return False, '', 'All five exploration slots have been used', None
        entered = time.monotonic()
        (output / f'candidate-{number}.py').write_text(code)
        violation = precision_violation(code)
        result = (False, '', violation, violation) if violation else native_verify(self, code)
        with ledger.open('a') as stream:
            stream.write(json.dumps(dict(number=number, phase=phase, source_hash=sha(code),
                correct=result[0], duration_s=round(time.monotonic() - entered, 3),
                feedback=(result[2] or result[1])[-1600:])) + '\n')
        return result

    VerificationWorker._single_verification_pass = verify_with_budget
    source = problem.read_text()
    policy = ('The candidate must use IEEE float32 inputs, output and arithmetic. '
              'Use input_precision="ieee" on tl.dot. No lower precision, TF32, '
              'torch.matmul fallback, or input assumptions.')
    intent = (f'Generate a Triton kernel_function(A, B) for this exact KernelBench problem. {policy} '
              'Start with a simple blocked kernel. Return one concise Python code block so it can be run immediately. '
              'Defer tuning tiling and launch parameters until there is measured feedback on H20.')
    # This checkout's generation and refinement templates render test_code,
    # but do not render their problem_description argument.
    task_header = '\n'.join('# ' + line for line in (intent + '\n\n' + source).splitlines())
    test = task_header + '\n\n' + TEST
    generator = TritonKernelAgent(num_workers=1, max_rounds=5, log_dir=str(output / 'generation'),
                                  model_name=args.model, high_reasoning_effort=False, test_timeout_s=90)
    result = generator.generate_kernel(intent + '\n\n' + source, test_code=test, generate_default_test=False)
    if not result['success']:
        raise RuntimeError(f'KernelAgent generation failed: {result["message"]}')
    wrapper = '\n\nimport torch as _kb_torch\n\n\nclass ModelNew(_kb_torch.nn.Module):\n'
    wrapper += '    def forward(self, A, B):\n        return kernel_function(A, B)\n'

    def save_candidate(code):
        (output / 'candidate.py').write_text(code)
        (output / 'solution.py').write_text(code + wrapper)

    best = result['kernel_code']
    save_candidate(best)
    generation_s = time.monotonic() - started

    phase = 'optimize'
    remaining = 5 - len(ledger.read_text().splitlines())
    metrics = {}
    if remaining:
        worker = OptimizationWorker(worker_id=0, workdir=output / 'optimization', log_dir=output / 'optimization/logs',
                                    max_rounds=remaining, openai_model=args.model, high_reasoning_effort=False,
                                    gpu_name=gpu.name, ncu_bin_path='/usr/local/cuda/bin/ncu')
        configure(worker, torch)
        # One submission per optimization round. Failures feed the next outer round.
        native_refine = worker.verification_worker.verify_with_refinement
        worker.verification_worker.verify_with_refinement = (
            lambda *a, **kw: native_refine(*a, **{**kw, 'max_refine_attempts': 0})
        )
        worker.verification_worker.test_timeout_s = 90
        # The native optimizer reads the problem file as prompt text as well as loading the reference model.
        tuning_problem = output / problem.name
        tuning_problem.write_text(f'# {policy}\n{source}')
        _, best, metrics = worker.optimize_kernel(best, tuning_problem, test, max_opt_rounds=remaining)
    save_candidate(best)
    timings = dict(wall_s=round(time.monotonic() - started, 3), generation_s=round(generation_s, 3))
    evidence = dict(model=args.model, kernelagent_revision=args.revision, gpu_uuid=str(gpu.uuid),
                    torch=torch.__version__, triton=triton.__version__, precision='ieee_fp32',
                    problem_sha256=sha(source), source_hash=sha(best), max_candidates=5,
                    timings=timings, generation_rounds=result['rounds'], optimization=metrics)
    (output / 'kernelagent.json').write_text(json.dumps(evidence, indent=2, default=str))
    print(json.dumps({k: v for k, v in evidence.items() if k != 'optimization'}), flush=True)


if __name__ == '__main__':
    main()
