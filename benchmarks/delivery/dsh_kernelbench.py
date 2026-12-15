"""Run installed DSH on KernelBench L1-1 and export its sealed final candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import yaml

# Reuse the installed DSH launcher and Host/MCP session configuration.
from . import dsh_training_repro_agent as harness


PROBLEM = Path('KernelBench/level1/1_Square_matrix_multiplication_.py')
VERIFY = 'mcp__operator__operator_verify'


class ProfileLoader(yaml.SafeLoader):
    # DSH reads YAML 1.2, where model reasoning keys such as `off` are strings.
    yaml_implicit_resolvers = {
        first: [entry for entry in entries if entry[0] != 'tag:yaml.org,2002:bool']
        for first, entries in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }


ProfileLoader.add_implicit_resolver('tag:yaml.org,2002:bool', re.compile(r'^(true|false)$', re.I), 'tTfF')


def make_prompt(problem, run, host, gpu_uuid):
    return f'''请完成 KernelBench Level 1 第 1 题，在一张 H20 上从零生成并优化 Triton kernel。
按原题做 A[4096,4096] @ B[4096,4096] -> C[4096,4096] 的 FP32 矩阵乘。
用 MCP operator_prepare 冻结这些字段：operator=matmul, precision=fp32, shapes=[[4096,4096,4096]],
hardware=h20, dsl=triton, required_caps=["real_device"], run_dir={run}，
host_budget={{"wall_clock_s":1200,"max_verifications":6,"max_model_calls":18,
"max_output_tokens_per_call":16384,"total_output_token_reservations":196608}}。
调用 operator_context(phase="generate", backend="ssh")，按契约写 kernel(A, B)。保持 IEEE FP32 语义，
不能委托给 torch.matmul、torch.mm 或其它现成乘法库，不改题目、精度、输入或参考。
所有 operator_verify 走 backend="ssh", host="{host}", timeout=480；MCP 环境已钉物理卡 {gpu_uuid}。
把完整候选通过 code 字段提交，candidate_origin="outer"；按工具回执检查正确性、测性能、迭代。
先提交一版简短的正确实现（约 80 行以内），拿到真机回执再考虑复杂优化。面向用户的阶段说明保持简洁。
保留一次 verification_purpose="final" 给已经完整通过 L2 的同一源码。即使未加速，也交付正确候选的终评。
最终报告实际验证轮次、正确性、实测性能与基线及最终源码路径。此会话结束后由独立进程运行 KernelBench 原题评测。

原题源码
```python
{problem}
```
'''


def export_candidate(run, work, calls, *, kernelbench=True):
    """Export only a completed DSH final round with the original source bytes."""
    final_calls = [call for call in calls if call['tool'] == VERIFY
                   and call['input'].get('verification_purpose') == 'final'
                   and call['input'].get('run_dir') == str(run)]
    if not final_calls:
        raise ValueError('DSH did not submit a final verification')
    submitted = [call['input'] for call in final_calls]
    # The Headless event stream truncates long tool responses. Use the actual
    # supervisor receipt matched to an observed submission for final binding.
    for request_path in (run / 'tool-calls').glob('*/request.json'):
        request = json.loads(request_path.read_text())
        arguments = request.get('arguments') or {}
        if request.get('name') != 'operator_verify' or not any(
                all(arguments.get(key) == value for key, value in call.items()) for call in submitted):
            continue
        response_path = request_path.with_name('result.json')
        if not response_path.is_file():
            continue
        response = json.loads(response_path.read_text())
        receipt = json.loads(response['content'][0]['text'])
        if receipt.get('verification_purpose') != 'final' or type(receipt.get('round')) is not int:
            continue
        directory = run / f"verify-{receipt['round']}"
        if not (directory / 'complete.json').is_file():
            continue
        complete = json.loads((directory / 'complete.json').read_text())
        result = json.loads((directory / 'result.json').read_text())
        if (not complete.get('evidence_complete') or result.get('levels', {}).get('L2') is not True
                or result.get('source_hash') != receipt.get('source_hash')):
            continue
        raw = (directory / 'candidate.py').read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if complete['files_sha256']['candidate.py'] != digest or result.get('source_hash') != digest:
            raise ValueError('DSH final candidate hash differs from its receipt')
        if complete['files_sha256']['result.json'] != hashlib.sha256(
                (directory / 'result.json').read_bytes()).hexdigest():
            raise ValueError('DSH final result hash differs from its receipt')
        (work / 'candidate.py').write_bytes(raw)
        if kernelbench:
            wrapper = '\n\nimport torch as _kb_torch\n\n\nclass ModelNew(_kb_torch.nn.Module):\n'
            wrapper += '    def forward(self, A, B):\n        return kernel(A, B)\n'
            (work / 'solution.py').write_bytes(raw + wrapper.encode())
        return dict(round=result['round'], source_hash=digest, receipt=str(directory / 'result.json'),
                    tool_receipt=str(response_path))
    raise ValueError('DSH did not seal a final candidate with L2 correctness')


def optimization_summary(run, final, qwen_cases=None):
    """Rebuild the captured workload when checking a sealed profile comparison."""
    from .autonomous_prompt import experiment_summary
    if qwen_cases is None:
        return experiment_summary(run, final)
    with patch.dict(os.environ, OPERATOR_AGENT_QWEN_CASES=str(qwen_cases.resolve())):
        return experiment_summary(run, final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', required=True, type=Path)
    parser.add_argument('--plugin', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--qwen-cases', type=Path, help='Directory of captured Qwen3 RMSNorm tensors')
    mode.add_argument('--kernelbench', type=Path)
    mode.add_argument('--optimize-seed', type=Path, help='Correct kernel source, paired with --declaration')
    parser.add_argument('--reduction-hint', action='store_true', help='Provide the eager reduction layout for assisted repair')
    parser.add_argument('--qwen-parent', type=Path, help='Optimize a sealed v3 Qwen session on 2x40960 prefill')
    parser.add_argument('--repair-session', type=Path, help='Sealed Qwen session to reproduce and repair')
    parser.add_argument('--declaration', type=Path)
    parser.add_argument('--counter-arm', choices=('on', 'off'),
                        help='Paired one-change pilot with the same verification limits')
    parser.add_argument('--work-dir', default='/data3/operator-work')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--host', default='h20')
    parser.add_argument('--gpu-index', required=True, type=int)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--gpu-name', default='NVIDIA H20')
    parser.add_argument('--provider-profile', type=Path,
                        default=Path.home() / '.dsh/profiles/desktop/cordis.patch.yml')
    parser.add_argument('--credential-store', type=Path, default=Path.home() / '.dsh/.credentials.yaml')
    parser.add_argument('--provider', default='chaosuan')
    parser.add_argument('--model', default='GLM-5.3-Flash')
    parser.add_argument('--reasoning-effort', default='low')
    parser.add_argument('--prompt-variant', default='blind', choices=('blind', 'context_first', 'revision'),
                        help='blind: the standard task; context_first: the optimize context '
                             'is the routing point for the next action. revision: fixed MatMul '
                             'intervention followed by one autonomous experiment')
    args = parser.parse_args()
    if 'deepseek' in args.model.lower() and args.reasoning_effort not in ('low', 'medium', 'high', 'xhigh'):
        parser.error('DeepSeek requires --reasoning-effort low or higher')
    if args.prompt_variant == 'revision' and (args.counter_arm or not args.optimize_seed):
        parser.error('revision requires --optimize-seed without --counter-arm')
    if args.counter_arm and not (args.optimize_seed or args.qwen_cases):
        parser.error('--counter-arm requires --optimize-seed or --qwen-cases')
    if args.reduction_hint and not args.repair_session:
        parser.error('--reduction-hint requires --repair-session')
    if args.repair_session and not args.qwen_cases:
        parser.error('--repair-session requires --qwen-cases')
    if args.qwen_parent and (not args.qwen_cases or args.repair_session or args.counter_arm != 'on'):
        parser.error('--qwen-parent requires --qwen-cases --counter-arm on, without --repair-session')
    configured = yaml.load(args.provider_profile.read_text(), Loader=ProfileLoader)
    provider = next((item.get('config', {}).get('providers', {}).get(args.provider)
                     for item in configured if item.get('id') == 'llm-pi-ai'), None)
    if not provider or not any(model['id'] == args.model for model in provider['models']):
        parser.error(f'{args.provider}/{args.model} is not configured in the selected DSH profile')
    model = next(model for model in provider['models'] if model['id'] == args.model)
    provider = {**provider,
                'compat': {**provider.get('compat', {}), 'supportsReasoningEffort': True},
                'models': [{**model, 'maxTokens': max(model.get('maxTokens') or 0, 16384)}]}

    # pi-ai only sends the GLM thinking switch for reasoning-capable ZAI models.
    if (args.repair_session or args.qwen_parent) and args.model == 'GLM-5.3-Flash' and args.reasoning_effort == 'off':
        provider['compat']['thinkingFormat'] = 'zai'
        provider['models'][0]['reasoning'] = True

    python = args.python.absolute()
    work = args.output.resolve()
    work.mkdir(parents=True)
    root = work / 'session'
    root.mkdir()
    run = root / 'run'
    env = harness.environment(root, python)
    env.update(HOME=str(Path.home()), DSH_HOME=str(root / 'profiles'),
               OPERATOR_AGENT_REQUIRED_GPU=str(args.gpu_index),
               OPERATOR_AGENT_REQUIRED_GPU_UUID=args.gpu_uuid,
               OPERATOR_AGENT_REQUIRED_GPU_NAME=args.gpu_name)
    if args.qwen_cases:
        from operator_agent.app.hitl_tools import prepare
        env['OPERATOR_AGENT_QWEN_CASES'] = str(args.qwen_cases.resolve())
        env['OPERATOR_AGENT_WORKFLOW'] = 'host'
        env['OPERATOR_AGENT_EXPERIMENT_NO_PROFILE'] = '0' if args.counter_arm == 'on' else '1'
        workload = 'qwen3-rmsnorm-bf16-v1'
        if args.repair_session:
            previous = json.loads((args.repair_session/'dsh-evidence.json').read_bytes())
            workload = {'qwen3-rmsnorm-bf16-v1': 'qwen3-rmsnorm-bf16-v2',
                        'qwen3-rmsnorm-bf16-v2': 'qwen3-rmsnorm-bf16-v3'}[previous['workload']]
        if args.qwen_parent:
            workload = 'qwen3-rmsnorm-bf16-v3'
        declaration = dict(request=workload, operator='rmsnorm', precision='bf16',
                           hardware='h20', shapes=[[81920 if args.qwen_parent else 32768, 2048]],
                           dsl='triton', required_caps=['real_device'])
        with patch.dict(os.environ, env):
            budget = dict(max_verifications=5, wall_clock_s=2400, max_model_calls=20,
                          max_output_tokens_per_call=16384, total_output_token_reservations=327680)
            if args.qwen_parent:
                from benchmarks.experiments.v012.profile_rms import prepare_parent
                seed = prepare_parent(run, args, declaration, budget)
            else:
                prepare(declaration, run, host_budget=budget)
            if args.repair_session:
                from benchmarks.experiments.v012.repair import reproduce
                seed = reproduce(args.repair_session, run, args)
        problem = run/'contract.json'
        repo = Path(__file__).resolve().parents[2]
        prompt = f"""在 H20 从零开发 Qwen3 RMSNorm Triton 推理算子。任务已准备，先 operator_resume，
再 operator_context(phase="generate")。仅用 operator 工具，始终 run_dir={run}, backend="ssh"。
接口 kernel(X, weight)，连续 BF16 [M,N] 和 [N]，输出同设备同形 BF16。
末轴均方与归一化 FP32，eps=1e-6，归一化后先转 BF16 再乘 BF16 权重，无 bias。
只需简短推理，第一版用一个简单 Triton kernel，40 行以内，取完上下文立即调用 verify，避免耗尽单步额度。
真实形状 (1,2048),(1024,2048),(8,128),(16,128),(8192,128),(16384,128),(32768,2048)。
operator_verify 提交完整代码，candidate_origin="outer",host="{args.host}",work_dir="{args.work_dir}",
persistent=true,timeout=480,stop_after="L3"。L3 只测 (32768,2048)，独立进程另测所有形状。
失败按回执 context repair 修正。正确后 context optimize，自主设计一次单变量优化并登记 hypothesis、
expected_metric_change、change_description，带 experiment_id 验证。没有 profiler，按独立 L3 决策。
保留一次 verification_purpose="final" 用 code_file 原样提交账本推荐候选，最后 resume 核对封账。"""
        if args.repair_session:
            prompt = f"""修复已封存的 Qwen3 RMSNorm Triton 候选。首轮已在 H20 新增的真实失败样本上复现。
只用 operator 工具，run_dir={run}，backend="ssh"。先 resume，再 context(phase="repair",round=1)。
verify 用 host="{args.host}",work_dir="{args.work_dir}",persistent=true,timeout=480,stop_after="L3",
candidate_origin="outer"。只提交完整 Triton 实现，不调用 PyTorch 计算、不针对具体样本硬编码。
原始代码如下，保持接口，所有形状均须通过，目标与原生逐位一致。原生为 FP32 mean(x²)，
torch.rsqrt 加 eps=1e-6 的均方，归一化后先转 BF16 再乘 BF16 权重。
已观察到少数 BF16 舍入差异，重点排查倒平方根和多行 FP32 归约顺序。
如仍有误差，依据回执继续 repair。保留最后一次验证给通过的版本，verification_purpose="final"
用 code_file 原样终评，再 resume 核对封账。简短推理、及时调用工具。
{seed}"""
            if args.reduction_hint:
                prompt = prompt.removesuffix(seed) + """
第一步立即调用 operator_resume，下一步取 repair 上下文，再直接提交完整代码，无需讨论。
本次为带归约诊断的辅助修复。
已知原生在连续多行 N=2048 的 FP32 均方顺序是 128 个位置分别顺序累加 16 段平方，
再按连续四元组从左到右相加，最后 32 项做 warp 归约。建议单 warp、编译期固定 N，
可以用 tl.static_range 和 tl.split 处理四元组。N=128 用单 warp 正常归约。
倒平方根使用 tl.rsqrt。注意先分 128 路跨段顺序累加，最后四元组相加，不要颠倒顺序。
单行 2048 和宽度 128 若已通过可保留逻辑。不给手写代码，自行实现。
旧候选如下，读完立刻调用 resume：
""" + seed
        if args.qwen_parent:
            from .autonomous_prompt import prompt_context_first
            prompt = prompt_context_first(run, args.host, args.work_dir) + '''
本轮是 Qwen3 RMSNorm 硬件诊断实验，计时输入为两条 40960-token 的真实 BF16 激活。
请用硬件证据检验你自己提出的一个瓶颈假设。保留原有 FP32 归约和 BF16 语义。
简短推理，立即调用 resume。每轮只采用当前工具回执中的证据。
'''
        elif args.counter_arm == 'on':
            prompt = prompt.replace('没有 profiler，按独立 L3 决策。', '按独立 L3 决策。')
            prompt += """
通过 L2 后可用 operator_profile 采集当前真实输入的 NCU extended。
若做性能实验，先采父代，登记 metric_prediction，再验证子代。子代通过 L2 后，
终评前采同组 NCU 并用 operator_context 的 profile_compare 核对，性能只看独立 L3。
"""
    elif args.optimize_seed:
        from .autonomous_prompt import PROMPTS, prepare_seed
        if not args.declaration:
            parser.error('--declaration required with --optimize-seed')
        if args.counter_arm:
            env['OPERATOR_AGENT_EXPERIMENT_NO_PROFILE'] = '1' if args.counter_arm == 'off' else '0'
        problem = prepare_seed(run, args, env)
        prompt = PROMPTS[args.prompt_variant](run, args.host, args.work_dir)
        if args.counter_arm:
            from .autonomous_prompt import paired_prompt
            prompt = paired_prompt(run, args.host, args.work_dir, args.counter_arm)
        repo = Path(__file__).resolve().parents[2]
    else:
        problem = work / 'problem.py'
        shutil.copyfile(args.kernelbench / PROBLEM, problem)
        prompt = make_prompt(problem.read_text(), run, args.host, args.gpu_uuid)
        repo = args.kernelbench
    revision = subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip()
    # 工作区有未提交改动时，**跑的就是工作区**。证据里必须写出来：只记 HEAD 会让
    # 事后复现的人以为跑的是提交版，实际跑的是没提交的那份。
    if subprocess.run(['git', '-C', repo, 'status', '--porcelain'],
                      capture_output=True, text=True).stdout.strip():
        revision += '+working-tree'
    (work / 'prompt.txt').write_text(prompt)
    patch = harness.dsh_patch(python, args.plugin.resolve(), model=args.model, base_url=provider['baseURL'])
    for item in patch:
        if item.get('id') == 'llm-pi-ai':
            item['config'] = {'providers': {args.provider: provider}}
        elif item.get('id') == 'agent-default-model':
            item['config'] = {'provider': args.provider, 'model': args.model,
                              'reasoningEffort': args.reasoning_effort}
        for component in item.get('insert', []):
            if component['id'] == 'mcp-operator':
                component['config']['env'].update(
                    {key: val for key, val in env.items() if key.startswith(
                        'OPERATOR_AGENT_' if args.optimize_seed or args.qwen_cases else 'OPERATOR_AGENT_REQUIRED_GPU')})
    patch.append(dict(id='credentials', disabled=False,
                      config=dict(path=str(args.credential_store.resolve()), watch=False)))
    # Inline the public problem and submit code via MCP. The task requires
    # neither native filesystem browsing nor a general-purpose shell.
    patch.extend(dict(id=name, disabled=True) for name in ('tool-fs', 'tool-bash'))
    patch_path = work / 'patch.json'
    harness.dump(patch_path, patch)
    started = time.monotonic()
    stream = work / 'session-stdout.jsonl'
    with stream.open('w') as stdout, (work / 'session-stderr.log').open('w') as stderr:
        completed = subprocess.run(
            ['node', '--import', 'data:text/javascript,console.debug%3D%20console.error%3B',
             str(harness.DSH_ENTRY), '--profile', 'headless', '--patch', str(patch_path), '--json', prompt],
            cwd=root, env=env, stdout=stdout, stderr=stderr, timeout=1500)
    rows = harness.session_events(stream)
    operator_names = {row.get('tool') for row in rows if row.get('type') == 'tool_call'
                      and str(row.get('tool')).startswith('mcp__operator__')}
    calls = harness.tool_calls(rows, operator_names)
    harness.dump(work / 'tool-calls.json', calls)
    delivery = next((row['text'] for row in reversed(rows) if row.get('type') == 'text'), '')
    evidence = dict(kernelbench_revision=revision, problem_sha256=hashlib.sha256(problem.read_bytes()).hexdigest(),
                    host=args.host, gpu_uuid=args.gpu_uuid, provider=args.provider, model=args.model,
                    reasoning_effort=args.reasoning_effort, exit_code=completed.returncode,
                    wall_s=round(time.monotonic() - started, 2),
                    model_steps=sum(row.get('type') == 'status' and row.get('phase') == 'step_start'
                                    for row in rows), delivery=delivery)
    if args.qwen_cases:
        evidence['agent_revision'] = evidence.pop('kernelbench_revision')
        evidence['workload'] = workload
        evidence['counter_arm'] = args.counter_arm or 'off'
        if args.qwen_parent:
            evidence.update(prompt_variant='context_first', seed_hash=hashlib.sha256(seed.encode()).hexdigest())
        if args.repair_session:
            evidence['reduction_hint'] = args.reduction_hint
            evidence['seed_hash'] = hashlib.sha256(seed.encode()).hexdigest()
    if args.optimize_seed:
        evidence['counter_arm'] = args.counter_arm
        evidence['prompt_variant'] = 'paired' if args.counter_arm else args.prompt_variant
        evidence['agent_revision'] = evidence.pop('kernelbench_revision')
    try:
        if completed.returncode or not any(row.get('type') == 'final' for row in rows) or not delivery:
            raise ValueError('DSH session did not finish with a user-facing delivery')
        evidence['final'] = export_candidate(run, work, calls, kernelbench=bool(args.kernelbench))
        if args.optimize_seed or args.qwen_parent:
            evidence['optimization'] = optimization_summary(run, evidence['final'], args.qwen_cases)
    except (ValueError, KeyError, OSError) as error:
        evidence['error'] = str(error)
    harness.dump(work / 'dsh-evidence.json', evidence)
    print(json.dumps({k: v for k, v in evidence.items() if k != 'delivery'}, ensure_ascii=False))
    return int('error' in evidence)


if __name__ == '__main__':
    raise SystemExit(main())
