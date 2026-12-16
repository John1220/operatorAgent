"""v0.18 native DSH trials. New immutable workspaces for each arm and repeat."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.experiments.v014.audit import require, sha
from benchmarks.experiments.v018.p1 import HERE, LIMIT, MODEL, PLUGIN, ROOT, deploy, inputs, model, read

TASKS = ('softmax', 'matmul', 'fused', 'attention')
MODES = ('standard', 'compact', 'operator')
GPU = dict(softmax=0, matmul=5, fused=6, attention=3)


def policy(calls=12, verifications=4, seconds=1800, **extra):
    return dict(max_model_calls=calls, max_output_tokens_per_call=LIMIT,
                total_output_token_reservations=calls*LIMIT, max_verifications=verifications,
                wall_clock_s=seconds, **extra)


def p2_input(name):
    task = {
        'softmax': '用 Triton 从零实现 FP16 行 Softmax，输入 32×4096，沿末轴归一化。',
        'matmul': '用 Triton 从零实现不规则 FP32 矩乘，M=8205、N=5921、K=2949，IEEE 精度，禁用 TF32。',
        'fused': '修好附带的 Triton 融合残差加法与 LayerNorm（fused_layernorm_residual），'
                 'FP16 输入和输出，形状 32×6144。先在原稿上复现错误。',
        'attention': '用 Triton 从零实现 FP16 FlashAttention 前向预填充，形状 [1,16,4096,128]，'
                     '支持 causal 和 non-causal 两种模式。'
    }[name]
    seed = (ROOT/'benchmarks/repro/fused_ln_tail_20261118/candidate.py').read_text() if name == 'fused' else ''
    return task, seed


def environment(work, python, mode, budget):
    env = model.harness.environment(work, python)
    env.update(DSH_HOME=str(work/'profiles'), P1_MODEL=MODEL, P1_ARM=mode,
               P1_LIMIT=str(LIMIT), P1_CALLS=str(budget['max_model_calls']+1))
    keys = ('OPERATOR_AGENT_REQUIRED_GPU', 'OPERATOR_AGENT_REQUIRED_GPU_NAME',
            'OPERATOR_AGENT_REQUIRED_GPU_UUID', 'REMOTE_WORK_DIR', 'REMOTE_RUNNER_PATH')
    runtime = {k: os.environ[k] for k in keys}
    runtime.update({k: v for k, v in env.items() if k.startswith('OPERATOR_AGENT_')})
    runtime.update(PYTHONPATH=str(ROOT), HOME=str(Path.home()), OPERATOR_AGENT_INSTALLED_PY312='1',
                   OPERATOR_AGENT_EXISTING_REMOTE_ONLY='1', OPERATOR_AGENT_WORKFLOW='host',
                   REMOTE_SSH_HOST='h20', LAB_POLICY=json.dumps(budget))
    return env, runtime


def patch_for(mode, runtime, plugin, python, *, provider='scnet', model_id=MODEL, effort='low'):
    require(effort == 'low' or (effort == 'high' and provider == 'tokens-anywhere-deepseek'),
            'Unexpected effort or provider')
    if provider == 'minimax-m-plan':
        from . import minimax
        require(model_id == minimax.MODEL and effort == 'low', 'Unexpected MiniMax assignment')
        conf = minimax.settings()
    else:
        conf = model.settings(argparse.Namespace(profile=Path.home()/'.dsh/profiles/desktop/cordis.patch.yml',
                              provider=provider, model=model_id, reasoning_effort=effort, max_output=LIMIT))
    if provider == 'tokens-anywhere-deepseek':
        from urllib.parse import urlparse
        require(urlparse(conf['baseURL']).hostname == 'tokens-anywhere.cn'
                and conf['baseURL'].startswith('https://') and conf.get('apiKeyEnv')
                and not conf.get('apiKey'), 'Use the registered Tokens Anywhere provider')
        conf['reasoning'] = effort
        conf['models'][0].setdefault('compat', {})['supportsReasoningEffort'] = True
    patch = model.harness.dsh_patch(python, plugin, base_url=conf['baseURL'], model=model_id)
    if mode == 'standard':
        common = {'session-title-llm', 'llm-retry', 'otel', 'session-telemetry-otel'}
        patch = [r for r in patch if not r.get('disabled') or r['id'] in common]
    else:
        patch.extend(dict(id=t, disabled=True) for t in ('tool-fs', 'tool-bash'))
    for row in patch:
        if row.get('id') == 'llm-pi-ai':
            row['config'] = dict(providers={provider: conf})
        if row.get('id') == 'agent-default-model':
            row['config'] = dict(provider=provider, model=model_id, reasoningEffort=effort)
        for component in row.get('insert', []):
            c = component['config']
            c['args'].remove('-I')
            c['env'] = runtime
            if component['id'] == 'mcp-operator':
                c.update(cwd=runtime['PYTHONPATH'].split(os.pathsep)[0],
                         args=[str(HERE/('guarded_transport.py' if runtime.get('LAB_COVERAGE') else 'transport.py'))], toolCallTimeoutMs=1600000)
    patch.append(dict(id='credentials', disabled=False,
                      config=dict(path=str(Path.home()/'.dsh/.credentials.yaml'), watch=False)))
    if mode == 'operator':
        patch = read(PLUGIN/'examples/v018/headless.patch.json') + patch
    return patch


def execute(work, prompt, mode, budget, gpu, runtime, env, plugin=PLUGIN, session=None,
            *, provider='scnet', model_id=MODEL, p7_effort=None):
    work.mkdir(parents=True, exist_ok=True)
    (work/'prompt.txt').write_text(prompt)
    path = work/'patch.json'
    host = model.harness
    env = dict(env, P1_MODEL=model_id, P1_PROVIDER=provider)
    env.pop('P7_EFFORT', None)
    meter = HERE/'meter.cjs'
    if provider == 'minimax-m-plan':
        from . import minimax
        require(p7_effort == 'low' and model_id == minimax.MODEL, 'Bad MiniMax assignment')
        meter = minimax.METER
        env['P7_EFFORT'] = p7_effort
    elif p7_effort is not None:
        require(provider == 'tokens-anywhere-deepseek' and p7_effort in ('low', 'high'), 'Bad P7 assignment')
        env['P7_EFFORT'] = p7_effort
    host.dump(path, patch_for(mode, runtime, plugin, Path(sys.executable),
                              provider=provider, model_id=model_id, effort=p7_effort or 'low'))
    start = time.monotonic()
    try:
        with (work/'events').open('x') as out, (work/'stderr').open('x') as err:
            try:
                code = subprocess.run(['node', '--require', str(meter), '--import',
                    'data:text/javascript,console.debug%3D%20console.error%3B', str(host.DSH_ENTRY),
                    '--profile', 'headless', '--patch', str(path), '--json',
                    *(['--session-id', session] if session else []), prompt],
                    cwd=work, env=env, stdout=out, stderr=err, timeout=budget['wall_clock_s']+240).returncode
            except subprocess.TimeoutExpired:
                code = 124
    finally:
        path.unlink(missing_ok=True)
    host.dump(work/'meta.json', dict(tool_version=read(PLUGIN/'manifest.json')['tool_version'], gpu=gpu, mode=mode, elapsed_s=round(time.monotonic()-start, 2),
              exit_code=code, prompt=sha(work/'prompt.txt'), budget=budget, preset=sha(plugin/'operator-preset.mjs')))
    print(work, code, flush=True)
    require((work/'requests.jsonl').exists(), 'No model dispatch, inspect stderr')


def setup(work, name, mode, budget, gpu_index):
    work.mkdir(mode=0o700, parents=True)
    if name in ('attention', 'rmsnorm'):
        from .warm import deploy_warm
        directory, gpu, tree = deploy_warm(work, gpu_index, captured=name == 'rmsnorm')
    else:
        directory, gpu = deploy(work, gpu_index)
        tree = ROOT
    env, runtime = environment(work, Path(sys.executable), mode, budget)
    runtime['PYTHONPATH'] = str(tree)
    return directory, gpu, env, runtime


def target(work, directory):
    return (f'使用真实 H20（SSH 主机 h20，远程工作区 {directory}），任务目录 {work/"run"}。'
            '使用算子插件验证，只在本任务内工作，不查阅历史答案，不委派。')


def trial(work, name, mode, gpu_index, *, provider='scnet', model_id=MODEL):
    budget = policy()
    directory, gpu, env, runtime = setup(work, name, mode, budget, gpu_index)
    task, seed = p2_input(name)
    text = (task+target(work, directory)+'只做正确性到 L2，不做性能测量。请交付经过独立终评的源码和结果。')
    if seed:
        (work/'seed.py').write_text(seed)
        text += f'原稿位于 {work/"seed.py"}，内容如下。\n'+seed
    execute(work, text, mode, budget, gpu, runtime, env, provider=provider, model_id=model_id)


def sequence(name):
    i = TASKS.index(name) % len(MODES)
    order = MODES[i:]+MODES[:i]
    for index, modes in enumerate((order, order[::-1]), 1):
        for mode in modes:
            yield f'{index}-{mode}', mode


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--execute', required=True, choices=TASKS)
    args = p.parse_args()
    for key, mode in sequence(args.execute):
        work = args.root.resolve()/args.execute/key
        if (work/'meta.json').exists():
            continue
        print('start', work, flush=True)
        trial(work, args.execute, mode, GPU[args.execute])
