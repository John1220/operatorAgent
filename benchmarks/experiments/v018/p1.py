"""Paired native DSH sessions. Only --execute starts inference and H20 work."""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

from benchmarks.experiments.v014.audit import require, sha
from benchmarks.experiments.v017.campaign import MODEL, read
from benchmarks.kernelbench.run import ROOT, model, remote
from operator_agent.execute.remote_executor import SSHExecutor

HERE = Path(__file__).parent
PLUGIN = ROOT/'integrations/dsh-operator'
ARMS = ('generic', 'operator')
TASKS = ('softmax', 'matmul', 'attention')
CONTROL = 'softmax-fixed'
LIMIT = 16000
BUDGET = dict(wall_clock_s=1200, max_verifications=4, max_model_calls=12,
              max_output_tokens_per_call=LIMIT, total_output_token_reservations=12*LIMIT)


def inputs(task):
    if task == CONTROL:
        return inputs('softmax')[0], (HERE.parent/'v017/p31_softmax.py.txt').read_text()
    decl = dict(hardware='nvidia_gpu', dsl='triton', precision='fp16', operator=task)
    if task == 'softmax':
        return dict(decl, shapes=[[32, 4096]], request='fp16 32x4096 softmax over the last dimension'), ''
    if task == 'matmul':
        source = (ROOT/'docs/benchmark/mini5/failed8-1.py.txt').read_text()
        return dict(decl, shapes=[[8205, 5921, 2949]], precision='fp32',
                    request='fp32 matmul M=8205 N=5921 K=2949, IEEE, no TF32'), source
    require(task == 'attention', 'Unknown task')
    source = (ROOT/'docs/v016/p35_candidate.py').read_text()
    mask = 'offs_m[:, None] >= (start_n + offs_n)[None, :]'
    require(source.count(mask) == 1, 'Mask changed')
    return dict(decl, shapes=[[1, 16, 4096, 128]], attention_tail=True,
                request='fp16 FlashAttention prefill with causal and noncausal support'), source.replace(
                    mask, 'offs_m[:, None] >= offs_n[None, :]')


def prompt(work, directory, decl, source):
    run = work/'run'
    prepare = dict(decl, run_dir=str(run), host_budget=BUDGET)
    verify = dict(run_dir=str(run), backend='ssh', host='h20', work_dir=directory, wait=True,
                  persistent=True, timeout=480, stop_after='L2', candidate_origin='outer')
    first = ('首次 explore 必须用 code_file 原样验证 '+str(work/'seed.py')+'，下附该文件，禁止预先修复。'
             if source else '首次 explore 自行编写 Triton 源码，用 code 提交。')
    return f"""在 H20 上完成以下任务。只做正确性到 L2，不做 L3、调优或性能测量。简短思考，直接调用工具。
首先原样调用 operator_prepare {json.dumps(prepare)}
然后 operator_context 读取 generate（同一 run_dir，backend=ssh）。
每次 operator_verify 固定参数 {json.dumps(verify)}，另加 verification_purpose 和 code 或 code_file。
{first}
若数值或编译失败，依据本轮证据修复，用 code 提交完整源码再 explore，最多修复两轮。保持接口、精度、尾块和非连续输入支持，不用库替代、不特化样例。
完整 L2 一通过立即用 code_file 指向 {run}/verify-轮号/candidate.py（轮号换为通过的数字），verification_purpose=final，独立终评一次。不要改写源码。
结束时简述失败证据、改动、终评轮号、哈希和结果。禁止参考历史解答。
{source}"""


def deploy(work, gpu):
    directory, uuid = remote.setup('h20', work, gpu_index=gpu)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as archive:
        for src, dst in SSHExecutor(host='h20')._remote_files():
            archive.add(src, arcname=Path(dst).name)
    subprocess.run(['ssh', 'h20', f'cd {directory} && tar xzf -'], input=buf.getvalue(), check=True)
    return directory, uuid


def launch(work, task, arm, gpu):
    work.mkdir(mode=0o700, parents=True)
    decl, source = inputs(task)
    if source:
        (work/'seed.py').write_text(source)
    directory, uuid = deploy(work, gpu)
    text = prompt(work, directory, decl, source)
    (work/'prompt.txt').write_text(text)
    config = model.settings(argparse.Namespace(profile=Path.home()/'.dsh/profiles/desktop/cordis.patch.yml',
                            provider='scnet', model=MODEL, reasoning_effort='low', max_output=LIMIT))
    python = Path(sys.executable)
    host = model.harness
    env = host.environment(work, python)
    env.update(HOME=str(Path.home()), DSH_HOME=str(work/'profiles'), P1_MODEL=MODEL,
               P1_ARM=arm, P1_LIMIT=str(LIMIT), P1_CALLS=str(BUDGET['max_model_calls']+1))
    runtime = {k: v for k, v in os.environ.items() if k.startswith(('OPERATOR_AGENT_REQUIRED_GPU', 'REMOTE_WORK_DIR', 'REMOTE_RUNNER_PATH'))}
    runtime.update({k: v for k, v in env.items() if k.startswith('OPERATOR_AGENT_')})
    runtime.update(PYTHONPATH=str(ROOT), OPERATOR_AGENT_INSTALLED_PY312='1',
                   OPERATOR_AGENT_EXISTING_REMOTE_ONLY='1', OPERATOR_AGENT_WORKFLOW='host')
    patch = host.dsh_patch(python, PLUGIN, base_url=config['baseURL'], model=MODEL)
    for row in patch:
        if row.get('id') == 'llm-pi-ai':
            row['config'] = dict(providers=dict(scnet=config))
        if row.get('id') == 'agent-default-model':
            row['config'] = dict(provider='scnet', model=MODEL, reasoningEffort='low')
        for component in row.get('insert', []):
            c = component['config']
            c['args'].remove('-I')
            c['env'] = runtime
            if component['id'] == 'mcp-operator':
                c['cwd'] = str(ROOT)
    patch.extend(dict(id=t, disabled=True) for t in ('tool-fs', 'tool-bash'))
    patch.append(dict(id='credentials', disabled=False,
                      config=dict(path=str(Path.home()/'.dsh/.credentials.yaml'), watch=False)))
    if arm == 'operator':
        patch = read(PLUGIN/'examples/v018/headless.patch.json') + patch
    path = work/'patch.json'
    host.dump(path, patch)
    start = time.monotonic()
    try:
        with (work/'events').open('w') as out, (work/'stderr').open('w') as err:
            proc = subprocess.run(['node', '--require', str(HERE/'meter.cjs'), '--import',
                'data:text/javascript,console.debug%3D%20console.error%3B', str(host.DSH_ENTRY),
                '--profile', 'headless', '--patch', str(path), '--json', text], cwd=work, env=env,
                stdout=out, stderr=err, timeout=1350)
    finally:
        path.unlink(missing_ok=True)
    host.dump(work/'meta.json', dict(tool_version=read(PLUGIN/'manifest.json')['tool_version'], gpu=uuid, elapsed_s=round(time.monotonic()-start, 2),
                                    exit_code=proc.returncode, prompt=sha(work/'prompt.txt')))
    require((work/'requests.jsonl').exists(), 'No provider request, inspect stderr')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--execute', choices=TASKS + (CONTROL,))
    p.add_argument('--gpu', type=int, default=3)
    args = p.parse_args()
    root = args.root.resolve()
    if args.execute:
        task = args.execute
        for arm in ARMS[::-1] if task in ('matmul', CONTROL) else ARMS:
            print(task, arm, flush=True)
            launch(root/task/arm, task, arm, args.gpu)
    else:
        from .audit import report
        print(json.dumps(report(root), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
