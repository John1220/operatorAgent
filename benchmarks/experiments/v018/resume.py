"""Optional supplemental recovery after a stopped performance session."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

from operator_agent.execute.host_task_budget import HostTaskBudget
from .p1 import ROOT, read, require
from .study import environment, execute


def resume(work):
    run = work/'run'
    config = read(work/'setup.json')
    mode = work.name
    directory = (work/'remote').read_text().strip()
    window = read(sorted(work.glob('window-*.json'))[-1])
    gpu = config['gpu']
    budget = config['budget']
    require(window['identity']['device']['uuid']==gpu, 'Unexpected GPU')
    snapshot = HostTaskBudget(run, read(run/'contract.json')['hash']).snapshot(readonly=True)
    require(not snapshot['terminal'] and not snapshot['expired'] and
            len(read(run/'host-model-budget.json')['records']) < budget['max_model_calls'],
            'Cannot resume exhausted task')
    continuous = (work/'01.py').exists()
    out = work/'part2' if continuous else work/'resume'
    out.mkdir(mode=0o700)
    (out/'prior.json').write_text(json.dumps(snapshot))
    for name in ('host-model-budget.json','host-task-policy.json','journal.jsonl','profiles.json','experiments','contexts'):
        src = run/name
        if src.is_dir():
            shutil.copytree(src, out/name)
        elif src.is_file():
            shutil.copyfile(src, out/name)
    os.environ.update(OPERATOR_AGENT_REQUIRED_GPU=str(window['identity']['device']['index']),
                      OPERATOR_AGENT_REQUIRED_GPU_UUID=gpu, OPERATOR_AGENT_REQUIRED_GPU_NAME='NVIDIA H20',
                      REMOTE_WORK_DIR=directory, REMOTE_RUNNER_PATH=directory+'/run_kernel.py')
    env, runtime = environment(out, Path(sys.executable), mode, budget)
    tree = work.parent/('.runtime-'+mode)
    runtime.update(PYTHONPATH=str(tree if tree.exists() else ROOT),
                   OPERATOR_AGENT_QWEN_CASES=str(ROOT/'debug/v012/repair-cases'))
    for key in ('KERNEL_DB','FAILURE_DB','OUTPUT_DIR','LOG_DIR'):
        k = 'OPERATOR_AGENT_'+key
        runtime[k] = str(work/Path(runtime[k]).name)
    if continuous:
        from .sweep import instruction
        hashes = {r['source_hash'] for r in snapshot['records'] if r['status']=='completed'}
        from .p1 import sha
        left = [p.name for p in sorted(work.glob('[01][0-9].py')) if sha(p) not in hashes]
        prompt = instruction(work, directory, 2)+(
            '\n继续。已明确授权完成全部十个。接下来按顺序提交 '+ '、'.join(left)+
            '，不因 final_recommended 提前结束，不再询问。全部完成后终评。')
    else:
        prompt = (work/'prompt.txt').read_text()
        prompt += ('\n上次回复中断。请简短思考，从原任务 resume，沿用已有 NCU，不再取详细原始报告。'
                   '起点如降级可先重测同一源码，注意剩余额度。')
    execute(out, prompt, mode, budget, gpu, runtime, env)
    if continuous:
        for name in ('host-model-budget.json','host-task-policy.json','journal.jsonl'):
            shutil.copyfile(run/name, out/name)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--execute', type=Path, required=True)
    resume(p.parse_args().execute.resolve())
