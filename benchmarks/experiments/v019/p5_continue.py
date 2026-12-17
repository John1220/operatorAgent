"""P5. Continue only the same unstarted seed after a documented pre-reservation timeout."""
import argparse
import json
import os
from pathlib import Path
import time

from benchmarks.experiments.v014.audit import task_state
from benchmarks.experiments.v018 import minimax, study
from benchmarks.experiments.v018.p1 import read, require, sha
from operator_agent.core.run_contract import digest
from operator_agent.execute import host_task_budget as hb
from operator_agent.execute.backend_ownership import cleanup_state
from operator_agent.execute.search_policy import shared_gpu
from . import p3, p4, p5

TARGET=p4.DOCS/'p5-continuation.json'


def registration(root):
    folder=root/'interrupt'
    work=folder/'slot'
    run=work/'run'
    plan=read(p5.PLAN)
    pin=read(folder/'pin.json')
    require(plan==read(root/'plan.json')==p5.plan() and pin['index']==0 and read(work/'setup.json')['gpu']==pin['gpu']
            and not (work/'part1').exists() and not (run/hb.MODEL_STATE).exists()
            and not task_state(run)['records'] and sha(work/'seed.py')==plan['task']['seed'],
            'Never replace a reservation or model session')
    path,=(run/'tool-calls').glob('*/result.json')
    body=json.loads(read(path)['content'][0]['text'])
    require(body['verification_reserved'] is False and body['error']=='gpu_probe_timeout'
            and body['device_event']['stage']=='admission'
            and cleanup_state(path.parent,path.parent.name)=='not_started', 'Unexpected initial refusal')
    return dict(parent=digest(plan),launcher=sha(Path(__file__)),task='interrupt',index=pin['index'],
                first_refusal=sha(path),error=body['error'],before_reservation=True,
                rule='Original pin, task, preflight, deadlines and ledgers. Retry only uncharged admission. No model retries.')


def resume(root):
    info=registration(root)
    p3.save(TARGET,info)
    folder=root/'interrupt'
    p3.save(folder/'continuation.json',info)
    pin=read(folder/'pin.json')
    work=folder/'slot'
    run=work/'run'
    remote=(work/'remote').read_text()
    gpu=pin['gpu']
    os.environ.update(shared_gpu.Card(pin['index'],gpu).environment(),REMOTE_WORK_DIR=remote,
                      REMOTE_RUNNER_PATH=remote+'/run_kernel.py')
    boot=work/'continuation'
    boot.mkdir()
    env,runtime=study.environment(boot,Path(os.sys.executable),'operator',p5.BUDGET)
    os.environ.update(runtime)
    for _ in range(10):
        require(not task_state(run)['records'] and not (work/'part1').exists(), 'Already allocated')
        first=p3.verify(work,'explore',(work/'seed.py').read_text())
        if first.get('verification_reserved') is not False or first.get('error') not in (
                'gpu_probe_timeout','gpu_busy','gpu_memory_low','gpu_wait_budget'):
            break
        time.sleep(5)
    require(first.get('levels',{}).get('L2') and first['host_task']['search']['action']=='explore',
            'No qualified seed')
    used=0
    for i in (1,2):
        part=work/f'part{i}'
        prompt=p5.COMMON+(p5.CHECKPOINT if i==1 else '')
        session_env=dict(env,DSH_HOME=str(part/'profiles'),P1_CALLS=str(min(49,50-used)))
        session_runtime=dict(runtime,LAB_RESUME_RECEIPT=str(part/'resume.json'))
        print('interrupt start',i,flush=True)
        study.execute(part,prompt.format(run=run,remote=remote),'operator',p5.BUDGET,gpu,
            session_runtime,session_env,provider=minimax.PROVIDER,model_id=minimax.MODEL,p7_effort='low')
        used+=len((part/'requests.jsonl').read_text().splitlines())
        mark=p5.checkpoint(work,part)
        p3.save(part/'checkpoint.json',mark)
        print('interrupt part',i,mark,used,flush=True)
        if (mark['terminal'] or mark['distinct']!=5 or mark['reserved']!=6
                or mark['phase']!='awaiting_host' or used>=50 or not (run/hb.MODEL_STATE).exists()):
            break
    p3.save(work/'finished.json',dict(seconds=round(time.time()-task_state(run)['started_epoch'],3),calls=used))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--execute',action='store_true',required=True)
    os.umask(0o077)
    resume(p.parse_args().root.resolve())
