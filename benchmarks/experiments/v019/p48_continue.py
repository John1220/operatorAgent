"""Resume an already pinned pair only before the pending arm's first provider request."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.experiments.v018.p1 import read, require, sha
from operator_agent.core.run_contract import digest
from operator_agent.execute import host_task_budget as hb
from operator_agent.execute.backend_ownership import cleanup_state
from operator_agent.execute.remote_executor import SSHExecutor
from . import p3,p3_audit,p47_devices,p48


def loss(work,signature):
    """Only provably undispatched starts are eligible. Keep reservations charged."""
    run=work/'run'
    require(not any(p.exists() for p in [work/'events',work/'requests.jsonl',work/'usage.jsonl',
                work/'prompt.txt',work/'meta.json',run/hb.MODEL_STATE,work/'finished.json']),
            'Never replace a model session')
    windows=[read(p) for p in sorted(work.glob('window-*.json'))]
    checks=[cleanup_state(p,p.name) for p in sorted((run/'owned-worker').glob('*'))]
    require(all(s in ('quiescent','not_started') for s in checks),'Unsettled preflight')
    facts=dict(model_calls=0,tokens=0,reserved=0,preflight=[w['action'] for w in windows],cleanup=checks)
    if (run/hb.POLICY).exists():
        records=p3_audit.task_state(run)['records']
        require(len(records)<=1 and not list(run.glob('verify-*/result.json')),'Unsettled or executed seed')
        paths=list((run/'tool-calls').glob('*/result.json'))
        require(len(paths)==1,'Ambiguous dispatch')
        path=paths[0]
        body=json.loads(read(path)['content'][0]['text'])
        event=body['device_event']
        require(event['reason'] in ('gpu_busy','gpu_memory_low','gpu_probe_timeout','gpu_probe_error')
            and body['verification_reserved']==bool(records) and event['stage']==('launch' if records else 'admission')
            and cleanup_state(path.parent,path.parent.name)=='not_started'
            and not list(path.parent.glob('owned-session-ready-*')),'Not an unlaunched device rejection')
        if records:
            rec=records[0]
            require(rec['role']=='baseline' and rec['owner_invocation_id']==path.parent.name
                    and rec['source_hash']==sha(work/'seed.py') and not rec['full_l2_passed']
                    and not rec.get('performance'),'Unexpected work')
        facts.update(reason=event['reason'],stage=event['stage'],reserved=len(records),receipt=sha(path))
    elif windows:
        require(len(windows)==3 and all(w['action']=='refuse' for w in windows),'Unexpected preflight')
        facts.update(reason='preflight_refused',stage='preflight')
    else:
        require(signature in ('gpu_busy','gpu_memory_low','gpu_probe_timeout','gpu_probe_error')
                and not run.exists(),'Unexpected deployment interruption')
        facts.update(reason=signature,stage='before_preflight' if work.exists() else 'before_deployment')
    return facts


def archive(folder,name,log):
    work=folder/name
    error=next((line.split(': ')[-1] for line in reversed(log.read_text().splitlines())
                if 'shared_gpu.Unavailable:' in line),None)
    facts=loss(work,error)
    parent=folder.parent/'losses'
    parent.mkdir(exist_ok=True)
    target=parent/str(len(list(parent.iterdir()))+1)
    target.mkdir()
    if work.exists():
        work.rename(target/'work')
    tree=folder/('.runtime-'+name)
    if tree.exists():
        tree.rename(target/'runtime')
    p3.save(target/'loss.json',dict(name=name,**facts))
    print(folder.name,name,facts,flush=True)


def resume(root,task,n):
    cfg=p48.frozen(root)
    pair=root/f'{task}-{n}'
    folder=pair/task
    pin=read(folder/'pin.json')
    require(not (root/'quota-pause').exists(),'Provider pause')
    require(read(root/'continuation.json')['launcher']==sha(Path(__file__)),'Continuation drift')
    for other in root.glob('*-*'):
        if other==pair:
            continue
        peer=other/other.name.split('-')[0]
        require((peer/'pin.json').exists(),'Await pending allocations first')
        if read(peer/'pin.json')['index']==pin['index']:
            require((peer/'done.json').exists() or (other.name=='rmsnorm-4' and pair.name=='attention-4'
                    and not list((other/'recheck').glob('*'))),'Other pair owns this GPU')
    require(read(folder/'device.json')['gpu']==pin['gpu'],'Pin drift')
    first=next((f'{n}-{j}' for j in (1,2) if not (folder/f'{n}-{j}'/'finished.json').exists()),None)
    if not first:
        return
    saved=pair/'losses'
    if not saved.exists():
        archive(folder,first,pair/'worker.log')
    require(not (folder/first).exists(),'Inspect unfinished slot')
    for _ in range(3):
        require(not (root/'quota-pause').exists() and cfg==p48.frozen(root),'Paused or drifted')
        again=pair/'recheck'
        while True:
            test=again/str(len(list(again.glob('*')))+1)/task
            selected=p47_devices.select(test,SSHExecutor(host='h20'),exclude=[i for i in range(8) if i!=pin['index']])
            print(task,n,'fixed card check',selected,flush=True)
            if selected['index'] is not None:
                require(read(test/'pin.json')==pin,'Never change pin')
                break
            time.sleep(10)
        log=test/'worker.log'
        with log.open('x') as out:
            proc=subprocess.run([sys.executable,'-m',p48.__name__,str(root),'--pair',task,str(n)],
                                cwd=p48.ROOT,stdout=out,stderr=subprocess.STDOUT)
        if proc.returncode==0:
            require(read(folder/'done.json')==dict(plan=digest(cfg)),'Incomplete continuation')
            return
        name=next(f'{n}-{j}' for j in (1,2) if not (folder/f'{n}-{j}'/'finished.json').exists())
        archive(folder,name,log)
    raise RuntimeError('Repeated startup losses. Review the shared window.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('task',choices=p48.TASKS)
    parser.add_argument('n',type=int,choices=range(1,5))
    args=parser.parse_args()
    os.umask(0o077)
    resume(args.root.resolve(),args.task,args.n)
