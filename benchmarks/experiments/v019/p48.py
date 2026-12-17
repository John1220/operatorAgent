"""P4.8. Reuse the P4.4 archives, adding the same shared-H20 admission to both arms."""
import argparse
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from benchmarks.experiments.v018.p1 import ROOT, read, require, sha
from operator_agent.core.run_contract import digest
from operator_agent.execute import shared_gpu as gpu
from operator_agent.execute.remote_executor import SSHExecutor
from . import p3, p4, p44, p47_devices

TARGET=p4.DOCS/'p48-plan.json'
TASKS=('rmsnorm','attention')
SCHED=('operator_agent/app/hitl_tools.py','operator_agent/app/tool_calls.py',
       'operator_agent/execute/shared_gpu.py','operator_agent/execute/remote_executor.py')


def controls():
    old=read(p44.TARGET)
    require(old['treatment']==p44.plan()['treatment'] and old['order']==['AB','BA','BA','AB']
            and old['provider']=='minimax-m-plan' and old['model']=='DeepSeek-Flash'
            and old['effort']=='low' and old['thinking_budget']==2048
            and [gpu.minimum_mib(t) for t in TASKS]==[12288,8192], 'Control drift')
    cfg=dict(old,schema='operator-search-p48-v1',parent=digest(old),launcher=sha(Path(__file__)),
             schedule={p:sha(ROOT/p) for p in SCHED},selector=sha(Path(p47_devices.__file__)),
             floors={t:gpu.minimum_mib(t) for t in TASKS},
             selection=dict(samples=6,util_max=5,timeout_s=120,admission_samples=3,
                wait_s=60,parallel='distinct GPUs, serial within pair',
                retry='queue before dispatch, never replace model sessions, log all waits and startup losses'),
             fallback_provider=False)
    for key in ('trees','pack','gpu_index'):
        cfg.pop(key)
    return cfg


def once(text, old, new):
    require(text.count(old)==1,'Ambiguous backport '+old[:50])
    return text.replace(old,new)


def backport(control,old,new):
    """Apply only the shared-device hunks. No v3 decisions or recovery in A."""
    a,b=old.splitlines(True),new.splitlines(True)
    for group in difflib.SequenceMatcher(None,a,b,autojunk=False).get_grouped_opcodes(1):
        before=''.join(a[group[0][1]:group[-1][2]])
        after=''.join(b[group[0][3]:group[-1][4]])
        if 'task_snapshot.get(\'search\')' in before:
            continue
        if before not in control and 'task_snapshot' in before:
            continue
        if 'task_snapshot' in after or 'search[' in before:
            continue
        control=once(control,before,after)
    return control


def stage(root, archive):
    cfg=controls()
    prior=read(p44.TARGET)
    require(not TARGET.exists() and read(archive/'plan.json')==prior,'Unexpected archive')
    root.mkdir(mode=0o700,parents=True)
    trees=root/'pack/runtime'
    for num in ('1','2'):
        original=archive/'pack/runtime'/num
        require(p3.tree_hash(original)==prior['trees'][num], 'Original tree drift')
        shutil.copytree(original,trees/num,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    for file in SCHED:
        ctrl=trees/'1'/file
        other=trees/'2'/file
        new=(ROOT/file).read_text()
        if file.endswith('shared_gpu.py'):
            # A needs the scheduling constants only.
            for name in ('search_policy','search_identity'):
                module=Path('operator_agent/execute')/(name+'.py')
                shutil.copy2(trees/'2'/module,trees/'1'/module)
            ctrl.write_text(new)
        else:
            text=backport(ctrl.read_text(),other.read_text(),new)
            if file.endswith('tool_calls.py'):
                start=new.index('                    task_snapshot = self.host_budget.snapshot()')
                end=new.index("                    if task_snapshot.get('search'):",start)
                text=once(text,"                    remaining = self.host_budget.snapshot()['remaining_s']\n",new[start:end])
            ctrl.write_text(text)
        other.write_text(new)
    cfg['trees']={}
    for num in ('1','2'):
        tree=trees/num
        entry=tree/'benchmarks/experiments/v019/p4.py'
        # Keep the P4 prompt, worker and model launcher. Check the full floor before deployment and preflight.
        source=once(entry.read_text(),'    p7.wait_gpu(index)', '''    from operator_agent.execute import shared_gpu as device
    from operator_agent.execute.remote_executor import SSHExecutor
    pinned = read(work.parent/'pin.json')
    card = device.Card(index,pinned['gpu'])
    def ready():
        return device.wait(SSHExecutor(host='h20'),card,device.minimum_mib(task),60)
    before = ready()''')
        source=once(source,"    invoke(tree, work,'--worker',arm,env=worker_env)",
                    "    save(work/'ready.json',dict(deploy=before,preflight=ready()))\n    invoke(tree, work,'--worker',arm,env=worker_env)")
        entry.write_text(source)
        cfg['trees'][num]=p3.tree_hash(tree)
    p3.save(root/'plan.json',cfg)
    for num in cfg['trees']:
        tree=trees/num
        p4.invoke(tree,root,'--check',num)
        subprocess.run([os.sys.executable,'-c',
            'from operator_agent.execute import shared_gpu as g; assert g.minimum_mib("rmsnorm")==12288'],
            cwd=tree,env=p4.local_env(tree),check=True)
    p3.save(TARGET,cfg)
    print('Registered',digest(cfg))


def frozen(root):
    plan=read(TARGET)
    require(plan==read(root/'plan.json')==dict(controls(),trees=plan['trees']), 'Plan drift')
    for num,value in plan['trees'].items():
        require(p3.tree_hash(root/'pack/runtime'/num)==value,'Tree drift')
    return plan


def run_pair(root,task,n):
    plan=frozen(root)
    folder=root/f'{task}-{n}'/task
    index=read(folder/'pin.json')['index']
    for j,arm in enumerate(plan['order'][n-1],1):
        if (root/'quota-pause').exists():
            return
        work=folder/f'{n}-{j}'
        if (work/'finished.json').exists():
            continue
        num='1' if arm=='A' else '2'
        tree=root/'pack/runtime'/num
        require(p3.tree_hash(tree)==plan['trees'][num] and not work.exists(),'Do not rerun an unsettled slot')
        print(task,n,j,arm,'start',flush=True)
        proc=p4.invoke(tree,work,'--slot',arm,'--gpu',str(index),check=False)
        require(proc.returncode==0,'Slot stopped, inspect receipts')
        receipts=(work/'usage.jsonl').read_text().splitlines()
        if any(json.loads(line).get('status') in (401,403,429) for line in receipts):
            (root/'quota-pause').touch()
            return
        print(task,n,j,arm,'settled',len(receipts),flush=True)
    p3.save(folder/'done.json',dict(plan=digest(plan)))


def execute(root):
    plan=frozen(root)
    pending=[(task,n) for start in (1,3) for task in TASKS for n in (start,start+1)
             if not (root/f'{task}-{n}'/task/'done.json').exists()]
    active={}
    failed=[]
    while pending or active:
        for key,(proc,index) in list(active.items()):
            if proc.poll() is not None:
                print(key,'exit',proc.returncode,flush=True)
                del active[key]
                if proc.returncode:
                    failed.append(key)
        if (root/'quota-pause').exists():
            pending.clear()
        if len(active)>=4 or not pending:
            if active:
                time.sleep(5)
            continue
        task,n=pending.pop(0)
        pair=root/f'{task}-{n}'
        pair.mkdir(mode=0o700,exist_ok=True)
        folder=pair/task
        if not (pair/'plan.json').exists():
            p3.save(pair/'plan.json',plan)
            (pair/'pack').symlink_to(root/'pack',target_is_directory=True)
        occupied=[index for _,index in active.values()]
        if folder.exists():
            index=read(folder/'pin.json')['index']
            if index in occupied:
                pending.append((task,n))
                time.sleep(5)
                continue
        else:
            info=p47_devices.select(folder,SSHExecutor(host='h20'),exclude=occupied)
            print(task,n,info,flush=True)
            index=info['index']
            if index is None:
                queue=pair/'queue'
                queue.mkdir(exist_ok=True)
                folder.rename(queue/str(len(list(queue.iterdir()))+1))
                pending.append((task,n))
                time.sleep(10)
                continue
        if (root/'quota-pause').exists():
            break
        with (pair/'worker.log').open('a') as out:
            proc=subprocess.Popen([os.sys.executable,'-m',__spec__.name,str(root),'--pair',task,str(n)],
                cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
        active[task,n]=(proc,index)
    for proc,_ in active.values():
        proc.wait()
    require(not failed and not (root/'quota-pause').exists(),'Review stopped pairs')
    require(all((root/f'{t}-{i}'/t/'done.json').exists() for t in TASKS for i in range(1,5)),'Incomplete')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--stage',type=Path)
    actions.add_argument('--execute',action='store_true')
    actions.add_argument('--pair',nargs=2)
    args=parser.parse_args()
    os.umask(0o077)
    root=args.root.resolve()
    if args.stage:
        stage(root,args.stage.resolve())
    elif args.execute:
        execute(root)
    else:
        run_pair(root,args.pair[0],int(args.pair[1]))
