"""Requeue both RMSNorm model slots together after a failed pre-model allocation."""
import argparse
import os
from pathlib import Path
import time

from benchmarks.experiments.v018.p1 import read,require,sha
from operator_agent.core.run_contract import digest
from operator_agent.execute.remote_executor import SSHExecutor
from . import p3,p4,p47_devices,p48,p48_continue

TARGET=p4.DOCS/'p48-requeue.json'


def registration(root):
    plan=p48.frozen(root)
    first=root/'rmsnorm-4/rmsnorm'
    occupied=root/'attention-4/attention'
    pin=read(first/'pin.json')
    facts=p48_continue.loss(first/'4-1',None)
    require(pin==read(occupied/'pin.json') and facts['reserved']==1 and facts['stage']=='launch'
            and facts['reason']=='gpu_busy' and not (first/'4-2').exists(),'Not an unstarted pair')
    return dict(parent=digest(plan),launcher=sha(Path(__file__)),task='rmsnorm',pair=4,
                exclude=[pin['index']],initial=dict(name='4-1',task='rmsnorm',arm='A',**facts),
                rule='Preserve first allocation. Requeue the entire unstarted model pair on one new pin. No model repeats.')


def execute(root):
    doc=registration(root)
    p3.save(TARGET,doc)
    # Seal the allocation in place. The original continuation refuses existing, unsettled slots.
    prior=root/'rmsnorm-4/losses'
    prior.mkdir()
    p3.save(prior/'suspended.json',doc)
    base=root/'supplement'
    base.mkdir(mode=0o700)
    (base/'pack').symlink_to(root/'pack',target_is_directory=True)
    plan=p48.frozen(root)
    p3.save(base/'plan.json',plan)
    pair=base/'rmsnorm-4'
    pair.mkdir()
    p3.save(pair/'plan.json',plan)
    (pair/'pack').symlink_to(root/'pack',target_is_directory=True)
    folder=pair/'rmsnorm'
    while True:
        require(not (root/'quota-pause').exists(),'Provider quota pause')
        info=p47_devices.select(folder,SSHExecutor(host='h20'),exclude=doc['exclude'])
        print(info,flush=True)
        if info['index'] is not None:
            break
        queue=pair/'queue'
        queue.mkdir(exist_ok=True)
        folder.rename(queue/str(len(list(queue.iterdir()))+1))
        time.sleep(10)
    require(registration(root)==doc and not (root/'quota-pause').exists(),'Requeue changed')
    p48.run_pair(base,'rmsnorm',4)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--execute',action='store_true',required=True)
    args=parser.parse_args()
    os.umask(0o077)
    execute(args.root.resolve())
