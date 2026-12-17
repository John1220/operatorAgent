"""Schedule only unallocated P4.4 pairs on less contended H20s. Keep the original runner."""
import argparse
import json
from pathlib import Path
import shutil

from benchmarks.experiments.v018.p1 import read, require, sha
from operator_agent.core.run_contract import digest
from . import p3, p4, p4_score, p44

TARGET = p4.DOCS/'p44-devices.json'
REMAINING = {'rmsnorm':(2,0),'attention':(3,4)}


def registration(root):
    plan = p44.frozen_plan(root)
    first = read(root/'deferral.json')
    selected = root.parent/first['deferred']
    require(p44.frozen_plan(selected)==plan, 'Wrong launch history')
    devices = [list(map(int,s.split(','))) for s in
               (root.parent/'p44-devices.csv').read_text().splitlines()[:32*8]]
    require([d[1] for d in devices]==list(range(8))*32, 'Missing availability samples')
    snapshot = {}
    for i in range(8):
        samples = [(free,util) for _,card,free,util in devices if card==i]
        snapshot[str(i)] = dict(low_utilization=sum(u<=5 for _,u in samples),
                                minimum_free_mib=min(f for f,_ in samples))
    done, new = {}, {}
    for task,(pair,index) in REMAINING.items():
        folder = (selected if task=='attention' else root)/task
        require(snapshot[str(index)]['low_utilization']>=30
                and snapshot[str(index)]['minimum_free_mib']>=8192, 'Insufficient H20 headroom')
        for name,arm in p4_score.sequence():
            work = folder/name
            if int(name[0])<pair:
                done[task+'/'+name] = dict(arm=arm,finished=sha(work/'finished.json'),
                                           usage=sha(work/'usage.jsonl'))
            else:
                require(not work.exists(), 'Already allocated slot')
                new[task+'/'+name] = dict(arm=arm,gpu_index=index)
    return dict(schema='operator-search-p44-devices-v1',plan=digest(plan),launcher=sha(Path(__file__)),
                reason='shared GPU interference',sample_count=32,samples=digest(devices),
                availability=snapshot, prior=done, pending=new,
                rule='Change device only before starting a whole pair. All earlier sessions retained.')


def stage(root):
    data = registration(root)
    dst = root.parent/'p44-03'
    dst.mkdir(mode=0o700)
    (dst/'pack').symlink_to(root/'pack', target_is_directory=True)
    shutil.copy2(root/'plan.json',dst/'plan.json')
    require(p44.frozen_plan(dst)==p44.frozen_plan(root), 'Runtime drift')
    p3.save(dst/'devices.json',data)
    p3.save(TARGET,data)
    print('Pinned',len(data['prior']),'previous sessions and',len(data['pending']),'remaining slots')


def validate(root):
    dst = root.parent/'p44-03'
    plan = p44.frozen_plan(dst)
    data = read(TARGET)
    require(data==read(dst/'devices.json')==registration(root)
            and digest(plan)==data['plan'], 'P4.4 device amendment drift')
    return dst,plan,data


def execute(root,task):
    dst,plan,data = validate(root)
    folder = dst/task
    folder.mkdir(mode=0o700,exist_ok=True)
    for name,arm in p4_score.sequence():
        route = data['pending'].get(task+'/'+name)
        if not route:
            continue
        work = folder/name
        if (work/'finished.json').exists():
            continue
        require(route['arm']==arm and not work.exists() and not (dst/'quota-pause').exists(),
                'Wrong arm, unsettled slot or quota pause')
        num = '1' if arm=='A' else '2'
        tree = dst/'pack/runtime'/num
        require(p3.tree_hash(tree)==plan['trees'][num], 'Frozen runtime drift')
        print('Start', task, name, arm, flush=True)
        p4.invoke(tree, work, '--slot', arm, '--gpu', str(route['gpu_index']))
        usage = [json.loads(line) for line in (work/'usage.jsonl').read_text().splitlines()]
        if any(u.get('status') in (401,403,429) for u in usage):
            (dst/'quota-pause').touch()
            raise RuntimeError('Provider rejected request. Keep this slot and pause.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--stage',action='store_true')
    action.add_argument('--execute',choices=REMAINING)
    args=parser.parse_args()
    if args.stage:
        stage(args.root.resolve())
    else:
        execute(args.root.resolve(),args.execute)
