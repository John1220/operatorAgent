"""P4.4 RMSNorm capacity correction. No change to the frozen runner, policy or prompt."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import subprocess
import time

from benchmarks.experiments.v018.p1 import read,require,sha
from operator_agent.core.run_contract import digest
from operator_agent.execute import host_task_budget as hb
from operator_agent.execute.backend_ownership import cleanup_state
from . import p3,p3_audit,p4,p4_score,p44,p44_devices

TARGET = p4.DOCS/'p44-capacity.json'
MIN_FREE = 12*1024
SAMPLES = 6


def correction(root):
    folder,plan,change = p44_devices.validate(root)
    work = folder/'rmsnorm/2-1'
    run = work/'run'
    rec, = p3_audit.task_state(run)['records']
    owner = rec['owner_invocation_id']
    result = run/'verify-1/result.json'
    payload = read(result)
    cases = payload['verdicts'][-1]['metrics']['correctness']['cases']
    failed, = [c for c in cases if c['verdict']=='failed']
    require(change['pending']['rmsnorm/2-1']==dict(arm='B',gpu_index=0)
            and rec['role']=='baseline' and not rec['full_l2_passed'] and not rec.get('performance')
            and rec['source_hash']==plan['tasks']['rmsnorm']['fixture']['seed']
            and cleanup_state(run/'tool-calls'/owner,owner)=='quiescent'
            and not any(p.exists() for p in [work/'requests.jsonl',work/'events',run/hb.MODEL_STATE])
            and payload['levels']==dict(L1=True,L2=False)
            and Counter(c['verdict'] for c in cases)==dict(passed=16,failed=1)
            and failed['case_id']=='qwen-81920x2048' and 'OutOfMemoryError' in failed['reason']
            and not (folder/'rmsnorm/2-2').exists(), 'Unverified RMSNorm startup loss')
    loss = dict(task='rmsnorm',name='2-1',arm='B',gpu_index=0,reason='seed_suite_out_of_memory',
                source_receipt=sha(result), model_calls=0,verification_reserved=1,
                preflight_s=read(work/'preflight-cost.json')['seconds'],
                verification_s=round(rec['finished_epoch']-rec['reserved_epoch'],3))
    return dict(schema='operator-search-p44-capacity-v1',plan=digest(plan),devices=digest(change),
        launcher=sha(Path(__file__)),loss=loss,task='rmsnorm',pairs=[2,3,4],
        samples=SAMPLES,minimum_free_mib=MIN_FREE,maximum_utilization=5,exclude=[4],
        rule='Highest minimum available memory over the idle observation window. Pin both arms before the first seed. Keep the failed allocation in the original denominator.')


def select(samples):
    require(len(samples)==SAMPLES and all([r[0] for r in scan]==list(range(8)) for scan in samples),
            'Missing H20 availability samples')
    pools=[]
    for i in range(8):
        if i==4:
            continue
        free = min(scan[i][1] for scan in samples)
        if free>=MIN_FREE and all(0<=scan[i][2]<=5 for scan in samples):
            pools.append((free,i))
    return max(pools)[1] if pools else None


def available():
    scans=[]
    while True:
        raw = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','h20',
            'nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits'],
            capture_output=True,text=True,timeout=30)
        if raw.returncode:
            scans.clear()
        else:
            scans.append([list(map(int,line.split(','))) for line in raw.stdout.splitlines()])
            scans = scans[-SAMPLES:]
            if len(scans)==SAMPLES and select(scans) is not None:
                return scans
        time.sleep(5)


def location(root, pair):
    return root.parent/f'p44-rms-{pair}'


def pin(root, pair, info):
    work = location(root,pair)
    if not work.exists():
        print('Waiting for idle H20, RMSNorm pair',pair,flush=True)
        scans = available()
        work.mkdir(mode=0o700)
        shutil.copy2(root/'plan.json',work/'plan.json')
        (work/'pack').symlink_to(root/'pack',target_is_directory=True)
        p3.save(work/'device.json',dict(capacity=digest(info),pair=pair,samples=scans,gpu_index=select(scans)))
    return validate(root,pair,info)


def validate(root,pair,info):
    work = location(root,pair)
    evidence = read(work/'device.json')
    require(evidence['capacity']==digest(info) and evidence['pair']==pair
            and evidence['gpu_index']==select(evidence['samples']) and evidence['gpu_index'] is not None
            and digest(p44.frozen_plan(work))==info['plan'], 'RMSNorm pair drift')
    return work,evidence


def execute(root):
    info = read(TARGET)
    require(info==correction(root), 'Capacity amendment drift')
    plan = p44.frozen_plan(root)
    for pair in info['pairs']:
        dst,device = pin(root,pair,info)
        folder = dst/'rmsnorm'
        folder.mkdir(mode=0o700,exist_ok=True)
        for name,arm in p4_score.sequence():
            if int(name[0])!=pair:
                continue
            work = folder/name
            if (work/'finished.json').exists():
                continue
            require(not work.exists() and not (root/'quota-pause').exists(),'Unsettled slot or quota pause')
            num = '1' if arm=='A' else '2'
            tree = dst/'pack/runtime'/num
            require(p3.tree_hash(tree)==plan['trees'][num], 'Frozen runtime drift')
            print('Start rmsnorm',name,arm,'H20',device['gpu_index'],flush=True)
            p4.invoke(tree,work,'--slot',arm,'--gpu',str(device['gpu_index']))
            if any(u.get('status') in (401,403,429) for u in p3_audit.lines(work/'usage.jsonl')):
                (root/'quota-pause').touch()
                raise RuntimeError('Provider rejected request. Keep slot and pause.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--stage',action='store_true')
    action.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if args.stage:
        p3.save(TARGET,correction(args.root.resolve()))
    else:
        execute(args.root.resolve())
