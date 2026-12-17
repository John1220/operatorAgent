"""P4.6 shared H20 calibration. Only --execute starts a campaign. No model client."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.experiments.v018 import baseline, warm
from benchmarks.experiments.v018.p1 import ROOT, read, require, sha
from operator_agent.app import hitl_tools as ht
from operator_agent.core.run_contract import code_hash, digest
from operator_agent.execute import host_task_budget as hb, search_policy, shared_gpu
from operator_agent.execute.backend_ownership import cleanup_state
from operator_agent.execute.host_task_budget import HostTaskLimits
from . import p3, p4, p44, p45_devices

PLAN = p4.DOCS/'p46-plan.json'
AMENDMENT = p4.DOCS/'p46-preload.json'
TASKS = ('rmsnorm', 'attention')
ORDER = [list(TASKS[::step]) for step in (1,-1,-1,1)]


def plan():
    frozen = read(p44.TARGET)
    require(search_policy.VERSION == frozen['policy_version'] == 3 and ht.TOOL_VERSION == 38
            and all(sha(ROOT/p)==h for p,h in frozen['treatment'].items()), 'v3 drift')
    controls = {}
    for task in TASKS:
        decl, seed = p4.material(task)
        cfg = frozen['tasks'][task]
        require(cfg['declaration']==decl and cfg['fixture']['seed']==code_hash(seed),
                'P4.4 control drift')
        budget = dict(cfg['budget'], max_verifications=2)
        budget.pop('attention_experiments', None)  # no optimization trials in this two-receipt control
        HostTaskLimits.from_dict(budget)
        controls[task] = dict(fixture=cfg['fixture'], budget=budget)
    return dict(schema='operator-search-p46-plan-v1', parent=digest(frozen),
                strategy_version=3, tool_version=38, model_calls=0, tokens=0,
                order=ORDER, controls=controls, preflight_windows=1, preflight_samples=5,
                selection_timeout_s=120, wait_timeout_s=60, replace_failures=False,
                selection_samples=6, admission_samples=3, max_util_pct=5,
                minimum_free_mib={k:shared_gpu.minimum_mib(k) for k in TASKS},
                protocol='Same sealed source. One seed and one ledger-selected final. Search disabled.',
                selection='Alternate first choice. Exclude the first pin until both tasks finish.',
                acceptance=dict(min_comparable_per_task=3, max_abs_delta_pct=2.5,
                    selection_min_pct=75, start_min_pct=90, max_contamination_pct=10,
                    admission_max_median_s=15, max_false_gains=0),
                code={p:sha(ROOT/p) for p in (
                    'benchmarks/experiments/v019/p46.py', 'benchmarks/experiments/v019/p45_devices.py',
                    'benchmarks/experiments/v018/warm.py', 'benchmarks/experiments/v018/baseline.py',
                    'benchmarks/experiments/v019/p3.py', 'operator_agent/execute/shared_gpu.py',
                    'operator_agent/execute/remote_executor.py', 'operator_agent/app/hitl_tools.py',
                    'operator_agent/app/tool_calls.py')})


def worker(work):
    task = work.parent.name
    setup = read(work/'setup.json')
    decl, seed = p4.material(task)
    run = work/'run'
    run.mkdir()
    t = time.monotonic()
    w = baseline.preflight(run, seed, decl, (work/'remote').read_text(), setup['gpu'])
    p3.save(work/'window-0.json', w)
    p3.save(work/'preflight-cost.json', dict(seconds=round(time.monotonic()-t,3)))
    owner, = (run/'owned-worker').iterdir()
    state = cleanup_state(owner,owner.name)
    print(task,'preflight',w['action'],state,w['costs_ms'],flush=True)
    if w['action']!='start' or state!='quiescent':
        return
    prepared = ht.prepare(decl, run, host_budget=setup['budget'], seed_source=seed,
                          preflight_receipt=w, stop_after='L3')
    require(prepared['contract_hash']==setup['contract'], 'Prepared contract drift')
    budget = hb.HostTaskBudget(run,setup['contract'])
    require(shared_gpu.enabled(budget.snapshot(),'ssh'), 'P4.5 admission missing')
    for purpose, code in [('explore',seed),('final',None)]:
        start = time.monotonic()
        reply = p3.verify(work,purpose,code)
        p3.save(work/(purpose+'.json'), dict(invocation=reply.get('invocation_id'),
                seconds=round(time.monotonic()-start,3),error=reply.get('error')))
        print(task, purpose, reply.get('gpu_admission'), reply.get('device_event'),flush=True)
        if not budget.snapshot()['can_reserve_final'] or reply.get('error'):
            break


def deploy(work):
    task = work.parent.name
    cfg = read(work.parents[2]/'plan.json')['controls'][task]
    pin = read(work.parent/'pin.json')
    work.mkdir(mode=0o700)
    decl, seed = p4.material(task)
    (work/'seed.py').write_text(seed)
    if task=='rmsnorm':
        os.environ['LAB_LARGE_RMS'] = '1'
    _, uuid, tree = warm.deploy_warm(work, pin['index'], captured=task=='rmsnorm')
    require(pin['gpu']==uuid,'Pin changed after deployment')
    p3.save(work/'setup.json', dict(gpu=uuid, budget=cfg['budget'], tool_version=38,
                                   declaration=decl,contract=cfg['fixture']['contract']))
    env = dict(os.environ, OPERATOR_AGENT_INSTALLED_PY312='1', OPERATOR_AGENT_WORKFLOW='host',
               OPERATOR_AGENT_EXISTING_REMOTE_ONLY='1', REMOTE_SSH_HOST='h20',
               OPERATOR_AGENT_QWEN_CASES=str(ROOT/p4.CAPTURES),
               PYTHONPATH=str(tree)+os.pathsep+str(ROOT))
    subprocess.run([sys.executable,'-m',__spec__.name,str(work),'--worker'],
                   cwd=tree,env=env,check=True)


def amendment():
    original = read(PLAN)
    current = plan()
    key = 'benchmarks/experiments/v019/p46.py'
    require(original==dict(current,code={**current['code'],key:original['code'][key]}),
            'Only the preload launcher may change')
    return dict(original=digest(original), updated=digest(current), launcher=current['code'][key],
                waves=[2,3,4], preload='LAB_LARGE_RMS=1', replace_failures=False)


def execute(root, resume=False):
    frozen = plan()
    if resume:
        require(read(AMENDMENT)==amendment() and read(root/'plan.json')==read(PLAN)
                and sha(root/'first-launch.py')==read(PLAN)['code']['benchmarks/experiments/v019/p46.py']
                and all(read(root/'1'/t/'exit.json')['rc']==0 for t in TASKS)
                and not any((root/str(i)).exists() for i in (2,3,4)), 'Expected sealed first wave only')
        p3.save(root/'preload-plan.json',amendment())
    else:
        require(read(PLAN)==frozen,'Plan drift')
        root.mkdir(mode=0o700,parents=True)
        p3.save(root/'plan.json',frozen)
    for n, tasks in enumerate(ORDER,1):
        if resume and n==1:
            continue
        active, exclude = [], []
        for task in tasks:
            require(plan()==frozen,'Code changed')
            folder = root/str(n)/task
            t = time.monotonic()
            try:
                index = p45_devices.bind_pair(folder,exclude=exclude)
                error = None
            except shared_gpu.Unavailable as exc:
                index,error = None,exc.reason
            selection = dict(index=index,error=error,exclude=list(exclude),
                             seconds=round(time.monotonic()-t,3))
            p3.save(folder/'selection.json', selection)
            print(n,task,selection,flush=True)
            if index is None:
                continue
            exclude.append(index)
            with (folder/'worker.log').open('x') as out:
                proc = subprocess.Popen([sys.executable,'-m',__spec__.name,str(folder/'trial'),'--deploy'],
                                        stdout=out,stderr=subprocess.STDOUT,cwd=ROOT)
            active.append((folder,proc))
        for folder,proc in active:
            rc = proc.wait()
            p3.save(folder/'exit.json',dict(rc=rc))
            print(n, folder.name, 'exit',rc,flush=True)
        if any(p.returncode for _,p in active):
            print('Worker failure. Preserve slot and inspect before continuing.',flush=True)
            return
    p3.save(root/'complete.json',dict(plan=digest(frozen)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ('register','execute','resume','deploy','worker'):
        group.add_argument('--'+flag,action='store_true')
    args = parser.parse_args()
    path = args.path.resolve()
    if args.register:
        require(not path.exists(),'Use a new evidence root')
        p3.save(PLAN,plan())
    elif args.execute:
        execute(path)
    elif args.resume:
        execute(path,resume=True)
    elif args.deploy:
        deploy(path)
    else:
        worker(path)
