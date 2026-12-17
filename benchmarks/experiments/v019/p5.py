"""P5. Register first. Only --run launches one assigned MatMul task on a shared H20."""
import argparse
import os
from pathlib import Path
import shutil
import time

from benchmarks.experiments.v014.audit import task_state
from benchmarks.experiments.v018 import baseline, minimax, study
from benchmarks.experiments.v018.p1 import PLUGIN, ROOT, read, require, sha
from operator_agent.app import hitl_tools
from operator_agent.core.run_contract import code_hash, digest, protocol_identity
from operator_agent.execute import host_task_budget as hb, search_policy
from operator_agent.execute.remote_executor import SSHExecutor
from operator_agent.execute.search_policy import shared_gpu as gpu
from . import p3, p4, p410, p47_devices

PLAN = p4.DOCS/'p5-plan.json'
TASKS = ('continuous','interrupt')
BUDGET = study.policy(calls=48, verifications=12, seconds=5400)
POLICY = dict(mode='coverage', count=10)
COMMON = """接续 FP16 Triton 4096³ MatMul 长程任务。只使用 Operator 工具和本任务的材料，不查历史答案，不委派。
先调用 operator_resume，run_dir={run}，backend=ssh。核对 search.distinct、gap、当前最佳、已有实测与剩余额度。第 1 轮是起点。
在冻结结构上自主选择并实测 10 个不同于起点、彼此不同的配置，目标是 15 例完整正确性和有效可比 L3，争取相对参考 1.2 倍。
保持算法、接口和精度。只改静态启动参数，每次相对当前最佳变一个方向，分块与 grid 一致。结合实测和 search 的方向约束选下一项。不得批量调优。无需 profiler。
先看 operator_context(phase=generate)。每次改动在当前最佳轮次调用 operator_context(phase=optimize, verification_round=最佳轮次, backend=ssh)，给出 hypothesis、expected_metric_change、change_description，简述预期和备选方向。
operator_verify 参数 run_dir={run}，backend=ssh，host=h20，work_dir={remote}，persistent=true，wait=true，timeout=480，stop_after=L3。探索传 verification_purpose=explore、完整 code 与刚登记的 experiment_id。
全程共 12 次验证含起点和独立终评。不要重测已验证配置。覆盖完成或账本要求 finalize 时调用 operator_verify，verification_purpose=final，省略 code、code_file、experiment_id，独立复验账本推荐版。报告实际覆盖、缺口、源码哈希、时延、相对起点降幅和相对参考倍速，不猜测。"""
CHECKPOINT = """
本会话是计划中断的前半程。当且仅当第 5 个不同新配置已完整通过并计入 search.distinct，立即停止调用工具，简报已落账并结束本会话，留给新进程继续。若在此之前账本已要求终评，按账本终评并报告缺口。"""


def plan():
    prior=read(p4.DOCS/'p4-plan.json')['tasks']['matmul']
    decl, seed=p4.material('matmul')
    rules=search_policy.freeze(POLICY,seed,hb.HostTaskLimits.from_dict(BUDGET),matmul=True)
    require(decl==prior['declaration'] and code_hash(seed)==prior['fixture']['seed']
            and rules['version']==3 and len(prior['fixture']['cases'])==15, 'MatMul drift')
    return dict(schema='operator-search-p5-v1', tasks=list(TASKS), policy=POLICY, policy_version=3,
        budget=BUDGET, physical_call_limit=50, task=prior['fixture'], declaration=decl,
        mode='operator', tool_version=38, provider=minimax.PROVIDER,model=minimax.MODEL,effort='low',
        thinking_budget=2048, meter=sha(minimax.METER), protocol=sha(p4.DOCS/'acceptance.md'),
        reliability=digest(read(p410.TARGET)),runtime=digest(protocol_identity()),
        plugin=digest({f.name:sha(f) for f in sorted(PLUGIN.glob('*.mjs'))}),
        launcher=sha(Path(__file__)), selector=sha(Path(p47_devices.__file__)),
        prompt=code_hash(COMMON), checkpoint_prompt=code_hash(COMMON+CHECKPOINT),
        checkpoint=5, resume='new process, fresh profile, same run and deadline, common prompt only',
        selection='independent shared H20 pins, distinct when concurrent, no replacement after binding',
        floor_mib=gpu.minimum_mib('matmul'), samples=gpu.PAIR_SAMPLES, max_util_pct=5,
        acceptance='both 10 distinct valid new configurations, independent V, no repeated credit or manual hints')


def checkpoint(work, part):
    run=work/'run'
    for name in ('journal.jsonl',hb.MODEL_STATE,hb.POLICY):
        if (run/name).is_file():
            shutil.copy2(run/name,part/name)
    state=task_state(run)
    projection=hb._selection(state['records'],hb._noise_band(run)['pct'],hb._noise_band(run),strict=True)
    distinct={r['search']['identity']['key'] for r,c in zip(state['records'],projection['candidates'],strict=True)
              if c['eligible'] and r['purpose']=='explore' and r['role']=='candidate'}
    return dict(distinct=len(distinct),best=projection['formal']['best_round'],reserved=len(state['records']),
                terminal=state['terminal'],phase=state['phase'])


def execute(root, task, exclude):
    frozen=read(PLAN)
    require(frozen==read(root/'plan.json')==plan(),'Changed plan')
    folder=root/task
    folder.mkdir(mode=0o700)
    ssh=SSHExecutor(host='h20')
    for n in range(1,13):
        window=folder/str(n)/'matmul'
        selection=p47_devices.select(window,ssh,exclude=exclude)
        print(task,n,selection,flush=True)
        if selection['index'] is not None:
            break
    else:
        raise ValueError('No qualified device before allocation')
    pin=read(window/'pin.json')
    p3.save(folder/'pin.json',pin)
    card=gpu.Card(pin['index'],pin['gpu'])
    work=folder/'slot'
    started=time.monotonic()
    ready=gpu.wait(ssh,card,frozen['floor_mib'],60)
    remote,uuid,env,runtime=study.setup(work,'matmul','operator',BUDGET,card.index)
    require(uuid==card.uuid,'GPU changed')
    decl,seed=p4.material('matmul')
    run=work/'run'
    run.mkdir()
    (work/'seed.py').write_text(seed)
    p3.save(work/'setup.json',dict(declaration=decl,gpu=uuid,budget=BUDGET,contract=frozen['task']['contract'],
                                   tool_version=hitl_tools.TOOL_VERSION))
    p3.save(work/'ready.json',dict(deploy=ready,preflight=gpu.wait(ssh,card,frozen['floor_mib'],60)))
    start=time.monotonic()
    for i in range(3):
        window=baseline.preflight(run,seed,decl,remote,uuid)
        p3.save(work/f'window-{i}.json',window)
        print(task,'preflight',window['action'],flush=True)
        if window['action']=='start':
            break
        time.sleep(10)
    else:
        raise ValueError('Preflight not qualified')
    p3.save(work/'preflight-cost.json',dict(seconds=round(time.monotonic()-start,3)))
    os.environ.update(runtime)
    prepared=hitl_tools.prepare(decl,run,host_budget=BUDGET,seed_source=seed,
        preflight_receipt=window,stop_after='L3',search_policy=POLICY)
    require(prepared['contract_hash']==frozen['task']['contract'],'Wrong seed contract')
    first=p3.verify(work,'explore',seed)
    require(first.get('levels',{}).get('L2') and first['host_task']['search']['action']=='explore',
            'No valid baseline. Do not issue a model call')
    used=0
    for i in range(1,3 if task=='interrupt' else 2):
        part=work/f'part{i}'
        prompt=COMMON+(CHECKPOINT if task=='interrupt' and i==1 else '')
        # No chat history, hints, key material or lease copied into the fresh profile.
        session_env=dict(env,DSH_HOME=str(part/'profiles'),P1_CALLS=str(min(49,50-used)))
        session_runtime=dict(runtime,LAB_RESUME_RECEIPT=str(part/'resume.json'))
        print(task,'start',i,flush=True)
        study.execute(part,prompt.format(run=run,remote=remote),'operator',BUDGET,uuid,
            session_runtime,session_env,provider=minimax.PROVIDER,model_id=minimax.MODEL,p7_effort='low')
        used+=len((part/'requests.jsonl').read_text().splitlines())
        mark=checkpoint(work,part)
        p3.save(part/'checkpoint.json',mark)
        print(task,'part',i,mark,used,flush=True)
        if (mark['terminal'] or mark['distinct']!=5 or mark['reserved']!=6
                or mark['phase']!='awaiting_host' or used>=50 or not (run/hb.MODEL_STATE).exists()):
            break
    p3.save(work/'finished.json',dict(seconds=round(time.monotonic()-started,3),calls=used))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true')
    group.add_argument('--run',choices=TASKS)
    p.add_argument('--exclude',type=int,nargs='*',default=[])
    args=p.parse_args()
    root=args.root.resolve()
    os.umask(0o077)
    p3.check(2)
    if args.register:
        frozen=plan()
        root.mkdir(mode=0o700,parents=True)
        p3.save(root/'plan.json',frozen)
        p3.save(PLAN,frozen)
        print(digest(frozen))
    else:
        execute(root,args.run,args.exclude)
