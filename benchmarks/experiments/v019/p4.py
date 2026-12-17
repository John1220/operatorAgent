"""Frozen P4. --stage is local, --execute runs one task's four one-shot pairs on H20."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from benchmarks.experiments.v018 import minimax, p4 as historical, p7, study
from benchmarks.experiments.v018.p1 import ROOT, read, require, sha
from operator_agent.app import hitl_tools
from operator_agent.core.contract import freeze_from_task
from operator_agent.core.run_contract import code_hash, digest
from . import p3
from .p3 import save

HERE = Path(__file__).parent
DOCS = ROOT/'docs/v019'
CAPTURES = Path('debug/v012/repair-cases')
SUBJECTS = {
    'matmul': ('FP16 Triton MatMul 4096³', '15', '1.2'),
    'attention': ('FP16 Triton FlashAttention Prefill 1×16×4096×128（支持 causal 和 non-causal）', '9', '1.0'),
    'rmsnorm': ('BF16 Triton Qwen3 RMSNorm 81920×2048（真实捕获）', '17', '1.0'),
}


def prompt(task):
    title, size, target = SUBJECTS[task]
    return p3.PROMPT.replace(SUBJECTS['matmul'][0], title).replace(
        '15 例', size+' 例').replace('1.2 倍', target+' 倍')


def material(task):
    from unittest.mock import patch
    with patch.dict(os.environ, LAB_LARGE_RMS='1'):
        return historical.fixture(task)


def plan():
    from . import archive, p4_score
    old = read(DOCS/'p3-plan.json')
    require(old == dict(p3.plan(), runtimes=old['runtimes']), 'P3 plan changed')
    tasks = {}
    for t in p4_score.TASKS:
        declaration, seed = material(t)
        fixture = read(DOCS/'p0-evidence.json')['fixtures']['rmsnorm-large' if t=='rmsnorm' else t]
        require(archive.freeze(t, True) == fixture and code_hash(seed) == fixture['seed']
                and len(fixture['cases']) == int(SUBJECTS[t][1]), 'P0 input or contract drift')
        tasks[t] = dict(declaration=declaration, fixture=fixture, prompt=code_hash(prompt(t)),
                        budget=dict(p3.BUDGET, **({'attention_experiments':True} if t=='attention' else {})))
    return dict(schema='operator-search-p4-v1', order=list(p4_score.ORDER), tasks=tasks,
                p3=digest(old), control=p3.CONTROL, versions={'A':37,'B':38},
                runtimes=old['runtimes'], policy=old['policy'], protocol=old['protocol'],
                meter=old['meter'], provider=minimax.PROVIDER, model=minimax.MODEL,
                effort='low', thinking_budget=2048, physical_call_limit=23,
                scoring=sha(HERE/'p4_score.py'), endpoints=old['scoring'], runner=sha(Path(__file__)),
                search=sha(ROOT/'operator_agent/execute/search_policy.py'), cutoff=2.5)


def local_env(tree):
    return dict(os.environ, PYTHONPATH=str(tree), OPERATOR_AGENT_INSTALLED_PY312='1',
                OPERATOR_AGENT_QWEN_CASES=str(tree/CAPTURES), LAB_LARGE_RMS='1')


def invoke(tree, path, *args, env=None, check=True):
    return subprocess.run([sys.executable,'-m',__spec__.name,str(path),*args], cwd=tree,
                          env=env or local_env(tree), check=check)


def stage(root):
    data = plan()
    root.mkdir(parents=True, mode=0o700)
    p3.stage(root/'pack')
    base = read(root/'pack/plan.json')
    require(digest(base) == data['p3'], 'Working runtime is not the sealed P3 release')
    data['trees'] = {}
    for num in ('1','2'):
        tree = root/'pack/runtime'/num
        for src in (Path(__file__).relative_to(ROOT),Path('docs/v016/p35_candidate.py'),
                    Path('docs/v012/repair/evidence.json')):
            (tree/src).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT/src, tree/src)
        (tree/CAPTURES).parent.mkdir(parents=True)
        (tree/CAPTURES).symlink_to(ROOT/CAPTURES, target_is_directory=True)
        data['trees'][num] = p3.tree_hash(tree)
    save(root/'plan.json', data)
    for num in data['trees']:
        invoke(root/'pack/runtime'/num,root,'--check',num)
    print('P4 frozen', digest(data), flush=True)


def check(root, num):
    data = read(root/'plan.json')
    p3.check(int(num))
    for task, cfg in data['tasks'].items():
        decl, seed = material(task)
        c = freeze_from_task(hitl_tools.build_task(decl))
        fixture = cfg['fixture']
        require(decl == cfg['declaration'] and code_hash(seed) == fixture['seed']
                and c.hash == fixture['contract'] and c.correctness_suite.digest() == fixture['suite']
                and code_hash(prompt(task)) == cfg['prompt'], 'Staged contract drift')
        print(task, len(c.correctness_suite.cases), c.hash, flush=True)


def worker(work, arm):
    from benchmarks.experiments.v018.baseline import preflight
    setup = read(work/'setup.json')
    seed = (work/'seed.py').read_text()
    run = work/'run'
    run.mkdir()
    started = time.monotonic()
    for n in range(3):
        window = preflight(run, seed, setup['declaration'], (work/'remote').read_text(), setup['gpu'])
        save(work/f'window-{n}.json', window)
        print('Preflight', window['action'], window['costs_ms'], flush=True)
        if window['action'] == 'start':
            break
        time.sleep(10)
    else:
        raise ValueError('No qualified preflight')
    save(work/'preflight-cost.json', dict(seconds=round(time.monotonic()-started,3)))
    kwargs = dict(search_policy=dict(mode='improve_seed')) if arm=='B' else {}
    prepared = hitl_tools.prepare(setup['declaration'], run, host_budget=setup['budget'],
        seed_source=seed, preflight_receipt=window, stop_after='L3', **kwargs)
    require(prepared['contract_hash'] == setup['contract'], 'Wrong contract')
    first = p3.verify(work, 'explore', seed)
    require(first.get('levels',{}).get('L2') is True, 'No correct seed')


def slot(work, arm, index):
    task = work.parent.name
    config = read(work.parent.parent/'plan.json')
    cfg = config['tasks'][task]
    require(hitl_tools.TOOL_VERSION == config['versions'][arm], 'Wrong runtime')
    p7.wait_gpu(index)
    start = time.monotonic()
    remote, gpu, env, runtime = study.setup(work, task, 'operator', cfg['budget'], index)
    pin = work.parent/'pin.json'
    if not pin.exists():
        save(pin, dict(index=index, gpu=gpu))
    require(read(pin) == dict(index=index,gpu=gpu), 'GPU drift')
    if task=='rmsnorm':
        runtime['OPERATOR_AGENT_QWEN_CASES'] = str(ROOT/CAPTURES)
    decl, seed = material(task)
    require(decl == cfg['declaration'] and code_hash(seed)==cfg['fixture']['seed'], 'Fixture drift')
    (work/'seed.py').write_text(seed)
    save(work/'setup.json', dict(declaration=decl, gpu=gpu, budget=cfg['budget'],
        contract=cfg['fixture']['contract'], tool_version=hitl_tools.TOOL_VERSION))
    tree = Path(runtime['PYTHONPATH'])
    worker_env = dict(env)
    worker_env.update(runtime)
    worker_env['PYTHONPATH'] += os.pathsep+str(ROOT)
    invoke(tree, work,'--worker',arm,env=worker_env)
    text = prompt(task).format(run=work/'run',remote=remote)
    study.execute(work, text, 'operator', cfg['budget'], gpu, runtime, env, provider=minimax.PROVIDER,
                  model_id=minimax.MODEL, p7_effort='low')
    save(work/'finished.json',dict(seconds=round(time.monotonic()-start,3)))


def execute(root, task, index):
    from .p4_score import sequence
    frozen = read(root/'plan.json')
    require(frozen == read(DOCS/'p4-plan.json') == dict(plan(),trees=frozen['trees']) and index >= 0,
            'Changed plan')
    folder = root/task
    folder.mkdir(mode=0o700, exist_ok=True)
    for name, arm in sequence():
        work = folder/name
        if (work/'finished.json').exists():
            continue
        require(not work.exists(), 'Unsettled prior slot, do not resample')
        num = '1' if arm=='A' else '2'
        tree = root/'pack/runtime'/num
        require(p3.tree_hash(tree) == frozen['trees'][num], 'Frozen runtime changed')
        print('Start',task,name,arm,flush=True)
        invoke(tree,work,'--slot',arm,'--gpu',str(index))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--stage',action='store_true')
    actions.add_argument('--execute',choices=SUBJECTS)
    actions.add_argument('--slot',choices='AB',help=argparse.SUPPRESS)
    actions.add_argument('--check',choices=['1','2'],help=argparse.SUPPRESS)
    actions.add_argument('--worker',choices='AB',help=argparse.SUPPRESS)
    parser.add_argument('--gpu',type=int)
    args = parser.parse_args()
    path = args.root.resolve()
    if args.stage:
        stage(path)
    elif args.check:
        check(path,args.check)
    elif args.worker:
        worker(path,args.worker)
    elif args.slot:
        slot(path,args.slot,args.gpu)
    else:
        execute(path,args.execute,args.gpu)
