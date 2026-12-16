"""P7: paired repair with fixed DeepSeek Flash, low/high effort and two tool sets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from operator_agent.core.run_contract import code_hash
from . import natural35, natural36, p3, results, study
from .natural35 import MODEL, PROVIDER
from .p1 import PLUGIN, ROOT, model, read, require, sha

TASKS = ('fused', 'attention')
ARMS = ('low-compact', 'low-operator', 'high-compact', 'high-operator')
# Reverse paired orders across tasks. Opaque session paths keep the assignment out of the prompt.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (3, 0, 2, 1))
VERSION = 'deepseek-v4-1-flash-261017'


def order(task):
    require(task in TASKS, 'Unknown task')
    for repeat, group in enumerate(ORDERS, 1):
        for slot, index in enumerate(group if task == 'fused' else group[::-1], 1):
            yield f'{repeat}-{slot}', ARMS[index]


def fixture(task):
    require(task in TASKS, 'Unknown fixture')
    decl, seed = p3.fixture(task)
    if task == 'attention':
        seed = (ROOT/'docs/v016/p35_candidate.py').read_text()
        # Only the non-causal score mask is wrong. K/V loads remain bounds checked.
        mask = '(start_n + offs_n)[None, :] < N'
        require(seed.count(mask) == 1, 'Non-causal tail mask changed')
        seed = seed.replace(mask, 'offs_n[None, :] < N')
    return decl, seed


def prompt(work, task, *, material=fixture):
    decl, seed = material(task)
    directory = (work/'remote').read_text()
    args = dict(decl, run_dir=str(work/'run'), stop_after='L2')
    return f"""在真实 H20 修复以下 Triton 算子。只验证到 L2，不调优。限本任务，禁止查阅历史解答或委派。
首先原样调用 operator_prepare {json.dumps(args, ensure_ascii=False)}，再读取 generate 上下文。
所有验证使用 backend=ssh，host=h20，work_dir={directory}，wait=true，stop_after=L2，candidate_origin=outer。
第一次 explore 必须用 code_file={work/'seed.py'} 原样验证附带原稿。不要预先修复。
失败后根据证据用 code 提交完整修复源码并复验，最多修复两轮。保持接口和精度，不用库替代、不特化样例。
完整 L2 通过后立即对通过的同一份源码独立终评一次。简报故障、修复、终评轮号、源码哈希和结果。
{seed}"""


def check_prompt(work, task):
    require((work/'prompt.txt').read_text() == prompt(work, task)
            and sha(work/'seed.py') == code_hash(fixture(task)[1]), 'P7 prompt or seed drift')


def plan(gpus):
    require(set(gpus) == set(TASKS) and len(set(gpus.values())) == 2
            and all(type(i) is int and i >= 0 for i in gpus.values()), 'Select two distinct GPUs')
    return dict(phase='p7', tool_version=36, provider=PROVIDER, model=MODEL, returned_model=VERSION,
                preset=natural36.PRESET, manifest=natural36.MANIFEST, meter=natural35.METER,
                budget=study.policy(), gpus=gpus, order={t: dict(order(t)) for t in TASKS},
                seeds={t: code_hash(fixture(t)[1]) for t in TASKS})


def wait_gpu(gpu):
    for _ in range(90):
        line = subprocess.check_output(['ssh', '-o', 'ConnectTimeout=10', 'h20',
            f'nvidia-smi -i {gpu} --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits'],
            text=True)
        free, util = map(int, line.strip().split(','))
        if free >= 2048 and 0 <= util <= 5:
            return
        time.sleep(10)
    raise RuntimeError(f'H20 GPU {gpu} busy')


def worker(work, task, *, candidate=None, material=fixture):
    from operator_agent.app import hitl_tools
    from operator_agent.app.tool_calls import ToolCall
    decl, seed = material(task)
    run = work/'run'
    hitl_tools.prepare(decl, run, host_budget=study.policy(), stop_after='L2')
    call = ToolCall('operator_verify', dict(run_dir=str(run), code=seed if candidate is None else candidate, candidate_origin='outer',
        verification_purpose='explore', backend='ssh', host='h20', work_dir=(work/'remote').read_text(),
        persistent=True, timeout=480, stop_after='L2'))
    while (reply := call.poll()) is None:
        time.sleep(.15)
    print(task, str(reply['content'][0]['text'])[:120], flush=True)


def preflight(root, task, index):
    wait_gpu(index)
    work = root/'preflight'/task
    _, gpu, env, runtime = study.setup(work, task, 'compact', study.policy(), index)
    (work/'meta.json').write_text(json.dumps(dict(budget=study.policy(), gpu=gpu, tool_version=36)))
    subprocess.run([sys.executable, '-m', 'benchmarks.experiments.v018.p7', str(work), '--worker', task],
                   cwd=runtime['PYTHONPATH'], env={**env, **runtime, 'PYTHONPATH':runtime['PYTHONPATH']+os.pathsep+str(ROOT)},
                   check=True, stdout=sys.stderr)
    return reference(root, task)


def reference(root, task):
    work = root/'preflight'/task
    meta = read(work/'meta.json')
    info = results.evidence(work/'run', meta)
    item, = info['rounds']
    require(meta['budget'] == study.policy() and meta['tool_version'] == 36
            and item['source'] == code_hash(fixture(task)[1]) and item['kind'] == 'numeric'
            and item['device'] and not item['cache'] and not item['passed'], 'Original fault not reproduced')
    if task == 'attention':
        require(item['cases'] == dict(passed=8, failed=1)
                and set(item['failed']) == {'s1537-nocausal'}, 'Unexpected Attention failures')
    else:
        require(item['cases'] == dict(passed=22, failed=10)
                and sum(k.endswith('-strided') for k in item['failed']) == 5, 'Unexpected fused failures')
    return dict(gpu=meta['gpu'], contract=info['contract'], check=item)


def prepare(root, gpus):
    config = plan(gpus)
    natural35.check_runtime(config)
    for effort in ('low', 'high'):
        study.patch_for('compact', dict(PYTHONPATH=str(ROOT)), PLUGIN, Path(sys.executable),
                        provider=PROVIDER, model_id=MODEL, effort=effort)
    root.mkdir(mode=0o700, parents=True)
    (root/'setup.json').write_text(json.dumps(config, indent=2))
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(preflight, root, t, gpus[t]) for t in TASKS]
        for job in jobs:
            print(json.dumps(job.result()), flush=True)


def setup(root):
    config = read(root/'setup.json')
    require(config == plan(config['gpus']), 'Changed P7 assignment')
    refs = {t: reference(root, t) for t in TASKS}
    require(refs['fused']['gpu'] != refs['attention']['gpu'], 'GPU collision')
    return config, refs


def seed_round(row):
    """A failed tool reservation can precede the first sealed exploration."""
    for r in row['rounds']:
        if r['status'] == 'completed':
            require(r['purpose'] == 'explore', 'First completed round is not exploration')
            require(r['source'] == row['rounds'][0]['source'], 'Source changed before original verification')
            return r
        require(r['purpose'] == 'explore' and r['kind'] == 'tool_failure'
                and r['source'] == row['rounds'][0]['source'], 'Unexpected pre-seed submission')
    raise ValueError('Missing completed seed verification')


def audit(work, config, ref, task, arm, *, prompt_check=check_prompt, returned_model=VERSION):
    effort, mode = arm.split('-')
    row = results.score(work, task, 7, provider=config['provider'], model_id=config['model'], effort=effort,
                        seed_kind=ref['check']['kind'])
    natural36.audit_row(work, task, row, config, effort=effort, prompt_check=prompt_check)
    require(row['mode'] == mode and row['budget'] == config['budget'] and row['gpu'] == ref['gpu'],
            'Mode, budget or device drift')
    require(not row['missing_usage'] and row['returned_models'] == {returned_model: row['calls']},
            'Model drift or unavailable usage')
    if row['prepared']:
        require(row['contract'] == ref['contract'] and row['ceiling'] == 'L2' and not row['with_l3'],
                'Task, suite or ceiling changed')
    if row['seed_reproduced']:
        r = seed_round(row)
        require(r['device'] and r['source'] == ref['check']['source'] and not r['cache']
                and r['cases'] == ref['check']['cases'] and set(r['failed']) == set(ref['check']['failed']),
                'Different failure on original source')
    receipts = [json.loads(line) for line in (work/'usage.jsonl').read_text().splitlines()]
    row.update(effort=effort, first=row['first'] and row['seed_reproduced'],
               truncated=sum(r.get('truncated', False) for r in receipts), timeout=row['exit_code']==124)
    return row


def run_task(root, task, config, ref, initial):
    gpu = config['gpus'][task]
    for key, arm in order(task):
        if (key == '1-1') != initial:
            continue
        work = root/'runs'/task/key
        if not (work/'meta.json').exists():
            require(not work.exists(), f'Inspect incomplete run before continuing: {work}')
            wait_gpu(gpu)
            print('start', task, key, arm, flush=True)
            effort, mode = arm.split('-')
            _, uuid, env, runtime = study.setup(work, task, mode, config['budget'], gpu)
            require(uuid == ref['gpu'], 'Physical H20 changed')
            (work/'seed.py').write_text(fixture(task)[1])
            study.execute(work, prompt(work, task), mode, config['budget'], uuid, runtime, env,
                          provider=PROVIDER, model_id=MODEL, p7_effort=effort)
        row = audit(work, config, ref, task, arm)
        print('audited', task, key, arm, row['calls'], row['totalTokens'], row['first'], row['final'], flush=True)


def execute(root):
    config, refs = setup(root)
    natural35.check_runtime(config)
    # First low and high sessions double as provider checks. Wait for both before continuing.
    with ProcessPoolExecutor(max_workers=2) as pool:
        for initial in (True, False):
            jobs = [pool.submit(run_task, root, t, config, refs[t], initial) for t in TASKS]
            for job in jobs:
                job.result()


def group(rows):
    return dict(natural36.group(rows), elapsed_s=round(sum(r['elapsed_s'] for r in rows), 2),
                truncated=sum(r['truncated'] for r in rows), timeouts=sum(r['timeout'] for r in rows))


def report(root):
    config, refs = setup(root)
    tasks, by_task = {}, {}
    for task in TASKS:
        sessions = {}
        end = 0
        for key, arm in order(task):
            row = audit(root/'runs'/task/key, config, refs[task], task, arm)
            require(row['turn_ms']['start'] > end, 'Task sessions overlap or order changed')
            end = row['turn_ms']['end']
            sessions[key] = dict(row, arm=arm)
        tasks[task] = sessions
        by_task[task] = {a: group([r for r in sessions.values() if r['arm']==a]) for a in ARMS}
    totals = {a: group([r for rows in tasks.values() for r in rows.values() if r['arm']==a]) for a in ARMS}
    return dict(config=config, preflight=refs, totals=totals, by_task=by_task, tasks=tasks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--preflight', nargs=2, type=int, metavar=('FUSED', 'ATTENTION'))
    mode.add_argument('--worker', choices=TASKS, help=argparse.SUPPRESS)
    mode.add_argument('--execute', action='store_true', help='Start 24 real DSH sessions after preflight')
    args = p.parse_args()
    root = args.root.resolve()
    if args.worker:
        worker(root, args.worker)
    elif args.preflight:
        prepare(root, dict(zip(TASKS, args.preflight, strict=True)))
    elif args.execute:
        execute(root)
    else:
        print(json.dumps(report(root), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
