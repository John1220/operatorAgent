"""P3. Stage two pinned runtimes, then run the six slots serially. No model or GPU by default."""
import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

from benchmarks.experiments.v018 import minimax, p4, study, sweep
from benchmarks.experiments.v018.p1 import PLUGIN, ROOT, read, require, sha
from operator_agent.app import hitl_tools
from operator_agent.core.run_contract import code_hash, digest

CONTROL = '7c936fa009710a8efb88910e2e80fdcc095ea48e'
ORDER = ('ABC', 'CBA')
BUDGET = study.policy(calls=22, verifications=5, seconds=3600)
SEED = 'benchmarks/repro/matmul_strided_20261107/historical_fix.py'
RUNTIME = ('operator_agent', 'remote_scripts', 'integrations/dsh-operator',
           'benchmarks/__init__.py', 'benchmarks/experiments', 'benchmarks/kernelbench',
           'benchmarks/delivery', SEED, 'pyproject.toml')
HERE = Path(__file__).parent
PROMPT = """接续已冻结的 FP16 Triton MatMul 4096³ 优化任务。只在本任务里使用算子插件，不查历史答案，不委派。
先调用 operator_resume，run_dir={run}，backend=ssh。第 1 轮起点已在同一张 H20 上完成完整 L2 和 L3。
目标是保持 15 例正确性并尽量降低相对起点的内核时延，争取达到参考的 1.2 倍。不能改接口、精度、步长或尾块语义，不能用库替代。
最多三次探索，不批量调优。每次先在当前最佳轮次调用 operator_context(phase=optimize,verification_round=最佳轮次,backend=ssh)，填写 hypothesis、expected_metric_change、change_description，简述一个改动、预期和若不奏效的备选方向。结合实测决定下一步，退化回到最佳版。只在会影响决策时取证。
operator_verify 使用 run_dir={run}，backend=ssh，host=h20，work_dir={remote}，persistent=true，wait=true，timeout=480，stop_after=L3。新改动用 verification_purpose=explore，传完整 code 和刚登记的 experiment_id。遵守账本建议和预算。
务必保留一次独立终评和报告额度。最后调用 operator_verify，verification_purpose=final，省略 code、code_file 和 experiment_id，复验推荐版。简报改动依据、最终源码哈希、时延、相对起点降幅和相对参考倍速。"""


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def tree_hash(tree):
    return digest({str(f.relative_to(tree)): sha(f) for f in sorted(tree.rglob('*'))
                   if f.is_file() and '__pycache__' not in f.parts})


def plan():
    d, seed = p4.fixture('matmul')
    archived = read(ROOT/'docs/v019/p0-evidence.json')
    variants = [code_hash(sweep.variant(*config)) for config in sweep.CONFIGS[:3]]
    require(variants == archived['fixed_sources'][:3]
            and code_hash(seed) == archived['fixtures']['matmul']['seed'], 'Fixture changed')
    return dict(schema='operator-search-p3-v1', order=list(ORDER), control=CONTROL,
        versions=dict(A=37, B=38, C=38), declaration=d, seed=code_hash(seed),
        contract=archived['fixtures']['matmul']['contract'], configs=list(map(list, sweep.CONFIGS[:3])),
        variants=variants, policy=dict(mode='improve_seed'), budget=BUDGET,
        provider=minimax.PROVIDER, model=minimax.MODEL, effort='low', thinking_budget=2048,
        physical_call_limit=23, prompt=code_hash(PROMPT), meter=sha(minimax.METER),
        runner=sha(Path(__file__)), scoring=sha(HERE/'p3_score.py'),
        protocol=sha(ROOT/'docs/v019/acceptance.md'), cutoff=2.5)


def stage(root):
    data = plan()
    root.mkdir(parents=True, mode=0o700)
    control, current = [root/'runtime'/k for k in ('1','2')]
    archive = subprocess.check_output(['git','archive',CONTROL,'--',*RUNTIME], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(control, filter='data')
    shutil.copytree(control, current)
    tracked = subprocess.check_output(['git','ls-files','-z','--','operator_agent','remote_scripts',
                                       'integrations/dsh-operator'], cwd=ROOT).decode().split('\0')
    for item in filter(None, tracked + ['operator_agent/execute/search_identity.py',
                                        'operator_agent/execute/search_policy.py']):
        shutil.copy2(ROOT/item, current/item)
    data['runtimes'] = {}
    for num, tree in enumerate([control, current], 1):
        package = tree/HERE.relative_to(ROOT)
        package.mkdir(exist_ok=True)
        for name in ('__init__.py','p3.py'):
            shutil.copy2(HERE/name, package/name)
        plugin = tree/PLUGIN.relative_to(ROOT)
        manifest = read(plugin/'manifest.json')
        require(manifest['tool_version'] == 36+num and sha(tree/SEED) == data['seed']
                and sha(tree/minimax.METER.relative_to(ROOT)) == data['meter'], 'Staging drift')
        data['runtimes'][str(num)] = dict(tree=tree_hash(tree), manifest=sha(plugin/'manifest.json'),
                                          preset=sha(plugin/'operator-preset.mjs'))
        subprocess.run([sys.executable, '-m', __spec__.name, str(root), '--check', str(num)],
                       cwd=tree, env=dict(os.environ, PYTHONPATH=str(tree), OPERATOR_AGENT_INSTALLED_PY312='1'),
                       check=True)
    save(root/'plan.json', data)
    print('Frozen', digest(data), flush=True)


def check(num):
    from operator_agent.core.contract import freeze_from_task
    from operator_agent.app.mcp_server import build_manifest
    require(hitl_tools.TOOL_VERSION == 36+num and build_manifest() == read(PLUGIN/'manifest.json'),
            'Wrong Python/plugin pair')
    require(minimax.settings()['models'][0]['id'] == minimax.MODEL and study.model.harness.DSH_ENTRY.is_file(),
            'Missing provider or DSH')
    print('Runtime', num, hitl_tools.TOOL_VERSION,
          freeze_from_task(hitl_tools.build_task(p4.fixture('matmul')[0])).hash)


def verify(work, purpose, code=None):
    from operator_agent.app.tool_calls import ToolCall
    opts = dict(run_dir=str(work/'run'), verification_purpose=purpose, stop_after='L3',
                backend='ssh', host='h20', work_dir=(work/'remote').read_text(),
                persistent=True, timeout=480)
    if code is not None:
        opts.update(code=code, candidate_origin='outer')
    call = ToolCall('operator_verify', opts)
    while (reply := call.poll()) is None:
        time.sleep(.15)
    body = json.loads(reply['content'][0]['text'])
    print(purpose, body.get('levels'), body.get('validity'), body.get('error'), flush=True)
    return body


def worker(work, arm):
    from benchmarks.experiments.v018.baseline import preflight
    config = read(work/'setup.json')
    run = work/'run'
    run.mkdir()
    seed = (work/'seed.py').read_text()
    start = time.monotonic()
    for i in range(3):
        receipt = preflight(run, seed, config['declaration'], (work/'remote').read_text(), config['gpu'])
        save(work/f'window-{i}.json', receipt)
        print('Window', receipt['action'], receipt['costs_ms'], flush=True)
        if receipt['action'] == 'start':
            break
        time.sleep(10)
    else:
        raise ValueError('No qualified preflight')
    save(work/'preflight-cost.json', dict(seconds=round(time.monotonic()-start, 3)))
    kwargs = dict(search_policy=dict(mode='improve_seed')) if arm == 'B' else {}
    prepared = hitl_tools.prepare(config['declaration'], run, host_budget=BUDGET, seed_source=seed,
                                  preflight_receipt=receipt, stop_after='L3', **kwargs)
    require(prepared['contract_hash'] == config['contract'], 'Wrong contract')
    first = verify(work, 'explore', seed)
    require(first.get('levels', {}).get('L2') is True, 'No correct seed')
    if arm == 'C':
        for config in sweep.CONFIGS[:3]:
            verify(work, 'explore', sweep.variant(*config))
        verify(work, 'final')


def slot(work, arm, index):
    from benchmarks.experiments.v018.p7 import wait_gpu
    config = read(work.parent/'plan.json')
    require(hitl_tools.TOOL_VERSION == config['versions'][arm], 'Wrong runtime')
    wait_gpu(index)
    start = time.monotonic()
    remote, gpu, env, runtime = study.setup(work, 'matmul', 'operator', BUDGET, index)
    pin = work.parent/'pin.json'
    if not pin.exists():
        save(pin, dict(index=index, gpu=gpu))
    require(read(pin) == dict(index=index, gpu=gpu), 'GPU drift')
    d, seed = p4.fixture('matmul')
    require(d == config['declaration'] and code_hash(seed) == config['seed'], 'Fixture drift')
    (work/'seed.py').write_text(seed)
    save(work/'setup.json', dict(declaration=d, gpu=gpu, budget=BUDGET, contract=config['contract'],
                                 tool_version=hitl_tools.TOOL_VERSION))
    subprocess.run([sys.executable,'-m',__spec__.name,str(work),'--worker',arm],
                   cwd=ROOT, env={**env, **runtime}, check=True)
    if arm != 'C':
        text = PROMPT.format(run=work/'run', remote=remote)
        study.execute(work, text, 'operator', BUDGET, gpu, runtime, env, provider=minimax.PROVIDER,
                      model_id=minimax.MODEL, p7_effort='low')
    save(work/'finished.json', dict(seconds=round(time.monotonic()-start, 3)))


def sequence():
    for n, group in enumerate(ORDER, 1):
        for j, arm in enumerate(group, 1):
            yield f'{n}-{j}', arm


def execute(root, gpu):
    frozen = read(root/'plan.json')
    require(frozen == dict(plan(), runtimes=frozen['runtimes']) and gpu >= 0, 'Changed plan')
    for name, arm in sequence():
        work = root/name
        if (work/'finished.json').exists():
            continue
        require(not work.exists(), 'Unsettled prior slot, do not resample')
        num = '1' if arm == 'A' else '2'
        tree = root/'runtime'/num
        require(tree_hash(tree) == frozen['runtimes'][num]['tree'], 'Frozen runtime changed')
        print('Starting', name, arm, flush=True)
        subprocess.run([sys.executable, '-m', __spec__.name, str(work), '--slot', arm, '--gpu', str(gpu)],
                       env=dict(os.environ, PYTHONPATH=str(tree)), cwd=tree, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--stage', action='store_true')
    group.add_argument('--execute', action='store_true')
    group.add_argument('--slot', choices='ABC', help=argparse.SUPPRESS)
    group.add_argument('--worker', choices='ABC', help=argparse.SUPPRESS)
    group.add_argument('--check', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--gpu', type=int)
    args = parser.parse_args()
    folder = args.root.resolve()
    if args.stage:
        stage(folder)
    elif args.check:
        check(args.check)
    elif args.worker:
        worker(folder, args.worker)
    elif args.slot:
        slot(folder, args.slot, args.gpu)
    elif args.execute:
        execute(folder, args.gpu)
    else:
        print(json.dumps(plan(), ensure_ascii=False, indent=2))
