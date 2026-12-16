"""P7.1. Same Operator preset, with or without the automatic repair evidence hook."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from operator_agent.core.run_contract import code_hash
from . import minimax, natural35, natural36, p7, results, study
from .p1 import PLUGIN, ROOT, inputs, read, require, sha

VERSION = p7.VERSION
TASKS = ('softmax', 'fused', 'attention')
ARMS = ('manual', 'auto')
VARIANTS = ('both', 'layout_only', 'tail_only', 'correct')
SIZES = dict(softmax=12, fused=32, attention=9)


def series(phase):
    if phase == 'p7.1':
        return sys.modules[__name__]
    if phase == 'p7.4':
        from . import p74
        return p74
    if phase == 'p7.3':
        from . import p73
        return p73
    require(phase == 'p7.2', 'Unknown paired experiment')
    from . import p72
    return p72


def order(task, phase='p7.1'):
    offset = series(phase).TASKS.index(task)
    for i in range(4):
        arms = ARMS if (i + offset) % 2 == 0 else ARMS[::-1]
        for j, arm in enumerate(arms, 1):
            yield f'{i+1}-{j}', arm


def change(text, old, new):
    require(text.count(old) == 1, 'Unexpected input for mutation: '+old)
    return text.replace(old, new)


def fixture(task, variant='both'):
    require(variant in VARIANTS and task in TASKS, 'Unknown P7.1 fixture')
    layout = variant in ('layout_only', 'both')
    tail = variant in ('tail_only', 'both')
    if task == 'softmax':
        decl = inputs(task)[0]
        seed = inputs('softmax-fixed')[1]
        seed = change(seed, 'max(128, triton.next_power_of_2(cols))', 'max(32, triton.next_power_of_2(cols))')
        if layout:
            seed = change(seed, 'step = X.stride(1)', 'step = 1')
        if tail:
            seed = change(seed, 'other=-float("inf")', 'other=0.0')
    elif task == 'fused':
        decl, seed = p7.fixture(task)
        if not layout:
            seed = change(seed, 'r_stride, x_stride, o_stride,', 'r_stride, x_stride, o_stride, rs, xs,')
            seed = change(seed, 'row * r_stride + idx,', 'row * r_stride + idx * rs,')
            seed = change(seed, 'row * x_stride + idx,', 'row * x_stride + idx * xs,')
            seed = change(seed, 'out.stride(-2),', 'out.stride(-2), R.stride(-1), X.stride(-1),')
        if not tail:
            seed = change(seed, 'd = s - mean', 'd = tl.where(mask, s - mean, 0.0)')
    else:
        decl, seed = p7.fixture(task)
        if not tail:
            seed = (ROOT/'docs/v016/p35_candidate.py').read_text()
        if layout:
            seed = change(seed, 'Q.stride(3),', '1,')
    return decl, seed


def preset(arm):
    require(arm in ARMS, 'Unknown evidence assignment')
    source = PLUGIN/'operator-preset.mjs'
    # Keep both roles neutral about whether the upcoming receipt will include evidence.
    text = change(source.read_text(), ' The preset can fetch repair evidence automatically.', '')
    if arm == 'manual':
        hook = 'if (action === "repair") {'
        text = change(text, hook, 'if (action === "repair") return decision;\n    '+hook)
    return text


def plan(gpus, phase='p7.1', *, before_switch=False):
    spec = series(phase)
    require(set(gpus) == set(spec.TASKS) and len(set(gpus.values())) == len(spec.TASKS)
            and all(type(i) is int and i >= 0 for i in gpus.values()), 'Use three distinct GPUs')
    # Historical reports retain their exact neutral-arm digests. Dispatch
    # additionally checks the installed preset and both staged copies.
    current = phase == 'p7.4'
    require(not current or not before_switch, 'P7.4 has one provider')
    arms = (dict(spec.PRESETS) if current else dict(
        manual='70736faa25c1d32d014b0a693cdfd00c8354fd76798ffec3c989f6657f690bf3',
        auto='f4a453ed9b95745f83c7d519b6f3f6cdf35d1265f212fa20fed06bc7f4be1993'))
    config = dict(phase=phase, tool_version=36, provider=p7.PROVIDER, model=p7.MODEL, effort='low',
                returned_model=spec.VERSION, preset=spec.PRESET if current else natural36.PRESET, manifest=natural36.MANIFEST,
                meter=natural35.METER, budget=study.policy(), gpus=gpus,
                presets=arms,
                order={t: dict(order(t, phase)) for t in spec.TASKS},
                seeds={t: {v: code_hash(spec.fixture(t,v)[1]) for v in spec.VARIANTS} for t in spec.TASKS})
    if phase in ('p7.3', 'p7.4') and not before_switch:
        config.update(provider=minimax.PROVIDER, model=minimax.MODEL, returned_model=minimax.MODEL,
                      thinking_budget=2048, minimax_meter=sha(minimax.METER))
    return config


def check_prompt(work, task, phase='p7.1'):
    fixture = series(phase).fixture
    require((work/'prompt.txt').read_text() == p7.prompt(work, task, material=fixture)
            and sha(work/'seed.py') == code_hash(fixture(task)[1]), 'Changed prompt or seed')


def prepare(root, gpus, phase='p7.1'):
    spec = series(phase)
    config = plan(gpus, phase)
    natural35.check_runtime(config)
    study.patch_for('operator', dict(PYTHONPATH=str(ROOT)), PLUGIN, Path(sys.executable),
                    provider=config['provider'], model_id=config['model'])
    root.mkdir(mode=0o700, parents=True)
    (root/'setup.json').write_text(json.dumps(config, indent=2))
    for arm in ARMS:
        path = root/'plugins'/arm
        shutil.copytree(PLUGIN, path, ignore=shutil.ignore_patterns('*.tgz', 'test'))
        (path/'operator-preset.mjs').write_text(preset(arm))
    check_plugins(root, config)
    with ProcessPoolExecutor(max_workers=len(spec.TASKS)) as pool:
        jobs = [pool.submit(preflight, root, t, gpus[t], phase) for t in spec.TASKS]
        for job in jobs:
            job.result()


def preflight(root, task, gpu, phase='p7.1'):
    spec = series(phase)
    for variant in spec.VARIANTS:
        p7.wait_gpu(gpu)
        work = root/'preflight'/task/variant
        _, uuid, env, runtime = study.setup(work, task, 'operator', study.policy(), gpu)
        (work/'meta.json').write_text(json.dumps(dict(budget=study.policy(), gpu=uuid, tool_version=36)))
        subprocess.run([sys.executable, '-m', 'benchmarks.experiments.v018.' + phase.replace('.', ''), str(work), '--worker', task, variant],
                       cwd=runtime['PYTHONPATH'], env={**env, **runtime, 'PYTHONPATH':runtime['PYTHONPATH']+os.pathsep+str(ROOT)},
                       check=True, stdout=sys.stderr)
        info = results.evidence(work/'run', read(work/'meta.json'))
        print(task, variant, info['rounds'][0]['kind'], info['rounds'][0].get('cases'), flush=True)
    reference(root, task, phase)


def validate_controls(task, checks, phase='p7.1'):
    spec = series(phase)
    if phase in ('p7.3', 'p7.4'):
        return spec.validate_controls(task, checks)
    require(set(checks) == set(spec.VARIANTS), 'Unexpected controls')
    size = spec.SIZES[task]
    require(len({v['suite'] for v in checks.values()}) == 1, 'Suite changed across controls')
    for variant in spec.VARIANTS:
        r = checks[variant]
        require(r['source'] == code_hash(spec.fixture(task, variant)[1]) and r['device'] and not r['cache']
                and r['suite'] and r['levels']['L1'] and r['purpose'] == 'explore'
                and r['cases'].get('passed', 0)+len(r['failed']) == size, 'Missing measured case')
        if variant == 'correct':
            require(r['passed'] and not r['failed'], 'Correct control failed')
        else:
            require(r['kind'] == 'numeric' and not r['passed'] and r['failed'], 'Fault not reproduced')
    both, layout, tail = (set(checks[v]['failed']) for v in spec.VARIANTS[:3])
    require(layout - tail and tail - layout and both == layout | tail,
            'Two independent defects not demonstrated')
    if phase == 'p7.2':
        spec.check_failures(task, layout, tail)
        return
    require(all('strided' in k for k in layout), 'Layout control broke contiguous cases')
    if task == 'attention':
        require(tail == {'s1537-nocausal'} and layout == {'s4096-causal-strided'}, 'Wrong attention faults')


def reference(root, task, phase='p7.1'):
    spec = series(phase)
    checks, ids = {}, set()
    for variant in spec.VARIANTS:
        work = root/'preflight'/task/variant
        meta = read(work/'meta.json')
        require(meta['budget'] == study.policy() and meta['tool_version'] == 36, 'Preflight drift')
        info = results.evidence(work/'run', meta)
        if phase in ('p7.2', 'p7.3', 'p7.4'):
            spec.audit_receipts(work, task, info['rounds'])
        checks[variant], = info['rounds']
        ids.add((meta['gpu'], info['contract']))
    (gpu, contract), = ids
    validate_controls(task, checks, phase)
    return dict(gpu=gpu, contract=contract, check=checks.pop('both'), controls=checks)


def setup(root):
    config = read(root/'setup.json')
    phase = config['phase']
    spec = series(phase)
    switched = (root/'transition.json').exists()
    require(config == plan(config['gpus'], phase, before_switch=switched), 'Experiment plan drift')
    if switched:
        config['transition'] = read(root/'transition.json')
        require(phase=='p7.3' and config['transition']==minimax.transition(), 'Provider transition drift')
    refs = {t: reference(root, t, phase) for t in spec.TASKS}
    require(len({r['gpu'] for r in refs.values()}) == len(spec.TASKS), 'GPU collision')
    return config, refs


def check_plugins(root, config):
    # Auditing a completed campaign must use its staged preset. Reconstruct
    # the original from the neutral arm and check the single manual edit.
    copies = [root/'plugins'/arm for arm in ARMS]
    for arm, path in zip(ARMS, copies, strict=True):
        require(sha(path/'operator-preset.mjs') == config['presets'][arm]
                and sha(path/'manifest.json') == config['manifest'], 'Plugin drift')
    manual, auto = [(path/'operator-preset.mjs').read_text() for path in copies]
    original = change(auto, 'Follow the verification receipt.',
                      'Follow the verification receipt. The preset can fetch repair evidence automatically.')
    require(code_hash(original) == config['preset']
            and change(manual, 'if (action === "repair") return decision;\n    ', '') == auto,
            'Unmatched evidence presets')
    def tree(path):
        return {str(f.relative_to(path)): sha(f) for f in path.rglob('*')
                if f.is_file() and f.name != 'operator-preset.mjs'}
    require(tree(copies[0]) == tree(copies[1]), 'Plugin copies differ beyond preset')


def repair_steps(row):
    # A request includes the previous tool result. Split immediately after original verification.
    steps = row['steps']
    attempts = [i for i, s in enumerate(steps)
                if any(t in ('verify', 'verify/explore') for t in s['tools'])]
    if not row['seed_reproduced'] or not attempts:
        return dict(first_manual_read=None, first_auto_notice=None, after_seed_tokens=None)
    if 'seed_step' in row:
        require(type(row['seed_step']) is int and row['seed_step']-1 in attempts, 'Missing original verification step')
        attempts = attempts[attempts.index(row['seed_step']-1):]
    start = attempts[0]+1
    end = attempts[1] if len(attempts)>1 else len(steps)
    manual = any('context/repair' in r['tools'] for r in steps[start:end])
    return dict(first_manual_read=manual, first_auto_notice=row['injected'] == start+1,
                after_seed_tokens=sum(s['totalTokens'] for s in steps[start:]))


def audit(work, config, ref, task, arm):
    assignment = minimax.assignment(config, work.name)
    dispatch = dict(config, preset=config['presets'][arm], provider=assignment['provider'], model=assignment['model'])
    row = p7.audit(work, dispatch, ref, task, 'low-operator',
                   returned_model=assignment['returned_model'],
                   prompt_check=lambda path, t: check_prompt(path, t, config['phase']))
    require(row['tools']==15 and row['effort']=='low' and row['mode']=='operator', 'Unexpected model setup')
    automatic = sum(i['automatic'] for i in row['repair_facts'])
    if arm == 'manual':
        require(not row['injected'] and not automatic and not row['notices'].get('operator/repair'),
                'Automatic evidence leaked into manual arm')
    if row['seed_reproduced']:
        require(p7.seed_round(row)['suite'] == ref['check']['suite'], 'Wrong seed suite')
    if config['phase'] in ('p7.2', 'p7.3', 'p7.4'):
        series(config['phase']).audit_receipts(work, task, row['rounds'])
    if config['phase'] in ('p7.3', 'p7.4'):
        spec = series(config['phase'])
        row.update(provider=assignment['provider'], model=assignment['model'], **spec.tool_observations(work))
        spec.check_session(task, row, ref)
    row.update(arm=arm, **repair_steps(row))
    return row


def run_task(root, task, config, ref):
    fixture = series(config['phase']).fixture
    gpu = config['gpus'][task]
    end = 0
    for key, arm in order(task, config['phase']):
        work = root/'runs'/task/key
        if not (work/'meta.json').exists():
            require(not work.exists(), f'Inspect incomplete session at {work}')
            p7.wait_gpu(gpu)
            if (root/'paused').exists():
                return
            print('start', task, key, arm, flush=True)
            _, uuid, env, runtime = study.setup(work, task, 'operator', config['budget'], gpu)
            require(uuid == ref['gpu'], 'GPU drift')
            (work/'seed.py').write_text(fixture(task)[1])
            assignment = minimax.assignment(config, key)
            study.execute(work, p7.prompt(work, task, material=fixture), 'operator', config['budget'],
                          uuid, runtime, env, plugin=root/'plugins'/arm,
                          provider=assignment['provider'], model_id=assignment['model'], p7_effort='low')
        row = audit(work, config, ref, task, arm)
        require(row['turn_ms']['start'] > end, 'Paired sessions must not overlap')
        end = row['turn_ms']['end']
        print('audited', task, key, arm, row['calls'], row['totalTokens'], row['first'], row['final'],
              row['first_auto_notice'], row['first_manual_read'], flush=True)


def execute(root):
    config, refs = setup(root)
    spec = series(config['phase'])
    natural35.check_runtime(config)
    check_plugins(root, config)
    require(not (root/'paused').exists(), 'Inspect dispatch failure before resuming')
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(max_workers=len(spec.TASKS)) as pool:
        jobs = [pool.submit(run_task, root, t, config, refs[t]) for t in spec.TASKS]
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception:
                (root/'paused').touch()
                raise


def group(rows):
    return dict(p7.group(rows),
                first_manual_reads=sum(r['first_manual_read'] is True for r in rows),
                first_auto_notices=sum(r['first_auto_notice'] is True for r in rows),
                after_seed_tokens=sum(r['after_seed_tokens'] for r in rows)
                    if all(r['after_seed_tokens'] is not None for r in rows) else None)


def report(root):
    config, refs = setup(root)
    spec = series(config['phase'])
    check_plugins(root, config)
    tasks, by_task = {}, {}
    for task in spec.TASKS:
        sessions = {}
        end = 0
        for key, arm in order(task, config['phase']):
            row = audit(root/'runs'/task/key, config, refs[task], task, arm)
            require(row['turn_ms']['start'] > end, 'Session ordering changed')
            end = row['turn_ms']['end']
            sessions[key] = row
        tasks[task] = sessions
        by_task[task] = {a: group([r for r in sessions.values() if r['arm']==a]) for a in ARMS}
    totals = {a: group([r for rows in tasks.values() for r in rows.values() if r['arm']==a]) for a in ARMS}
    return dict(config=config, preflight=refs, totals=totals, by_task=by_task, tasks=tasks)


def main(phase='p7.1'):
    spec = series(phase)
    p = argparse.ArgumentParser(description=spec.__doc__)
    p.add_argument('root', type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--preflight', nargs=3, type=int, metavar=tuple(t.upper() for t in spec.TASKS))
    mode.add_argument('--worker', nargs=2, help=argparse.SUPPRESS)
    mode.add_argument('--execute', action='store_true', help='Run the 24 planned real H20 model sessions')
    args = p.parse_args()
    root = args.root.resolve()
    if args.worker:
        task, variant = args.worker
        p7.worker(root, task, candidate=spec.fixture(task, variant)[1], material=spec.fixture)
    elif args.preflight:
        prepare(root, dict(zip(spec.TASKS, args.preflight, strict=True)), phase)
    elif args.execute:
        execute(root)
    else:
        print(json.dumps(report(root), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
