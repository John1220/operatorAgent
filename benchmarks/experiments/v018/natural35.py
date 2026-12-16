"""P2 crossover on contract 35. Only --execute dispatches model and H20 work."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from operator_agent.app.mcp_server import TOOL_VERSION
from . import natural34, study
from .p1 import HERE, PLUGIN, model, read, require, sha

PROVIDER = 'tokens-anywhere-deepseek'
MODEL = 'deepseek-flash'
MANIFEST = 'ff776341d9f3f8c3f3e66ba840576d305a639d8d090a475b7bcad5637244309b'
PRESET = '28def810dfa4fa204d7cc8aee4827196ea9480b0e9f403a3fd93ce3292fe5569'
METER = '83d024304267d3d1ba186a83c067ba5b291ccf5eb0c4b4896bed4f3e2bc70b22'
ORIGINAL_METER = 'c4cfe1dd85e86fb7ce83d4471dd1b9f45234dfba10e056f1fc6e2a522731b294'


def plan(gpus):
    config = natural34.plan(gpus)
    config.update(tool_version=35, provider=PROVIDER, model=MODEL, effort='low',
                  preset=PRESET, manifest=MANIFEST, meter=METER)
    return config


def run_task(root, name, gpu, *, repeat=None):
    for key, mode in study.sequence(name):
        if repeat is not None and not key.startswith(f'{repeat}-'):
            continue
        work = root/'p2'/name/key
        if (root/'paused').exists():
            return
        for _ in range(90):
            line = subprocess.check_output(['ssh', '-o', 'ConnectTimeout=10', 'h20',
                f'nvidia-smi -i {gpu} --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits'],
                text=True)
            free, util = map(int, line.strip().split(','))
            if free >= 1024 and 0 <= util <= 5:
                break
            time.sleep(10)
        else:
            raise RuntimeError(f'H20 GPU {gpu} unavailable before {name}/{key}')
        if (root/'paused').exists():
            return
        print('start', name, key, 'H20', gpu, flush=True)
        try:
            study.trial(work, name, mode, gpu, provider=PROVIDER, model_id=MODEL)
        except Exception:
            (root/'paused').touch()
            raise
        events = model.harness.session_events(work/'events')
        used = [e for e in events if e.get('phase') == 'step_end' and (e.get('usage') or {}).get('totalTokens')]
        if not used or any((e.get('reason', {}).get('error') or {}).get('code') == 'RATE_LIMIT'
                           for e in events if e.get('phase') == 'turn_end'):
            (root/'paused').touch()
            raise RuntimeError(f'Check provider for {name}/{key} before further dispatches')


def check_runtime(config):
    version = config['tool_version']
    require(TOOL_VERSION == read(PLUGIN/'manifest.json')['tool_version'] == version
            and sha(PLUGIN/'manifest.json') == config['manifest']
            and sha(PLUGIN/'operator-preset.mjs') == config['preset'] and sha(HERE/'meter.cjs') == config['meter'] == METER,
            f'Contract {version} and matching preset required')


def execute(root, gpus, *, campaign=plan):
    config = campaign(gpus)
    check_runtime(config)
    root.mkdir(mode=0o700, parents=True)
    (root/'setup.json').write_text(json.dumps(config, indent=2))
    with ProcessPoolExecutor(max_workers=len(gpus)) as pool:
        first, *others = study.TASKS
        initial = pool.submit(run_task, root, first, gpus[first])
        # The first measured session doubles as the provider check. No extra paid probe.
        usage = root/'p2'/first/'1-standard/usage.jsonl'
        while not usage.exists() or not usage.read_bytes().endswith(b'\n'):
            if initial.done():
                initial.result()
                raise RuntimeError('Provider usage unavailable')
            time.sleep(1)
        if not json.loads(usage.read_text().splitlines()[0]).get('total_tokens'):
            (root/'paused').touch()
            raise RuntimeError('Missing provider usage')
        jobs = [pool.submit(run_task, root, name, gpus[name]) for name in others]
        for job in [initial, *jobs]:
            job.result()


def check_usage(requests, receipts, steps, *, effort='low'):
    """Reconcile wire counts and host step usage, keeping unpriced failures separate."""
    by_call = {u['call']: u for u in receipts}
    require(len(requests) == len(steps) and len(by_call) == len(receipts)
            and set(by_call) <= set(range(1, len(steps)+1)), 'Invalid receipt sequence')
    models = Counter()
    reasoning = 0
    for i, (request, step) in enumerate(zip(requests, steps, strict=True), 1):
        require(request.get('provider') == PROVIDER and request['origin'] == 'https://tokens-anywhere.cn'
                and request['thinking'] == 'enabled' and request['effort'] == effort
                and request['model'] == MODEL, 'Provider or thinking drift')
        u = by_call.get(i, {})
        if step['totalTokens'] is None:
            require(not u.get('total_tokens'), 'Provider usage missing in DSH')
            continue
        require(u.get('status') == 200 and u.get('model') and not u.get('interrupted')
                and u.get('total_tokens') == step['totalTokens']
                and u.get('completion_tokens') == step['outputTokens']
                and u.get('prompt_tokens') == step['inputTokens'] + step['cacheReadTokens']
                and u['total_tokens'] == u['prompt_tokens'] + u['completion_tokens']
                and u.get('cached', 0) == step['cacheReadTokens'] and not step['cacheWriteTokens'],
                'Usage differs between wire and DSH')
        models[u['model']] += 1
        require(0 <= u.get('reasoning', 0) <= u['completion_tokens'], 'Bad reasoning count')
        reasoning += u.get('reasoning', 0)
    return dict(returned_models=dict(models), reasoning_tokens=reasoning,
                reasoning_receipts=sum('reasoning' in u for u in receipts))


def prepare_facts(events):
    outcomes = {e['callId']: e for e in events if e.get('type') == 'tool_result'}
    errors, accepted = Counter(), []
    first_ok = False
    profile_refusals = seed_arguments = 0
    for e in events:
        if e.get('type') != 'tool_call' or e['tool'] != 'mcp__operator__operator_prepare':
            continue
        result = outcomes.get(e['callId'], {})
        seed_arguments += 'seed_source' in e['input']
        if result.get('status') == 'completed':
            if not accepted:
                first_ok = not errors
            accepted.append(e['input'])
            continue
        profile_refusals += '内建 profile 不适用于' in str(result.get('result', ''))
        try:
            reason = json.loads(result['result'].removeprefix('Error: '))['error']
        except (KeyError, ValueError, TypeError, AttributeError):
            reason = 'host_or_transport'
        errors[reason] += 1
    attempts = len(accepted)+sum(errors.values())
    return dict(prepare_attempts=attempts, prepare_retries=max(0, attempts-1), prepare_reasons=dict(errors),
                profile_refusals=profile_refusals, seed_arguments=seed_arguments,
                prepared=bool(accepted), first_prepare_ok=first_ok,
                declared_stop=accepted[0].get('stop_after') if accepted else None)


def audit_row(work, task, row, config, *, version=35, effort='low', prompt_check=natural34.check_prompt):
    natural34.audit_row(work, task, row, config, version=version, prompt_check=prompt_check)
    def records(name):
        path = work/name
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    usage_check = check_usage
    if config.get('provider') == 'minimax-m-plan':
        from .minimax import usage as usage_check
    row.update(usage_check(records('requests.jsonl'), records('usage.jsonl'), row['steps'], effort=effort))
    row.update(prepare_facts(model.harness.session_events(work/'events')))
    require(row['prepared'] == bool(row.get('contract'))
            and sum(row['prepare_reasons'].values()) == row['prepare_errors'], 'Prepare binding mismatch')
    policy = read(work/'run/host-task-policy.json') if row['prepared'] else {}
    row['ceiling'] = policy.get('stop_after')
    row['l3_rounds'] = sum('L3' in r.get('levels', {}) for r in row['rounds'])
    require(row['ceiling'] != 'L2' or not row['l3_rounds'], 'Frozen L2 ceiling violated')
    if task == 'fused':
        first = next((r for r in row['rounds'] if r['purpose']=='explore' and r['status']=='completed'), None)
        row['seed_ast_same'] = False
        if first:
            path = work/'run'/f"verify-{first['verification_round']}"/'candidate.py'
            try:
                row['seed_ast_same'] = ast.dump(ast.parse((work/'seed.py').read_text())) == ast.dump(ast.parse(path.read_text()))
            except SyntaxError:
                pass


def group(rows):
    counts = natural34.group(rows)
    for key in ('reasoning_tokens', 'reasoning_receipts', 'prepared', 'first_prepare_ok',
                'prepare_attempts', 'prepare_retries', 'profile_refusals', 'seed_arguments', 'l3_rounds'):
        counts[key] = sum(r[key] for r in rows)
    counts['prepare_reasons'] = dict(sum((Counter(r['prepare_reasons']) for r in rows), Counter()))
    counts['returned_models'] = dict(sum((Counter(r['returned_models']) for r in rows), Counter()))
    counts['declared_l2'] = sum(r['declared_stop'] == 'L2' for r in rows)
    counts['frozen_l2'] = sum(r['ceiling'] == 'L2' for r in rows)
    counts['compile_failures'] = sum(v.get('candidate_compile_failure', False)
                                     for row in rows for v in row['rounds'])
    return counts


def report(root, *, version=35, manifest=MANIFEST, preset=PRESET, audit=audit_row, aggregate=group):
    config = read(root/'setup.json')
    require(config['provider'] == PROVIDER and config['model'] == MODEL and config['effort'] == 'low'
            and config['tool_version'] == version and config['budget'] == study.policy()
            and config['manifest'] == manifest and config['preset'] == preset
            and config['meter'] in (METER, ORIGINAL_METER), 'Campaign mismatch')
    data = natural34.crossover(root, config, PROVIDER, audit, aggregate)
    models = {name for arm in data['totals'].values() for name in arm['returned_models']}
    require(len(models) == 1, 'Returned model changed during crossover')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--execute', nargs=4, type=int, metavar=('SOFTMAX', 'MATMUL', 'FUSED', 'ATTENTION'))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.execute is not None:
        execute(root, dict(zip(study.TASKS, args.execute, strict=True)))
    else:
        print(json.dumps(report(root), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
