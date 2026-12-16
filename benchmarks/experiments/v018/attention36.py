"""One separate H20 crossover for the missing-device Attention block. No replacements."""
import argparse
import json
from pathlib import Path
import time

from . import natural35, natural36, results, study
from .p1 import read, require


def block(root, config):
    rows = {}
    previous = config['start'] * 1000
    for key, mode in study.sequence('attention'):
        if not key.startswith('2-'):
            continue
        work = root/'p2/attention'/key
        row = results.score(work, 'attention', 2, provider=natural35.PROVIDER, model_id=natural35.MODEL)
        require(row['mode'] == mode and row['budget'] == study.policy(), 'Trial assignment changed')
        natural36.audit_row(work, 'attention', row, config)
        require(previous < row['turn_ms']['start'], 'Order or time drift')
        previous = row['turn_ms']['end']
        rows[key] = row
    require(len(rows) == 3 and len({r['gpu'] for r in rows.values()}) == 1, 'Incomplete crossover')
    return rows


def original(root):
    config = read(root/'setup.json')
    expected = natural36.plan(config['gpus'])
    if config['meter'] == natural35.ORIGINAL_METER:
        expected['meter'] = natural35.ORIGINAL_METER
    require(config == dict(expected, start=config['start']), 'Not the original contract 36 campaign')
    rows = block(root, config)
    require(all(not r['final'] and r['rounds'][-1]['kind'] == 'no_device' for r in rows.values()),
            'Only repeat a block wholly affected by missing device evidence')
    return config, rows


def execute(root, gpu):
    config, _ = original(root)
    natural35.check_runtime(config)
    require(gpu >= 0 and gpu != config['gpus']['attention'], 'Use another H20')
    extra = root/'attention-supplement'
    extra.mkdir(mode=0o700)
    (extra/'setup.json').write_text(json.dumps(dict(config, start=time.time(), gpus=dict(attention=gpu)), indent=2))
    natural35.run_task(extra, 'attention', gpu, repeat=2)


def compare(primary, rows):
    """Keep all paid sessions in the cost ledger. The alternate block is a sensitivity check."""
    actual, alternate = {}, {}
    for arm in study.MODES:
        attempts = {f'{name}/{k}': r for name, sessions in primary['tasks'].items()
                    for k, r in sessions.items() if r['mode'] == arm}
        additional = rows[f'2-{arm}']
        actual[arm] = natural36.group([*attempts.values(), additional])
        alternate[arm] = natural36.group([r for key, r in attempts.items() if key != f'attention/2-{arm}']
                                         + [additional])
    return dict(all_attempts=actual, sensitivity_with_alternate_attention_block=alternate)


def report(root):
    config, prior = original(root)
    extra = root/'attention-supplement'
    setup = read(extra/'setup.json')
    gpu = setup['gpus']['attention']
    require(setup == dict(config, start=setup['start'], gpus=dict(attention=gpu))
            and setup['start'] * 1000 > max(r['turn_ms']['end'] for r in prior.values()), 'Unexpected setup')
    rows = block(extra, setup)
    require(rows['2-operator']['gpu'] != prior['2-operator']['gpu'], 'Same physical device')
    models = {name for r in [*rows.values(), *prior.values()] for name in r['returned_models']}
    require(len(models) == 1, 'Returned model drift')
    return dict(phase='attention36-supplement', provider=setup['provider'], model=setup['model'],
                effort=setup['effort'], gpu_index=gpu, reason='missing_device_in_all_arms',
                totals={a: natural36.group([rows['2-'+a]]) for a in study.MODES}, tasks=dict(attention=rows),
                **compare(natural36.report(root), rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--execute-gpu', type=int)
    args = p.parse_args()
    if args.execute_gpu is not None:
        execute(args.root.resolve(), args.execute_gpu)
    else:
        print(json.dumps(report(args.root.resolve()), indent=2, ensure_ascii=False, allow_nan=False))
