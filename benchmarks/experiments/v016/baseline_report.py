"""Summarize replicated P4.0 CUDA-event pairs separately from NCU captures."""
import argparse
import json
import math
from pathlib import Path
from statistics import median, quantiles

from benchmarks.kernelbench.run import ROOT, sha
from operator_agent.execute.profiling.ncu_profile import parse_raw_csv
from operator_agent.generate.optimize_diagnoser import hardware_diagnosis


def timing(case):
    pairs = case['rounds']
    if len(pairs) != 20:
        raise ValueError('Incomplete timing')
    for i, row in enumerate(pairs):
        order = 'ABBA' if i % 2 == 0 else 'BAAB'
        if row['order'] != order or len(row['us']) != 4 or not all(
                math.isfinite(x) and x > 0 for x in row['us']):
            raise ValueError('Invalid pair')
        a, b = [sum(x for label, x in zip(order, row['us']) if label == arm)/2 for arm in 'AB']
        if not all(math.isclose(row[k], x) for k, x in
                   [('sdpa_us', a), ('triton_us', b), ('ratio', a/b)]):
            raise ValueError('Timing drift')
    ratios = [r['ratio'] for r in pairs]
    q = quantiles(ratios, n=10, method='inclusive')
    return dict(sdpa_us=median(r['sdpa_us'] for r in pairs),
                triton_us=median(r['triton_us'] for r in pairs),
                ratio=median(ratios), p10=q[0], p90=q[8],
                max_abs=case['max_abs'], batch_size=case['repeat'])


def report(root):
    source = sha(ROOT/'docs/v016/p35_candidate.py')
    runs = [json.loads((root/f'timing{i}.json').read_text()) for i in range(3)]
    env = [{k: r[k] for k in ('torch', 'triton', 'gpu', 'seed')} for r in runs]
    expected = [(s, c) for s in (4096, 2048, 1024) for c in (False, True)]
    if any(e != env[0] for e in env) or any(
            [(c['length'], c['causal']) for c in r['cases']] != expected for r in runs):
        raise ValueError('Different inputs')
    cases = []
    for i, (length, causal) in enumerate(expected):
        sessions = [timing(r['cases'][i]) for r in runs]
        stats = {k: median(s[k] for s in sessions) for k in ('sdpa_us', 'triton_us', 'ratio')}
        cases.append(dict(length=length, causal=causal, sessions=sessions, **stats))
    captures = []
    for path in (root, root/'repeat1', root/'repeat2'):
        identity = (path/'identity').read_text()
        if identity.split()[0] != source:
            raise ValueError('Source changed')
        for causal in (False, True):
            for arm in 'AB':
                csv = path/f'{arm}{int(causal)}.csv'
                rows = parse_raw_csv(csv.read_text(), metric_group='extended')
                if len(rows) != 1 or rows[0]['invalid_metrics']:
                    raise ValueError('Expected one valid kernel per launch')
                row = rows[0]
                if (row['kernel'] == '_attn_fwd') != (arm == 'B'):
                    raise ValueError('Unexpected kernel')
                captures.append(dict(causal=causal, target='SDPA' if arm == 'A' else 'Triton',
                                     csv_hash=sha(csv), diagnosis=hardware_diagnosis(rows),
                                     counters={k: v for k, v in row.items() if k != 'raw_metrics'}))
    return dict(source_hash=source, environment=env[0], timing=cases, ncu=captures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(report(parser.parse_args().root), indent=2, allow_nan=False))
