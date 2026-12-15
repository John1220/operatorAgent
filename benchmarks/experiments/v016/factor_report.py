"""Verify the P4.1 evidence chain and summarize candidate versus same-session parent."""
import argparse
import json
import math
from pathlib import Path
from statistics import median, quantiles

from .factors import inputs, sha, ROOT, parse_raw_csv


def read(path):
    return json.loads(path.read_text())


def paired(rows):
    if len(rows) != 20:
        raise ValueError('Incomplete pair series')
    for i, row in enumerate(rows):
        order = 'BAAB' if i % 2 else 'ABBA'
        if (row['order'] != order or len(row['us']) != 4
                or not all(math.isfinite(x) and x > 0 for x in row['us'])):
            raise ValueError('Invalid batch')
        a, b = [sum(x for x, label in zip(row['us'], order) if label == key)/2 for key in 'AB']
        if not (math.isclose(a, row['base_us']) and math.isclose(b, row['candidate_us'])
                and math.isclose(a/b, row['ratio'])):
            raise ValueError('Changed measurement')
    changes = [100*(1-r['candidate_us']/r['base_us']) for r in rows]
    deciles = quantiles(changes, n=10, method='inclusive')
    return dict(base_us=median(row['base_us'] for row in rows),
                candidate_us=median(row['candidate_us'] for row in rows),
                saved_pct=median(changes), p10=deciles[0], p90=deciles[8])


def verify(work, source):
    stages = []
    for i in (1, 2):
        r = read(work/'run'/f'verify-{i}'/'result.json')
        c = next(v for v in r['verdicts'] if v['level'] == 'L2')['metrics']['correctness']
        perf = next(v for v in r['verdicts'] if v['level'] == 'L3')['metrics']
        if (r['source_hash'] != source or not r['implementation_stable']
                or r['contract_hash'] != read(ROOT/'docs/v016/p35.json')['stages'][-1]['contract_hash']
                or len(c['cases']) != 9 or not all(row['verdict'] == 'passed' for row in c['cases'])):
            raise ValueError('Verification drift')
        stages.append(dict(levels=r['levels'], validity=r['validity'],
                           speedup=perf['speedup_vs_baseline'], contract=r['contract_hash']))
    return dict(stages=stages, fresh=read(work/'fresh.json'), stress=read(work/'stress.json'))


def report(root, out):
    sources = inputs(root)
    keys = list(sources)
    hashes = {k: sha(v) for k, v in sources.items()}
    if (out/'identity').read_text().splitlines() != [hashes[k]+'  '+k+'.py' for k in keys]:
        raise ValueError('Identity mismatch')
    verification = {k: verify(root/k, hashes[k]) for k in keys[1:]}
    sessions = [read(out/f'timing{i}.json') for i in range(3)]
    times = []
    for index, (n, causal) in enumerate((n, c) for n in (4096, 2048, 1024) for c in (False, True)):
        cases = [s[index] for s in sessions]
        if any((c['length'], c['causal'], c['repeat']) != (n, causal, 32768//n) for c in cases):
            raise ValueError('Unexpected workload')
        for k in keys[1:]:
            batches = [paired(case['pairs'][k]) for case in cases]
            times.append(dict(name=k, length=n, causal=causal, sessions=batches,
                              saved_pct=median(b['saved_pct'] for b in batches)))
    captures = []
    for i in range(3):
        order = keys[i % len(keys):]+keys[:i % len(keys)]
        for c in (0, 1):
            path = out/f'ncu{i}-{c}.csv'
            rows = parse_raw_csv(path.read_text(), metric_group='extended')
            if len(rows) != len(keys) or any(r['kernel'] != '_attn_fwd' or r['invalid_metrics'] for r in rows):
                raise ValueError('Invalid NCU capture')
            captures.append(dict(causal=bool(c), csv_hash=sha(path), order=order,
                                 counters={k: {f: v for f, v in row.items() if f != 'raw_metrics'}
                                           for k, row in zip(order, rows)}))
    return dict(hashes=hashes, verification=verification, timing=times, captures=captures)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    print(json.dumps(report(args.root, args.out), indent=2, allow_nan=False))
