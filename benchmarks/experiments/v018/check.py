"""Rebuild the entire published experiment series without dispatching any work."""
import argparse
import json
from pathlib import Path

from . import audit, performance, recheck, results
from .p1 import MODEL, ROOT, read, require


def series(root):
    p1 = audit.report(root/'p1')
    yield 'p1', p1, [m for pair in p1['pairs'].values() for m in pair.values()]
    entries = (
        (2, 'p2', 'p2', None),
        (3, 'p3', 'p3', None),
        (3, 'p3-supplement', 'supplement', 'softmax'),
        (4, 'p4', 'p4', None),
        (4, 'p4-large', 'large5', 'rmsnorm'),
        (5, 'p5', 'p5', None),
        (5, 'p5-sweep', 'sweep', None),
        (5, 'p5-continuous', 'continuous', None),
        (5, 'p5-guarded', 'guarded', None),
    )
    for phase, name, folder, only in entries:
        collect = results.paired if phase<4 else performance.report
        data = collect(root/folder, phase, only)
        rows = [m.get('after_resume',m) for pair in data['tasks'].values() for m in pair.values()]
        yield name, dict(phase=phase, provider='scnet', model=MODEL, effort='low', **data), rows
    yield 'p2-recheck', recheck.recheck(root,None), []


def verify(root, docs):
    totals = dict(calls=0, totalTokens=0, missing_usage=0, sessions=0)
    for name, data, rows in series(root):
        require(read(docs/(name+'.json'))==json.loads(json.dumps(data,allow_nan=False)), 'Published report differs: '+name)
        for row in rows:
            for key in ('calls','totalTokens','missing_usage'):
                totals[key] += row.get(key,0)
            totals['sessions'] += len(row.get('sessions',[row]))
        print(name, 'ok', flush=True)
    return totals


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    print(verify(p.parse_args().root.resolve(), ROOT/'docs/v018'))
