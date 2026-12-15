"""Post-proposal CUDA timing. Does not call a model or consume NCU captures."""
import argparse
from pathlib import Path
from statistics import median

from .factor_report import paired
from .factors import measure
from .optimize import ROOT, read, sha, write


def qualified(w):
    sources = {'base': w/'base.py'}
    if sha(sources['base']) != read(ROOT/'docs/v016/p35.json')['stages'][-1]['source_hash']:
        raise ValueError('Different parent')
    for i in (1, 2):
        if not (w/f'child{i}').exists():
            continue
        result = read(w/f'child{i}')
        if not result['levels'].get('L2'):
            continue
        path = w/f'turn{i}/candidate.py'
        v = read(w/'run'/f'verify-{result["round"]}'/'result.json')
        if (v['source_hash'] != sha(path) or not v['implementation_stable']
                or not v['levels']['L2'] or v['contract_hash'] != read(w/'base')['contract_hash']):
            raise ValueError('Unbound child')
        sources[f'turn{i}'] = path
    if len(sources) < 2:
        raise ValueError('No verified variant')
    return sources


def summary(sources, out):
    if (out/'identity').read_text().splitlines() != [sha(v)+'  '+k+'.py' for k,v in sources.items()]:
        raise ValueError('Invalid source')
    sessions = [read(out/f'timing{i}.json') for i in range(3)]
    rows = []
    for i,(n,c) in enumerate((n,c) for n in (4096,2048,1024) for c in (False, True)):
        cases = [s[i] for s in sessions]
        if any((case['length'],case['causal'],case['repeat']) != (n,c,32768//n) for case in cases):
            raise ValueError('Different cases')
        for key in list(sources)[1:]:
            series = [paired(case['pairs'][key]) for case in cases]
            rows.append(dict(name=key, length=n, causal=c, sessions=series,
                             saved_pct=median(x['saved_pct'] for x in series)))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    sources = qualified(args.root)
    measure(sources,args.out)
    rows = summary(sources,args.out)
    write(args.out/'comparison.json', rows)
    for row in rows:
        print(row['name'],row['length'],row['causal'],round(row['saved_pct'],3))
