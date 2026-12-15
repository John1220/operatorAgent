"""Audit all screened configurations using the single-workload P4.1 timing harness."""
import argparse
from pathlib import Path

from .factors import measure
from .factor_report import paired
from .optimize import read, sha, write


def materialize(w):
    src = (w/'base.py').read_text()
    arms = {'base':w/'base.py'}
    for row in read(w/'pass0.json')['rows']:
        if 'error' in row:
            continue
        key = row['name']
        import re
        m,n,warps,stages = re.fullmatch(r'm(64|128)n(64|128)w(4|8)s(2|3)',key).groups()
        code = src.replace('BLOCK_M = 128','BLOCK_M = '+m).replace('BLOCK_N = 128','BLOCK_N = '+n)
        code = code.replace('num_warps=8','num_warps='+warps).replace('num_stages=2','num_stages='+stages)
        path = w/(key+'.py')
        if not path.exists():
            path.write_text(code)
        if path.read_text()!=code or sha(path)!=row['source']:
            raise ValueError('Variant drift')
        arms[key]=path
    return arms


def control(w):
    arms = materialize(w)
    out = w/'control'
    measure(arms,out,primary_only=True)
    rows=[]
    for i in range(3):
        case,=read(out/f'timing{i}.json')
        if case['length']!=4096 or case['causal']:
            raise ValueError('Unexpected workload')
        rows.append({k:paired(v) for k,v in case['pairs'].items()})
    write(w/'control.json',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    control(p.parse_args().root.resolve())
