"""Bind the frozen shortlist, complete suites and same-window historical controls."""
import argparse
from pathlib import Path
from statistics import median

from .optimize import ROOT, read, sha, write
from .factors import measure
from .factor_report import verify, paired
from .paired_trial import summary


def selection(passes):
    first=passes[0]
    names={r['name']:r['source'] for r in first['rows']}
    if len(names)!=12 or len(passes)!=3:
        raise ValueError('Incomplete grid')
    for i,p in enumerate(passes):
        if len(p['rows'])!=12 or {r['name']:r['source'] for r in p['rows']}!=names:
            raise ValueError('Grid drift')
        for r in p['rows']:
            if 'error' in r:
                continue
            if len(r['pairs'])!=(20 if i else 2) or median(100*(1-b/a) for a,b,_ in r['pairs'])!=r['saved']:
                raise ValueError('Timing drift')
    base='m128n128w8s2'
    ranked=sorted([r for r in first['rows'] if r['name']!=base and r.get('saved',-100)>=-5],
                  key=lambda r:-r['saved'])
    if [r['name'] for r in ranked]!=first['rank'] or len(ranked)<2:
        raise ValueError('Shortlist drift')
    return first['rank'][:2]


def build(w,execute):
    passes=[read(w/f'pass{i}.json') for i in range(3)]
    keys=selection(passes)
    src={'base':w/'base.py'}
    hashes=read(ROOT/'docs/v016/p41.json')['hashes']
    for k in ('stages3','n64'):
        src[k]=ROOT/f'debug/fa16p41/{k}.py'
    for i,trial in enumerate(read(ROOT/'docs/v016/p42.json')['trials'],1):
        key=f'turn{i}'
        src[key]=ROOT/f'debug/fa16p42/{key}/candidate.py'
        hashes[key]=trial['source_hash']
    checks={}
    for k in keys:
        hashes[k]=next(r['source'] for r in passes[0]['rows'] if r['name']==k)
        src[k]=w/k/'generated.py'
        checks[k]=verify(w/k,hashes[k])
        for mode,num in [('fresh',6),('stress',2)]:
            p=checks[k][mode]
            if p['source_hash']!=hashes[k] or len(p['results'])!=num or any(
                    r['mismatches'] or r['nonfinite'] for r in p['results']):
                raise ValueError('Probe failed')
    if any(sha(path)!=hashes[k] for k,path in src.items()):
        raise ValueError('Source drift')
    out=w/'paired'
    if execute:
        measure(src,out,cache_pair=True)
    cache = []
    for i in range(3):
        for flush, row in enumerate(read(out/f'cache{i}.json')):
            cache.append(dict(session=i, flush=bool(flush),
                              metrics={k:paired(values) for k,values in row['pairs'].items()}))
    return dict(shortlist=keys,cache=cache,hashes=hashes,passes=passes,checks=checks,paired=summary(src,out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    write(a.root/'report.json',build(a.root.resolve(),a.execute))
