"""Recompute preliminary H02 noise screens and H03 paired short-request effects."""
import json
import math
import sys
from pathlib import Path
from statistics import median

LENGTHS = ('128', '1024', '4096')


def pairs(rows, other, phase):
    if len(rows) != 6:
        raise ValueError('Expected six pairs')
    gains, savings = [], []
    for i, row in enumerate(rows):
        if list(row) != list(('B'+other)[::(-1)**i]):
            raise ValueError('Pair order drift')
        b, c = row['B'], row[other]
        if b['token'] != c['token']:
            raise ValueError('Different last token')
        if not all(math.isfinite(v[phase]) and v[phase] > 0 for v in (b,c)):
            raise ValueError('Invalid timing')
        savings.append(b[phase]-c[phase])
        gains.append(100*savings[-1]/b[phase])
    if other == 'X':
        noise = [median(map(abs,gains)), median(gains[::2]), median(gains[1::2])]
        return dict(band=noise[0], ab=noise[1], ba=noise[2], valid=max(map(abs,noise)) < 0.5)
    return dict(pct=median(gains), ms=median(savings), wins=sum(v > 0 for v in gains))


def summarize(first, second, cache):
    w, *cold = first
    w2, = second
    if any(w[key] != w2[key] for key in ('policy','gpu','device','torch','cuda','triton','transformers')):
        raise ValueError('Window identity mismatch')
    if any(r['gpu'] != w['policy']['gpu'] for r in first+second+cache):
        raise ValueError('GPU mismatch')
    expected = [(a,n) for n in LENGTHS for a in 'ABCBCACAB']
    if [(r['arm'],str(r['length'])) for r in cold] != expected:
        raise ValueError('Cold order drift')
    if [(r['arm'],r['length']) for r in cache] != [(a,1024) for a in 'AABBCC']:
        raise ValueError('Cache order drift')
    result = {}
    for n in LENGTHS:
        if w['lengths'][n]['input_sha'] != w2['lengths'][n]['input_sha']:
            raise ValueError('Input drift')
        group = [r for r in cold+cache if str(r['length']) == n]
        if len({r[k]['token'] for r in group for k in ('first','repeat')}) != 1:
            raise ValueError('Cold last token differs')
        summary = result[n] = dict(windows=[], cold={})
        for run in (w,w2):
            row = run['lengths'][n]
            noise = {k:pairs(row['32'],'X',k) for k in ('prefill','decode','total')}
            short = {k:pairs(row[k],'C','total') for k in ('0','1','8')}
            summary['windows'].append(dict(noise=noise,short=short))
        for a in 'ABC':
            rows = [x for x in cold if x['arm']==a and str(x['length'])==n]
            summary['cold'][a] = dict(load=median(r['load_ms'] for r in rows),
                                      pack=median(r['pack_ms'] for r in rows),
                                      first=median(r['first']['total'] for r in rows),
                                      repeat=median(r['repeat']['total'] for r in rows))
    return result


if __name__ == '__main__':
    print(json.dumps(summarize(*[[json.loads(line) for line in Path(p).read_text().splitlines()]
                                 for p in sys.argv[1:]]), indent=2))
