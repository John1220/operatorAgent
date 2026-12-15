"""Recompute H02/H03/H07/H08 from installed Qwen measurements (milliseconds)."""
import json
import math
from itertools import permutations
from statistics import median

from .qwen import LENGTHS, LIMITS, PHASES, metrics, validate
from .bundle import _unique


def positive(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError('Invalid time')
    return value


def check(sample, steps):
    positive(sample['peak_mib'])
    pre = positive(sample['prefill'])
    dec = positive(sample['decode']) if steps else 0
    if not math.isclose(positive(sample['total']), pre+steps*dec):
        raise ValueError('Inconsistent request total')
    if len(sample['token']) != 64 or len(bytes.fromhex(sample['token'])) != 32:
        raise ValueError('Invalid trajectory digest')


def paired(groups, other, count, repeat, steps):
    if len(groups) != count:
        raise ValueError('Incomplete pairs')
    rows = []
    for i, group in enumerate(groups):
        if len(group) != repeat:
            raise ValueError('Missing repeats')
        for pair in group:
            if list(pair) != list(('B'+other)[::(-1)**i]):
                raise ValueError('Unexpected crossover order')
            for sample in pair.values():
                check(sample, steps)
            if pair['B']['token'] != pair[other]['token']:
                raise ValueError('Token drift')
        rows.append({key: {p: median(r[tag][p] for r in group)
                           for p in ('prefill', 'total', 'peak_mib', 'decode') if steps or p != 'decode'}
                     for key, tag in [('base', 'B'), ('candidate', other)]})
    return rows


def noise(rows, phase):
    score = metrics(rows, 'candidate', phase)
    band = median(abs(100*(1-r['candidate'][phase]/r['base'][phase])) for r in rows)
    return dict(band=band, valid=max(band, abs(score['ab']), abs(score['ba'])) < 0.5, **score)


def gains(rows, a='base', b='candidate'):
    return dict(pct=median(100*(1-r[b]['total']/r[a]['total']) for r in rows),
                ms=median(r[a]['total']-r[b]['total'] for r in rows))


def window(data, route, full):
    tokens = {sample['token'] for key in ('aa','bc') for group in data[key]
              for pair in group for sample in pair.values()}
    if len(tokens) != 1:
        raise ValueError('Trajectory changed within window')
    aa = paired(data['aa'], 'X', 6, 3, 32)
    bc = paired(data['bc'], 'C', 12, 1, 32)
    flags = []
    phases = {}
    for p in (*PHASES, 'total'):
        score = metrics(bc, 'candidate', p)
        screen = noise(aa, p)
        phases[p] = dict(noise=screen, gain=score)
        if not screen['valid']:
            flags.append(p+'_noise')
        if p in route and (score['pct'] < LIMITS['min_pct'] or score['wins'] < LIMITS['min_wins']
                           or min(score['ab'], score['ba']) <= 0):
            flags.append(p+'_gain')
        if p in PHASES and p not in route and score['pct'] < -LIMITS['max_idle_regression_pct']:
            flags.append(p+'_regression')
    peak = max(r['candidate']['peak_mib']-r['base']['peak_mib'] for r in bc)
    if peak > LIMITS['max_peak_delta_mib']:
        flags.append('memory')
    result = dict(phases=phases, flags=flags, peak_delta_mib=peak, saving=gains(bc))
    if full:
        rows = data['abc']
        validate(rows, list(permutations('ABC'))*2)
        for row in rows:
            for sample in row.values():
                check(sample, 32)
            if {row['B']['token'],row['C']['token']} != tokens:
                raise ValueError('MLP trajectory drift')
        result['attribution'] = {a+b: gains(rows, a, b) for a,b in ('AB','BC','AC')}
        result['short'] = {str(s): gains(paired(data[str(s)], 'C', 6, 1, s)) for s in (0, 1, 8)}
    return result


def startup(rows, n):
    if [(r['arm'], r['length']) for r in rows] != [(a, int(n)) for a in 'ABCBCACAB' for _ in range(2)]:
        raise ValueError('Cold order drift')
    if len({r['cache'] for r in rows}) != 9:
        raise ValueError('Cache isolation failure')
    for first, second in zip(rows[::2], rows[1::2]):
        if (first['cache'] != second['cache'] or first['before'] or first['after'] != second['before']
                or first['arm'] != 'A' and not second['before']):
            raise ValueError('Invalid cache evidence')
    tokens = set()
    for r in rows:
        for key in ('first', 'repeat'):
            check(r[key], 32)
            if r['arm'] != 'A':
                tokens.add(r[key]['token'])
        positive(r['load_ms'])
        if r['arm'] == 'C':
            positive(r['pack_ms'])
        for duration in r['jit_ms']:
            positive(duration)
    if len(tokens) != 1:
        raise ValueError('Cold trajectory drift')
    if any(r['arm'] in ('B','C') and (not r['jit_ms'] or r['after'] <= 0) for r in rows):
        raise ValueError('Missing compiler timings')
    result = {}
    for state, group in [('empty', rows[::2]), ('reuse', rows[1::2])]:
        table = result[state] = {}
        for arm in 'ABC':
            samples = [r for r in group if r['arm'] == arm]
            table[arm] = dict(load=median(r['load_ms'] for r in samples),
                              pack=median(r['pack_ms'] for r in samples),
                              jit=median(sum(r['jit_ms']) for r in samples),
                              first=median(r['first']['total'] for r in samples),
                              repeat=median(r['repeat']['total'] for r in samples),
                              peak=max(r['pack_peak_mib'] for r in samples))
    return result


def report(root):
    def read(name):
        return [json.loads(line, object_pairs_hook=_unique) for line in (root/name/'results.jsonl').read_text().splitlines()]

    cold = read('cold')
    windows = [read(k) for k in ('w1','w2','w3') if (root/k).exists()]
    if len(cold) != 54 or len(windows) < 2 or any(len(w) != 1 for w in windows):
        raise ValueError('Incomplete experiment')
    runs = [w[0] for w in windows]
    base = runs[0]
    if (base['arm'] != 'full' or any(w['arm'] != 'paired' for w in runs[1:])
            or not base['python'].startswith('3.12.') or not base['device'].endswith('H20')
            or base['policy']['limits'] != LIMITS or set(base['inputs']) != set(LENGTHS)
            or not any(k.endswith('.safetensors') for k in base['model_files'])
            or not {'config.json','tokenizer.json'} <= set(base['model_files'])
            or any(w['model_files'] != base['model_files'] for w in runs)
            or len({r['lease'] for r in cold}) != 1 or len({r['cache'] for r in cold}) != 27):
        raise ValueError('Missing or inconsistent run metadata')
    if len({r['lease'] for r in runs}) != len(runs) or base['gpu'] != base['policy']['gpu']:
        raise ValueError('Window identity mismatch')
    for r in runs+cold:
        keys = ('policy','gpu','device','torch','cuda','triton','transformers','python','affinity','inputs','wheel')
        if (any(r[k] != base[k] for k in keys) or r['driver'].split(',')[0] != base['driver'].split(',')[0]
                or 'model_files' in r and r['model_files'] != base['model_files']):
            raise ValueError('Experiment drift')
    output = {}
    for i,n in enumerate(LENGTHS):
        route = base['policy']['routes'][n]
        if len({r['results'][n]['aa'][0][0]['B']['token'] for r in runs} |
               {r['first']['token'] for r in cold if r['length'] == int(n) and r['arm'] == 'B'}) != 1:
            raise ValueError('Cross-window trajectory drift')
        trials = [window(r['results'][n], route, j == 0) for j,r in enumerate(runs)]
        valid = [t for t in trials if not any(f.endswith('_noise') for f in t['flags'])][:2]
        stable = len(valid) == 2 and all(not t['flags'] and t['saving']['ms'] > 0 for t in valid)
        costs = startup(cold[18*i:18*i+18], n)
        for table in costs.values():
            extra = sum(table['C'][k]-table['B'][k] for k in ('pack','first'))
            table['break_even_requests'] = (1+math.ceil(max(0,extra)/min(t['saving']['ms'] for t in valid))
                                             if stable else None)
        output[n] = dict(windows=trials, cold=costs, performance_confirmed=stable)
    return output
