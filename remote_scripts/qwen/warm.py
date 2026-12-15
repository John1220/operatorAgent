"""Fixed order, fixed sample count. Keep diagnostic probes outside timing."""
from itertools import permutations

import torch


def window(rt, n, full):
    tokens = rt.ids[:, :n]

    def sample(arm, steps=32):
        rt.select(arm, n)
        torch.cuda.reset_peak_memory_stats()
        return rt.request(tokens, steps)

    for arm in 'ABC':
        for _ in range(3):
            sample(arm)
    result = {}
    # Three adjacent repeats per pair, reverse order between pairs.
    for label, other, count, repeats, steps in [
        ('aa', 'X', 6, 3, 32), ('bc', 'C', 12, 1, 32),
        ('0', 'C', 6, 1, 0), ('1', 'C', 6, 1, 1), ('8', 'C', 6, 1, 8)
    ]:
        if not full and steps != 32:
            continue
        result[label] = [[{a: sample(a, steps) for a in ('B'+other)[::(-1)**i]}
                          for _ in range(repeats)] for i in range(count)]
    if full:
        result['abc'] = [{a: sample(a) for a in order} for order in list(permutations('ABC'))*2]
    print(n, flush=True)
    return result


def dispatch(rt):
    rows = []
    for n, batch, arm in [(n, 1, 'C') for n in (1024, 1023, 128, 4096, 1025, 1024)] + [
            (1024, 2, 'C'), (1024, 1, 'B'), (1024, 1, 'A')]:
        tokens = rt.ids[:, :n].repeat(batch, 1)
        rt.select('B' if arm != 'A' else 'A', n)
        ref = rt.request(tokens, 2)
        trace = []
        rt.select(arm, n, trace)
        out = rt.request(tokens, 2)
        if ref['token'] != out['token']:
            raise ValueError('Dispatch output differs')
        rows.append(dict(n=n, batch=batch, arm=arm, trace=trace, token=out['token'],
                         norms=sum('forward' in m.__dict__ for m in rt.norms),
                         mlps=sum('forward' in m.__dict__ for m in rt.layers)))
    return rows


def run(rt, mode):
    if mode == 'dispatch':
        return dispatch(rt)
    if mode not in ('full', 'paired'):
        raise ValueError(mode)
    return {n: window(rt, n, mode == 'full') for n in (128, 1024, 4096)}
