"""Compare frozen rankings with full-grid controls and independent audit."""
import argparse
from statistics import median

from pathlib import Path

from .two_stage import collect, rank
from .sweep_control import materialize
from .factors import measure
from .optimize import ROOT, read, write


def compare(screen, selected, audit):
    truth = audit['order']
    best = truth[0]
    scores = audit['scores']
    if truth != rank(scores) or not set(selected).issubset(truth) or set(screen) != set(selected):
        raise ValueError('Inconsistent ranking')
    def stats(keys):
        return dict(winner=keys[0], top2_hits=len(set(keys[:2]) & set(truth[:2])),
                    missed_pp=scores[best]-scores[keys[0]], best_in_top2=best in keys[:2])
    return dict(screen=stats(screen), rerank=stats(selected), best=best)


def report(w, causal, execute):
    result = read(w/'result.json')
    arms = materialize(w)
    if execute:
        measure(arms, w/'full', primary_only=True, causal=causal, sessions=1, first_seed=1640)
    full = collect(w/'full', arms, causal, [1640])
    result['full'] = full
    keys = result['screen']['rank']
    subset = {k:v for k,v in arms.items() if k == 'base' or k in keys}
    second = collect(w/'rerank', subset, causal, [1640])
    arms['sdpa'] = w/'sdpa.py'
    audit = collect(w/'audit', arms, causal, range(4401,4404))
    if (second != read(w/'selection.json') or second != result['rerank'] or audit != result['audit']
            or result['screen']['causal'] != causal):
        raise ValueError('Results changed')
    result['comparison'] = compare(keys, second['order'], audit)
    prior = read(ROOT/'docs/v016/p43.json')
    if not causal and set(keys) == set(prior['passes'][0]['rank']):
        result['historical'] = compare(prior['passes'][0]['rank'], second['order'], audit)
    winner = second['order'][0]
    runs = [r['metrics'] for r in audit['runs']]
    result['final'] = dict(winner=winner, saved_pct=audit['scores'][winner],
                           rankings=[rank({k:v['saved_pct'] for k,v in r.items()})[:2] for r in runs],
                           base_us=median(r[winner]['base_us'] for r in runs),
                           winner_us=median(r[winner]['candidate_us'] for r in runs),
                           sdpa_us=median(r['sdpa']['candidate_us'] for r in runs))
    quick = sum(r['timing_s'] for r in result['screen']['rows'])
    refine = second['runs'][0]
    result['cost'] = dict(screen_s=quick, timing_s=quick+refine['timing_s'],
                          wall_s=result['wall_s']+refine['wall_s'],
                          full_s=full['runs'][0]['timing_s'], full_wall_s=full['runs'][0]['wall_s'])
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    results = {}
    for mode in ('noncausal', 'causal'):
        r = report(args.root.resolve()/mode, mode == 'causal', args.execute)
        results[mode] = r
        print(mode, r['comparison'], r['final'], r['cost'], flush=True)
    write(ROOT/'docs/v016/p44.json', results)
