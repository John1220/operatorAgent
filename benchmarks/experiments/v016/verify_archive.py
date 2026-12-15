"""Recompute README metrics from tracked evidence, without GPU access."""
import hashlib
import json
from pathlib import Path
from statistics import median

DOCS = Path(__file__).resolve().parents[3]/'docs'


def load(name):
    return json.loads((DOCS/name).read_text())


def verify():
    pairs = load('v013/profile.json')['pairs']
    if len(pairs) != 8:
        raise ValueError('Incomplete model comparison')
    metrics = {}
    for stage in ('prefill', 'decode'):
        changes = [100*(1-r['agent'][stage]/r['native'][stage]) for r in pairs]
        if min(changes) <= 0:
            raise ValueError('Not all paired timings improved')
        metrics[stage] = round(median(changes), 2)
    trial = load('v011/revision-audit.json')[0]
    first, second = trial['trials']
    dram = first['counters']['dram_read_bytes']
    if not trial['seed_retained'] or trial['final']['validity'] != 'valid':
        raise ValueError('Missing valid MatMul rollback')
    metrics.update(dram_drop=round(100*(1-dram['after']/dram['before']), 2),
                   latency_drop=round(100*(1-first['child_ms']/trial['seed']['median_ms']), 4),
                   regression=round(100*(second['child_ms']/first['child_ms']-1), 2))
    data = load('v016/p45.json')
    base, child, final = data['verification']
    source = hashlib.sha256((DOCS/'v016/p35_candidate.py').read_bytes()).hexdigest()
    if (source != base['source_hash'] or data['audit_target'] != 'proposal'
            or data['selected'] != final['source_hash'] or final['source_hash'] != child['source_hash']
            or data['selected'] != data['selection']['source_hash'] or final['purpose'] != 'final'
            or any(r['validity'] != 'valid' or not r['levels']['L2'] or r['cases'] != 9
                   for r in (base, child, final))):
        raise ValueError('Attention evidence mismatch')
    metrics.update(attention_drop=round(100*(1-final['median_time_ms']/base['median_time_ms']), 2),
                   vs_sdpa=round(final['baseline_time_ms']/final['median_time_ms'], 4))
    if metrics != dict(prefill=12.61, decode=19.83, dram_drop=48.14, latency_drop=0.0062,
                       regression=2.63, attention_drop=2.11, vs_sdpa=0.9331):
        raise ValueError(metrics)
    return metrics


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
