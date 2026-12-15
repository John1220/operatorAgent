"""Rank Qwen3 GPU work by measured event time, separately from paired wall time."""
import math
from collections import Counter
from statistics import median


def group(row):
    m = row['module']
    if m in ('norm', 'input_layernorm', 'post_attention_layernorm', 'q_norm', 'k_norm', 'rmsnorm'):
        return 'RMSNorm'
    if m in ('gate_proj', 'up_proj'):
        return 'gate+up'
    if m in ('q_proj', 'k_proj', 'v_proj'):
        return 'QKV'
    if m == 'act_fn' or (m == 'outside_leaf' and row['op'] == 'aten::mul'
                         and '6144' in row['inputs']):
        return 'SiLU*up'
    return row['op'] if m == 'outside_leaf' else m


def summarize(data):
    if [p['arm'] for p in data['profiles']] != ['native', 'agent', 'agent', 'native']:
        raise ValueError('Need both profiling orders')
    if len(data['pairs']) != 8:
        raise ValueError('Incomplete paired timing')
    report = {}
    for phase in ('prefill', 'decode'):
        result = report[phase] = {}
        for arm in ('native', 'agent'):
            samples = [p[phase] for p in data['profiles'] if p['arm'] == arm]
            times, counts = Counter(), Counter()
            for sample in samples:
                rows = sample['rows']
                if (not math.isclose(sum(r['us'] for r in rows), sample['total_us'])
                        or sum(r['calls'] for r in rows)*sample['steps'] != sample['events']):
                    raise ValueError('Device event accounting mismatch')
                direct = sum(r['calls'] for r in rows if r['kernel'] == '_rmsnorm_kernel')
                if direct != (113 if arm == 'agent' else 0) or any(r['module'] == 'unlinked' for r in rows):
                    raise ValueError('Incomplete kernel attribution')
                for row in rows:
                    times[group(row)] += row['us']/len(samples)
                    counts[group(row)] += row['calls']/len(samples)
            total = math.fsum(times.values())
            result[arm] = dict(wall_ms=median(p[arm][phase] for p in data['pairs']),
                               gpu_us=total, events=sum(counts.values()),
                               ranked=[dict(group=k, us=round(t, 3), pct=round(100*t/total, 2),
                                            events=counts[k]) for k, t in times.most_common()])
        gains = [100*(1-p['agent'][phase]/p['native'][phase]) for p in data['pairs']]
        result.update(paired_reduction_pct=median(gains), wins=sum(g > 0 for g in gains))
    return report
