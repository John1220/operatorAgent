"""Recompute paired latency changes for the isolated gate/up experiment."""
import json
import math
import sys
from pathlib import Path
from statistics import median


def summarize(report):
    lengths = report['lengths']
    if set(lengths) != {'128', '1024', '4096'}:
        raise ValueError('Incomplete sweep')
    result = {}
    for length, row in lengths.items():
        pairs = row['pairs']
        if len(pairs) != 12 or any(list(p) != ['base', 'packed'][::(-1)**i] for i, p in enumerate(pairs)):
            raise ValueError('Expected twelve alternating pairs')
        checks = [row[k] for k in ('sdpa', 'math_sdpa')]
        entry = result[length] = dict(
            exact=all(c['different_logits'] == c['different_tokens'] == c['max_abs'] == 0 for c in checks),
            peak_mib={arm: max(p[arm]['peak_mib'] for p in pairs) for arm in ('base', 'packed')})
        for phase in ('prefill', 'decode'):
            base, packed = ([p[arm][phase] for p in pairs] for arm in ('base', 'packed'))
            if not all(math.isfinite(t) and t > 0 for t in base + packed):
                raise ValueError('Invalid timing')
            gains = [100*(1-b/a) for a, b in zip(base, packed)]
            entry[phase] = dict(base_ms=median(base), packed_ms=median(packed),
                                reduction_pct=median(gains), wins=sum(g > 0 for g in gains),
                                ab_pct=median(gains[::2]), ba_pct=median(gains[1::2]))
    return result


if __name__ == '__main__':
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_bytes())), indent=2))
