"""Bounded per-workload parameter ranking."""
import math


def search(configs, workloads, measure, *, exhaustive_limit=16, max_configs=128,
           min_gain_pct=0.5, tolerance_pct=5.0):
    """Return per-workload rankings, keeping the parent on insufficient gain."""
    if not (0 < len(configs) <= max_configs and exhaustive_limit >= 1
            and math.isfinite(min_gain_pct) and 0 <= min_gain_pct < 100
            and math.isfinite(tolerance_pct) and tolerance_pct >= 0):
        raise ValueError('Invalid search budget or threshold')
    if not workloads or len(set(workloads)) != len(workloads):
        raise ValueError('Missing or duplicate workload')
    if any(not isinstance(k, str) or not k for k in [*configs, *workloads]):
        raise ValueError('Invalid tuning key')

    def batch(mode, keys, stage):
        scores = measure(mode, tuple(keys), stage)
        if set(scores) != set(keys) or any(
                type(v) not in (int, float) or not math.isfinite(v) or v >= 100
                for v in scores.values()):
            raise ValueError('Invalid or incomplete tuning measurements')
        return dict(scores)

    decisions = {}
    for mode in workloads:
        keys = sorted(configs)
        screen = None
        if len(keys) > exhaustive_limit:
            screen = batch(mode, keys, 'screen')
            keys = [k for k in keys if screen[k] >= -tolerance_pct]
        scores = batch(mode, keys, 'full') if keys else {}
        order = sorted(keys, key=lambda k: (-scores[k], k))
        winner = order[0] if order and scores[order[0]] > min_gain_pct else None
        decisions[mode] = dict(screen=screen, scores=scores, order=order, winner=winner)
    return decisions
