"""Compare source-bound NCU observations separately from independent L3 timing."""
from __future__ import annotations

import math

from .measurement import Validity, verdict


RANGE_FIELDS = ('dram_read_bytes', 'dram_write_bytes')
LAUNCH_FIELDS = (
    'grid_blocks', 'block_threads', 'sm_count', 'registers_per_thread',
    'shared_memory_bytes_per_block', 'registers_limit_blocks_per_sm',
    'shared_memory_limit_blocks_per_sm', 'occupancy_limit_blocks_per_sm',
    'warps_pct', 'long_scoreboard_pct', 'l2_hit_pct', 'l2_read_bytes', 'l2_write_bytes',
    'sm_throughput_pct', 'dram_throughput_pct', 'tensor_active_pct',
    'local_load_sectors', 'local_store_sectors',
)


def _identity(receipt):
    case = receipt.get('case') or {}
    gpu = receipt.get('gpu') or {}
    ncu = receipt.get('ncu') or {}
    env = ncu.get('environment') or {}
    return dict(contract_hash=receipt.get('contract_hash'), case_digest=case.get('digest'),
                case_index=case.get('index'), gpu_uuid=gpu.get('uuid'), gpu_index=gpu.get('index'),
                **{key: env.get(key) for key in ('host', 'port', 'uid', 'driver', 'cuda', 'torch', 'triton')},
                **{key: ncu.get(key) for key in ('version', 'metric_group', 'metrics', 'units',
                                                'replay', 'cache_control', 'clock_control', 'nvtx_range')})


def _valid(key, value):
    return (type(value) in (float, int) and math.isfinite(value) and value >= 0
            and (not key.endswith('_pct') or value <= 100))


def compare_profiles(parent, child, prediction=None):
    """Use only like-for-like counters. Never align ambiguous launches by position."""
    left, right = _identity(parent), _identity(child)
    reasons = []
    for key, a in left.items():
        b = right[key]
        if a in (None, '', []) or b in (None, '', []):
            reasons.append(key + '_missing')
        elif a != b:
            reasons.append(key + '_mismatch')
    for receipt in (parent, child):
        if (receipt.get('range_ok') is not True or receipt.get('decoy_seen') is not False
                or (receipt.get('reexport') or {}).get('match') is not True
                or not receipt.get('launches')):
            reasons.append('capture_not_verified')
            break
    result = dict(comparable=not reasons, reasons=reasons, delta=None,
                  prediction=prediction, hypothesis='insufficient_evidence')
    if reasons:
        return result

    delta, skipped = {}, []

    def add(fields, before, after):
        for key in fields:
            a, b = before.get(key), after.get(key)
            if not _valid(key, a) or not _valid(key, b):
                skipped.append(key)
                continue
            delta[key] = dict(before=a, after=b, change=round(b - a, 6),
                              relative_pct=round(100 * (b - a) / a, 6) if a else None)

    add(RANGE_FIELDS, parent['totals'], child['totals'])
    a, b = parent['launches'], child['launches']
    if len(a) == len(b) == 1 and a[0].get('kernel') and a[0]['kernel'] == b[0].get('kernel'):
        result['scope'] = 'single_kernel'
        add(LAUNCH_FIELDS, a[0], b[0])
    else:
        result['scope'] = 'range_totals_only'
    if not delta:
        result.update(comparable=False, reasons=['no_valid_metrics'])
        return result
    result.update(delta=delta, unavailable=skipped)
    if prediction:
        observation = delta.get(prediction['metric'])
        if observation and observation['change']:
            upwards = observation['change'] > 0
            agrees = upwards == (prediction['direction'] == 'increase')
            result['hypothesis'] = 'supported' if agrees else 'contradicted'
    return result


def independent_outcome(comparison, before, after):
    """L3 compares throughput for the same workload, never replay durations."""
    if (not comparison.get('parent_comparable')
            or any(row.get('measurement_validity') != 'valid'
                   or row.get('measurement_can_gate') is not True
                   or not _valid('median', row.get('median_time_ms'))
                   or not row['median_time_ms'] for row in (before, after))):
        return dict(outcome='inconclusive', latency_reduction_pct=None)
    a, b = before['median_time_ms'], after['median_time_ms']
    decision, _, band = verdict(1 / b, 1 / a, Validity.VALID)
    return dict(outcome=decision.value, latency_reduction_pct=round(100 * (a - b) / a, 6),
                throughput_band_pct=100 * band, parent_ms=a, child_ms=b)
