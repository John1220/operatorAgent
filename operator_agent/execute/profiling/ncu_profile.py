"""Parse an NCU raw CSV export and summarize the facts a profile receipt keeps.

The exporter (`ncu --csv --page raw`) prints application stdout and `==PROF==`
progress lines before the real header; the only reliable anchor is the row whose
first cell is `ID`. Units are read from the row under that header (the raw page
uses byte/ns, a re-export auto-scales to Mbyte/us), so the same parser handles
both. Values are normalized to bytes and nanoseconds.
"""
from __future__ import annotations

import csv
import hashlib
import json
import io
import math
import re


RAW_PROTOCOL = 'ncu-raw-csv-v1'
METRICS = (
    'dram__bytes_read.sum', 'dram__bytes_write.sum',
    'lts__t_sectors_op_read.sum', 'lts__t_sectors_op_write.sum',
    'lts__t_sector_hit_rate.pct',
    'sm__warps_active.avg.pct_of_peak_sustained_active',
    'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct',
    'gpu__time_duration.sum', 'launch__grid_size', 'launch__block_size', 'launch__sm_count',
    'launch__registers_per_thread', 'launch__shared_mem_per_block',
    'launch__occupancy_limit_registers', 'launch__occupancy_limit_shared_mem',
    'launch__occupancy_limit_warps', 'launch__occupancy_limit_blocks',
    'launch__occupancy_limit_barriers',
)
EXTRA_METRICS = {
    'sm_throughput_pct': 'sm__throughput.avg.pct_of_peak_sustained_elapsed',
    'dram_throughput_pct': 'dram__throughput.avg.pct_of_peak_sustained_elapsed',
    'tensor_active_pct': 'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed',
    'local_load_sectors': 'l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum',
    'local_store_sectors': 'l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum',
}
METRIC_GROUPS = {'basic': METRICS, 'extended': METRICS + tuple(EXTRA_METRICS.values())}
LAUNCH_COUNTS = {'grid_blocks': 'launch__grid_size', 'block_threads': 'launch__block_size',
                 'sm_count': 'launch__sm_count'}
_BYTES = {'byte': 1.0, 'Kbyte': 1e3, 'Mbyte': 1e6, 'Gbyte': 1e9, 'Tbyte': 1e12}
_TIME = {'ns': 1.0, 'us': 1e3, 'ms': 1e6, 's': 1e9}
_DECOY = ('vectorized_elementwise_kernel', 'elementwise_kernel')


class NcuReportError(ValueError):
    def __init__(self, code, detail=None):
        self.code = code
        self.detail = detail or code
        super().__init__(self.detail)


def _number(value):
    text = (value or '').replace(',', '').strip()
    return float(text) if text else None


def _scaled(value, unit, table):
    if value is None:
        return None
    if unit not in table:
        raise NcuReportError('unknown_unit', f'unknown unit {unit!r}')
    return value * table[unit]


def _base_unit(unit):
    """``byte/block`` and ``Kbyte/block`` both scale as bytes."""
    return (unit or '').split('/', 1)[0].strip()


def _integer(value):
    if value is None:
        return None
    rounded = round(value)
    return int(rounded) if math.isclose(value, rounded, rel_tol=0.0, abs_tol=1e-9) else value


def parse_raw_csv(text, *, metric_group="basic"):
    """Return one dict per profiled launch, values in bytes/ns/percent/sectors."""
    rows = list(csv.reader(io.StringIO(text)))
    start = next((index for index, row in enumerate(rows)
                  if row and row[0].strip() == 'ID'), None)
    if start is None:
        raise NcuReportError('no_header', 'no ID header row in the NCU CSV')
    header = rows[start]
    units = rows[start + 1] if start + 1 < len(rows) else []
    columns = {name: index for index, name in enumerate(header)}

    def cell(row, name):
        index = columns.get(name)
        return row[index] if index is not None and index < len(row) else ''

    requested = METRIC_GROUPS[metric_group]

    def value(row, name):
        raw = cell(row, name)
        try:
            number = _number(raw)
        except ValueError:
            number = None
        label = unit(name)
        issue = None
        if number is None:
            issue = 'missing_or_unsupported'
        elif not math.isfinite(number) or number < 0:
            issue = 'invalid_number'
        elif '.pct' in name:
            if label != '%':
                issue = 'unknown_unit'
            elif number > 100:
                issue = 'out_of_range'
        elif 'sectors' in name and label != 'sector':
            issue = 'unknown_unit'
        elif name in ('launch__grid_size', 'launch__block_size') and label:
            issue = 'unknown_unit'
        elif name == 'launch__sm_count' and label != 'SM':
            issue = 'unknown_unit'
        elif name in LAUNCH_COUNTS.values() and (number == 0 or not number.is_integer()):
            issue = 'invalid_count'
        elif name.startswith('launch__occupancy_limit') and label != 'block':
            issue = 'unknown_unit'
        elif name == 'launch__registers_per_thread' and label != 'register/thread':
            issue = 'unknown_unit'
        if issue:
            invalid[name] = dict(reason=issue, raw=raw, unit=label)
            return None
        return number

    def unit(name):
        index = columns.get(name)
        return units[index] if index is not None and index < len(units) else ''

    range_index = next((index for index, name in enumerate(header)
                        if 'Push/Pop_Range' in name), None)
    launches = []
    for row in rows[start + 2:]:
        if not row or not row[0].strip().isdigit():
            continue
        invalid = {}
        counts = {key: _integer(value(row, source)) for key, source in LAUNCH_COUNTS.items()}
        extra = ({key: value(row, source) for key, source in EXTRA_METRICS.items()}
                 if metric_group == 'extended' else {})
        duration = _scaled(value(row, 'gpu__time_duration.sum'),
                           unit('gpu__time_duration.sum'), _TIME)
        read = _scaled(value(row, 'dram__bytes_read.sum'),
                       unit('dram__bytes_read.sum'), _BYTES)
        write = _scaled(value(row, 'dram__bytes_write.sum'),
                        unit('dram__bytes_write.sum'), _BYTES)
        l2_read_sectors = value(row, 'lts__t_sectors_op_read.sum')
        l2_write_sectors = value(row, 'lts__t_sectors_op_write.sum')
        limits = {
            'registers': _integer(value(row, 'launch__occupancy_limit_registers')),
            'shared_memory': _integer(value(row, 'launch__occupancy_limit_shared_mem')),
            'warps': _integer(value(row, 'launch__occupancy_limit_warps')),
            'blocks': _integer(value(row, 'launch__occupancy_limit_blocks')),
            'barriers': _integer(value(row, 'launch__occupancy_limit_barriers')),
        }
        bounded = [v for v in limits.values() if v is not None]
        shared_bytes = _scaled(
            value(row, 'launch__shared_mem_per_block'),
            _base_unit(unit('launch__shared_mem_per_block')), _BYTES)
        launches.append(dict(
            **counts, **extra, invalid_metrics=invalid,
            raw_metrics={key: dict(value=cell(row, key), unit=unit(key)) for key in requested},
            kernel=cell(row, 'Kernel Name').strip(),
            grid=cell(row, 'Grid Size').strip(),
            block=cell(row, 'Block Size').strip(),
            stream=cell(row, 'Stream').strip(),
            duration_ns=duration,
            duration_ms=(duration / 1e6 if duration is not None else None),
            dram_read_bytes=read,
            dram_write_bytes=write,
            l2_read_sectors=l2_read_sectors,
            l2_write_sectors=l2_write_sectors,
            l2_read_bytes=(l2_read_sectors * 32 if l2_read_sectors is not None else None),
            l2_write_bytes=(l2_write_sectors * 32 if l2_write_sectors is not None else None),
            l2_hit_pct=value(row, 'lts__t_sector_hit_rate.pct'),
            warps_pct=value(row, 'sm__warps_active.avg.pct_of_peak_sustained_active'),
            long_scoreboard_pct=value(
                row, 'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct'),
            registers_per_thread=_integer(value(row, 'launch__registers_per_thread')),
            shared_memory_bytes_per_block=shared_bytes,
            registers_limit_blocks_per_sm=limits['registers'],
            shared_memory_limit_blocks_per_sm=limits['shared_memory'],
            warps_limit_blocks_per_sm=limits['warps'],
            block_limit_blocks_per_sm=limits['blocks'],
            barriers_limit_blocks_per_sm=limits['barriers'],
            occupancy_limit_blocks_per_sm=min(bounded) if len(bounded) == len(limits) else None,
            resource_limits_blocks_per_sm=limits,
            nvtx=(row[range_index] if range_index is not None
                  and range_index < len(row) else ''),
        ))
    if not launches:
        raise NcuReportError('no_launches', 'the NCU export has no kernel rows')
    return launches


def summarize(launches, *, range_name='candidate', logical_bytes=None):
    in_range = [row for row in launches if re.search(
        r'(?:^|[":])' + re.escape(range_name) + r'(?=[:"]|$)', row.get('nvtx') or '')]
    decoy = [row for row in launches
             if any(marker in row['kernel'] for marker in _DECOY)]

    def total(field):
        values = [row[field] for row in launches]
        return sum(values) if values and None not in values else None

    total_read = total('dram_read_bytes')
    total_write = total('dram_write_bytes')
    total_ns = total('duration_ns')
    totals = dict(dram_read_bytes=total_read, dram_write_bytes=total_write,
                  duration_ns=total_ns, duration_ms=total_ns / 1e6 if total_ns is not None else None,
                  launches=len(launches))
    if logical_bytes and None not in (total_read, total_write):
        totals['logical_bytes'] = logical_bytes
        totals['dram_read_x_logical'] = total_read / logical_bytes
        totals['dram_write_x_logical'] = total_write / logical_bytes
    return dict(range_name=range_name, launches=launches, totals=totals,
                in_range=len(in_range), decoy_seen=bool(decoy),
                decoy_kernels=[row['kernel'] for row in decoy],
                range_ok=len(in_range) == len(launches))


def compare(original, reexport, *, rel_tol=1e-9, abs_tol=1.0):
    """The same report re-exported must reproduce kernel names, bytes and time."""
    if len(original) != len(reexport):
        return dict(match=False, reasons=[
            f'launch count {len(original)} != {len(reexport)}'])
    reasons = []
    for index, (left, right) in enumerate(zip(original, reexport)):
        if left['kernel'] != right['kernel']:
            reasons.append(f'{index}: kernel {left["kernel"]!r} != {right["kernel"]!r}')
        for key in ('dram_read_bytes', 'dram_write_bytes', 'duration_ns',
                    'l2_read_bytes', 'l2_write_bytes'):
            a, b = left.get(key), right.get(key)
            if a is None or b is None or not math.isclose(
                    a, b, rel_tol=rel_tol, abs_tol=abs_tol):
                reasons.append(f'{index}: {key} {a} != {b}')
        for key in (*LAUNCH_COUNTS, *EXTRA_METRICS, 'l2_hit_pct', 'warps_pct', 'long_scoreboard_pct'):
            a, b = left.get(key), right.get(key)
            if a is None and b is None:
                continue
            if a is None or b is None or not math.isclose(
                    a, b, rel_tol=rel_tol, abs_tol=0.01 if key.endswith('_pct') else 0.0):
                reasons.append(f'{index}: {key} {a} != {b}')
        for key in ('registers_per_thread', 'shared_memory_bytes_per_block',
                    'registers_limit_blocks_per_sm', 'shared_memory_limit_blocks_per_sm',
                    'warps_limit_blocks_per_sm', 'block_limit_blocks_per_sm',
                    'barriers_limit_blocks_per_sm', 'occupancy_limit_blocks_per_sm'):
            a, b = left.get(key), right.get(key)
            if a is None and b is None:
                continue
            if a is None or b is None or not math.isclose(
                    a, b, rel_tol=rel_tol, abs_tol=0.0):
                reasons.append(f'{index}: {key} {a} != {b}')
    return dict(match=not reasons, reasons=reasons)


def cache_conditions(metrics=None, baseline_performance=None):
    """Label the profile replay and the independent final-timing cache regimes."""
    metrics = metrics or {}
    perf = baseline_performance or {}
    flush = perf.get('l2_flush_bytes')
    if flush is None:
        flush = metrics.get('l2_flush_bytes')
    channel = perf.get('timing_channel') or metrics.get('timing_channel')
    protocol = perf.get('timing_protocol') or metrics.get('timing_protocol')
    return dict(
        profile=dict(
            replay='kernel', cache_control='none', clock_control='none',
            note='NCU kernel replay with uncontrolled GPU caches/clocks; '
                 'not directly comparable to final L3'),
        final=dict(
            timing_channel=channel, timing_protocol=protocol,
            l2_flush_bytes=flush,
            source='baseline.json' if perf else 'l3-metrics',
            note=('independent L3 production timing; L2 flushed per run'
                  if flush is not None else
                  'independent L3 production timing; L2 flush not in receipt')),
    )


def capture_capability(receipt):
    """Project an observed capability from the task's sealed report, never grant future access."""
    ncu = receipt.get('ncu') or {}
    environment = ncu.get('environment')
    device = (receipt.get('gpu') or {}).get('uuid')
    if (not isinstance(environment, dict) or not device or not ncu.get('version')
            or not all(environment.get(k) for k in ('host', 'port', 'uid', 'driver'))):
        return dict(status='unconfirmed')
    identity = [environment, device, ncu['version'], ncu.get('path'), ncu.get('metrics')]
    invalid = sorted({key for row in receipt['launches'] for key in row.get('invalid_metrics', {})})
    return dict(scope_hash=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                status='partial' if invalid else 'observed', executable=ncu.get('path'),
                started=True, range_ok=receipt.get('range_ok'), unavailable=invalid,
                reexport_match=(receipt.get('reexport') or {}).get('match'))
