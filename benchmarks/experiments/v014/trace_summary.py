"""Summarize only the H13 single-request CUDA capture and paired NCU exports."""
import csv
import json
from pathlib import Path
import sqlite3
import sys

METRICS = ('dram__bytes_read.sum', 'dram__bytes_write.sum', 'lts__t_bytes.sum')


def counters(path, targets):
    with path.open() as stream:
        units, *rows = csv.DictReader(line for line in stream if line.startswith('"'))
    if any(units[key] != 'byte' for key in METRICS):
        raise ValueError('Expected NCU base units')
    for row, target in zip(rows, targets, strict=True):
        if target not in row['Kernel Name']:
            raise ValueError('Unexpected NCU kernel')
    return dict(kernels=len(rows), **{key: sum(int(row[key]) for row in rows) for key in METRICS})


def phase(rows):
    # Merge overlapping intervals across all streams. Omit leading/trailing host time.
    first = end = rows[0][0]
    idle = largest = 0
    for start, stop, _ in rows:
        gap = max(0, start - end)
        idle += gap
        largest = max(largest, gap)
        end = max(end, stop)
    names = [name for _, _, name in rows]
    return dict(kernels=len(rows), swiglu=names.count('_swiglu_kernel'),
                rmsnorm=names.count('_rmsnorm_kernel'), span_ns=end-first,
                internal_gap_ns=idle, max_gap_ns=largest)


def summarize(root):
    with sqlite3.connect((root/'trace.sqlite').resolve().as_uri()+'?mode=ro', uri=True) as db:
        sync = db.execute("""SELECT start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON r.nameId=s.id WHERE s.value LIKE 'cudaDeviceSynchronize%'
            ORDER BY start""").fetchall()
        kernels = db.execute("""SELECT start,end,value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName=s.id ORDER BY start""").fetchall()
    before, after, resume, done = sync
    pre = [r for r in kernels if before[1] <= r[0] and r[1] <= after[1]]
    dec = [r for r in kernels if resume[1] <= r[0] and r[1] <= done[1]]
    # Runtime.request concatenates generated token IDs after the final timing sync.
    tail = [r for r in kernels if r[0] >= done[1]]
    if (not pre or not dec or pre + dec + tail != kernels or len(tail) != 1
            or not tail[0][2].startswith('CatArrayBatchedCopy')):
        raise ValueError('Unexpected request boundaries')
    return dict(base=counters(root/'base.csv', ('silu_kernel', 'MulFunctor')),
                fusion=counters(root/'fusion.csv', ('_swiglu_kernel',)),
                prefill=phase(pre), decode=phase(dec), outside_timing=tail[0][2])


if __name__ == '__main__':
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
