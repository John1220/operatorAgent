"""Read bounded, inclusive NVTX summaries from an Nsight Systems SQLite export."""
import sqlite3
from contextlib import closing


def union_ns(intervals):
    total = end = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def analyze(path):
    if not 0 < path.stat().st_size <= 64 << 20:
        raise ValueError('invalid trace size')
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.row_factory = sqlite3.Row

        def rows(table, fields):
            columns = {x[1] for x in db.execute(f'pragma table_info({table})')}
            if not set(fields.split()) <= columns:
                return None
            return db.execute(f"select {','.join(fields.split())} from {table}")

        strings = rows('StringIds', 'id value')
        names = dict(strings or [])
        ranges = rows('NVTX_EVENTS', 'start end globalTid text textId')
        runtime = rows('CUPTI_ACTIVITY_KIND_RUNTIME', 'start end globalTid correlationId nameId')
        if ranges is None or runtime is None:
            raise ValueError('missing NVTX or CUDA API schema')
        events = []
        for r in ranges:
            name = r['text'] or names.get(r['textId'])
            if name in ('candidate', 'dy_copy', 'input_prepare', 'decoy') and r['end'] is not None:
                events.append((name, r))
        if len(events) > 32:
            raise ValueError('too many ranges')
        apis = list(runtime)
        activities = {}
        for kind, field in [('kernel', 'shortName'), ('memcpy', 'bytes'), ('memset', 'bytes')]:
            data = rows('CUPTI_ACTIVITY_KIND_' + kind.upper(),
                        'start end globalPid correlationId ' + field)
            if data is not None:
                activities[kind] = list(data)
        result = []
        for name, r in events:
            tid = r['globalTid']
            calls = [a for a in apis if a['globalTid'] == tid and
                     r['start'] <= a['start'] <= a['end'] <= r['end']]
            ids = {a['correlationId'] for a in calls if a['correlationId'] is not None}
            sync = [a['start'] - r['start'] for a in calls
                    if 'Synchronize' in names.get(a['nameId'], '')]
            sync_known = strings is not None and all(names.get(a['nameId']) for a in calls)
            item = dict(range=name, cpu_ns=r['end'] - r['start'],
                        sync_count=len(sync) if sync_known else None,
                        sync_offsets_ns=sync[:8] if sync_known else None, kernel_count=None, memcpy_count=None,
                        memset_count=None)
            spans = []
            for kind, data in activities.items():
                hits = [x for x in data if x['globalPid'] == (tid & ~0xffffff)
                        and x['correlationId'] in ids]
                spans.extend((x['start'], x['end']) for x in hits)
                item[kind + '_count'] = len(hits)
                if kind == 'kernel':
                    item['kernels'] = [(names.get(x['shortName']) or 'unknown')[:96] for x in hits[:8]]
                else:
                    item[kind + '_bytes'] = sum(x['bytes'] for x in hits)
            item.update(gpu_union_ns=union_ns(spans) if spans else None,
                        attribution='matched' if spans else 'unknown')
            result.append(item)
        return result
