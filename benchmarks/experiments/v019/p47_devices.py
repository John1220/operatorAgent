"""Audited P4.5 selection. Preserve every scan, including rejected and incomplete windows."""
from collections import Counter
import json
import time

from operator_agent.execute import gpu_lease, shared_gpu as gpu
from . import p3


def readings(scan, streaks, floor, exclude):
    rows, current = [], {}
    for index,(card,free,util) in sorted(scan.items()):
        reasons = []
        if index in exclude:
            reasons.append('excluded')
        if card.name != gpu.H20:
            reasons.append('model')
        if free < floor:
            reasons.append('memory')
        if util > 5:
            reasons.append('busy')
        current[card] = 0 if reasons else streaks.get(card,0)+1
        rows.append(dict(index=index,free_mib=free,util_pct=util,streak=current[card],
                         reasons=reasons,identity_changed=any(c.index==index and c!=card for c in streaks)))
    return rows,current


def select(folder, ssh, *, exclude=(), timeout=120):
    floor = gpu.minimum_mib(folder.name)
    start = gpu.monotonic()
    deadline = start + min(timeout,120)
    window, streaks = [], {}
    card = None
    error = 'gpu_no_window'
    folder.mkdir(mode=0o700,parents=True)
    with (folder/'scans.jsonl').open('x') as log:
        while (left := deadline-gpu.monotonic()) > 0:
            before = gpu.monotonic()
            entry = dict(epoch=time.time(), left_s=round(left,4), timeout_s=round(min(5,left),4))
            try:
                scan = gpu.scan(ssh,min(5,left))
            except gpu.Unavailable as exc:
                error = exc.reason
                entry.update(error=error, rows=[])
            else:
                window = (window+[scan])[-gpu.PAIR_SAMPLES:]
                rows,streaks = readings(scan,streaks,floor,exclude)
                ranked = gpu.rank(window,floor,exclude)
                held = []
                for candidate in ranked:
                    key = gpu_lease.machine_key(host=ssh.host,gpu_uuid=candidate.uuid)
                    if gpu_lease.machine_status(key):
                        held.append(candidate.index)
                    elif gpu.monotonic()<deadline:
                        card = candidate
                        error = None
                        break
                entry.update(rows=rows,ranked=[c.index for c in ranked],held=held)
            entry['elapsed_s'] = round(gpu.monotonic()-before,4)
            log.write(json.dumps(entry)+'\n')
            log.flush()
            if card or 'error' in entry or deadline-gpu.monotonic()<=5:
                break
            time.sleep(5)
    info = dict(index=card.index if card else None,error=error,exclude=list(exclude),
                seconds=round(gpu.monotonic()-start,3))
    if card:
        samples = [list(s[card.index][1:]) for s in window]
        p3.save(folder/'pin.json',dict(index=card.index,gpu=card.uuid))
        p3.save(folder/'device.json',dict(task=folder.name,index=card.index,gpu=card.uuid,
                                         minimum_mib=floor,samples=samples))
    p3.save(folder/'selection.json',info)
    return info


def summarize(scans):
    by_card = {}
    for entry in scans:
        for r in entry['rows']:
            by_card.setdefault(r['index'],[]).append(r)
    out = {}
    for i,rows in sorted(by_card.items()):
        counts = Counter(reason for row in rows for reason in row['reasons'])
        out[str(i)] = dict(n=len(rows),free_min=min(x['free_mib'] for x in rows),
            free_max=max(x['free_mib'] for x in rows),peak_util=max(x['util_pct'] for x in rows),
            quiet=sum(x['util_pct']<=5 for x in rows),longest=max(x['streak'] for x in rows),
            rejected=dict(counts),leased=sum(i in e.get('held',[]) for e in scans))
    return out
