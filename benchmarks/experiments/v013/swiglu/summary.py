"""Audit source selection and recompute five-way paired wall times."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from operator_agent.decide.workloads.qwen import validate_discovery, validate_counters

ARMS = ('base', 'projection', 'fusion', 'both', 'selective')


def summarize(model):
    if set(model['lengths']) != {'128', '1024', '4096'}:
        raise ValueError('Incomplete lengths')
    report = {}
    for length, data in model['lengths'].items():
        rows = data['pairs']
        if len(rows) != 10:
            raise ValueError('Incomplete crossover')
        for i, row in enumerate(rows):
            order = ARMS[i//2:] + ARMS[:i//2]
            if tuple(row) != order[::(-1)**i]:
                raise ValueError('Order mismatch')
            for v in row.values():
                if not all(math.isfinite(v[k]) and v[k] > 0 for k in ('prefill', 'decode', 'peak_mib')):
                    raise ValueError('Invalid sample')
        groups = report[length] = {}
        for arm in ARMS:
            result = groups[arm] = dict(peak_mib=max(r[arm]['peak_mib'] for r in rows))
            for phase in ('prefill', 'decode'):
                costs = [r[arm][phase] for r in rows]
                item = result[phase] = dict(ms=median(costs))
                for ref in ('base', 'projection'):
                    gains = [100*(1-r[arm][phase]/r[ref][phase]) for r in rows]
                    item[ref] = dict(pct=median(gains), wins=sum(x > 0 for x in gains))
    return report


def counters(folder):
    metrics = ['dram__bytes_read.sum', 'dram__bytes_write.sum', 'lts__t_bytes.sum']
    report = {}
    for arm, count in [('base', 2), ('fusion', 1)]:
        raw = (folder/(arm+'.csv')).read_bytes()
        table = csv.DictReader(line for line in raw.decode().splitlines() if line.startswith('"'))
        units = next(table)
        rows = list(table)
        if len(rows) != count or any(units[m] != 'byte' for m in metrics):
            raise ValueError('Unexpected NCU capture')
        report[arm] = dict(csv_sha256=hashlib.sha256(raw).hexdigest(),
                           kernels=[{k: row[k] for k in ['Kernel Name', *metrics]} for row in rows],
                           totals={k: sum(int(row[k]) for row in rows) for k in metrics})
    validate_counters(report)
    return report


def archive(work):
    events = [json.loads(line) for line in (work/'events').read_text().splitlines()]
    calls = [e for e in events if e['type'] == 'tool_call']
    results = {e['callId']: e for e in events if e['type'] == 'tool_result'}
    if events[-1]['type'] != 'final' or len(calls) != 2:
        raise ValueError('Missing DSH delivery')
    trials = []
    for call in calls:
        code = call['input']['code']
        sha = hashlib.sha256(code.encode()).hexdigest()
        trial = json.loads((work/sha/'dev.json').read_bytes())
        if (call['tool'] != 'mcp__operator__swiglu_verify' or results[call['callId']]['status'] != 'completed'
                or json.loads(results[call['callId']]['result']) != trial
                or sha != trial['source_hash'] or (work/sha/'kernel.py').read_bytes() != code.encode()):
            raise ValueError('Submission mismatch')
        trials.append(dict(code=code, verification=trial))
    text = next(e['text'] for e in reversed(events) if e['type'] == 'text')
    selected, = [t['verification']['source_hash'] for t in trials if t['verification']['source_hash'] in text]
    folder = work/selected
    final = json.loads((folder/'final.json').read_bytes())
    model = json.loads((folder/'model.json').read_bytes())
    if final['source_hash'] != selected or model['source_hash'] != selected or not final['ok']:
        raise ValueError('Selection drift')
    evidence = dict(selected=selected, trials=trials, captures=json.loads((work/'captures.json').read_bytes()),
                final=final, model=model, counters=counters(folder), summary=summarize(model))
    validate_discovery(evidence)
    return evidence


if __name__ == '__main__':
    print(json.dumps(archive(Path(sys.argv[1])), indent=2))
