"""Read-only P4.4 replay. Consume original receipts without dispatching SSH or models."""
import argparse
from collections import Counter
import json
from pathlib import Path

from benchmarks.experiments.v018.p1 import read, require, sha
from operator_agent.core.run_contract import digest
from operator_agent.execute import host_task_budget as hb, shared_gpu as gpu
from operator_agent.execute.backend_ownership import cleanup_state
from . import p3, p3_audit, p4, p44_audit, p44_devices, p44_rms

TARGET = p4.DOCS/'p45.json'


def ranks(samples, task, exclude=()):
    # P4.4 poll logs identify cards by index only. No historical UUID is inferred.
    windows = [{i: (gpu.Card(i, ''), free, util) for i, free, util in scan} for scan in samples]
    return [card.index for card in gpu.rank(windows, gpu.minimum_mib(task), exclude)]


def placement(root, history):
    rows = [list(map(int, line.split(','))) for line in
            (root.parent/'p44-devices.csv').read_text().splitlines()[:32*8]]
    require(digest(rows) == read(p44_devices.TARGET)['samples'], 'Wrong placement window')
    samples = [[row[1:] for row in rows[i:i+8]] for i in range(0, len(rows), 8)]
    result = []
    for task, (_, index) in p44_devices.REMAINING.items():
        recent = samples[-gpu.PAIR_SAMPLES:]
        result.append(dict(task=task, stage='reassignment', original=index,
                           minimum_free_mib=min(scan[index][1] for scan in recent),
                           eligible=ranks(recent, task)))
    devices = [(f'startup-{i}', read(path)) for i, path in enumerate(
        sorted(root.parent.glob('p44-startup-*/device.json')), 1)]
    devices.extend((f'pair-{pair}', d) for pair, d in history['placements'].items())
    for stage, d in devices:
        result.append(dict(task='rmsnorm', stage=stage, original=d['gpu_index'],
                           eligible=ranks(d['samples'], 'rmsnorm', [4])))
    return result


def prior_pressure(logs, index, epoch, floor):
    # Integer wall timestamps. Never include a concurrent second, a later L3 sample,
    # or a discontinuous scan from a different recording.
    for log in logs:
        rows = [r for r in log if r[1] == index and r[0] < int(epoch)][-gpu.VERIFY_SAMPLES:]
        if (len(rows) == gpu.VERIFY_SAMPLES and epoch - rows[-1][0] <= 7
                and all(4 <= b[0]-a[0] <= 7 for a, b in zip(rows, rows[1:]))):
            return 'pressure' if any(gpu.pressure(f,u,floor) for _,_,f,u in rows) else 'quiet'
    return 'unobserved'


def replay_run(run, task, name, logs):
    state = p3_audit.task_state(run)
    band = hb._noise_band(run)
    limit = read(run/hb.POLICY)['limits']['wall_clock_s']
    rows = []
    for record in state['records']:
        owner = record['owner_invocation_id']
        directory = run/'tool-calls'/owner
        execution = cleanup_state(directory, owner)
        result = read(run/f"verify-{record['id']}"/'result.json')
        reply = json.loads(read(directory/'result.json')['content'][0]['text'])
        require(result['source_hash'] == record['source_hash'] == reply['source_hash']
                and result['round'] == reply['round'] == record['id']
                and reply['invocation_id'] == owner, 'Unbound verification')
        if execution == 'not_started':
            require(not any(directory.glob('owned-session-ready-*')), 'Conflicting runner evidence')
        issue = gpu.diagnostic(result, execution)
        compact = gpu.diagnostic(reply, execution)
        if issue != compact:
            require(issue == 'cuda_oom' and compact is None, 'Unexpected fault projection drift')
        if not issue:
            require(result['validity']=='valid' and result['levels']['L2']
                    and execution=='quiescent', 'Unclassified outcome')
        epoch = record['reserved_epoch']
        purpose = 'seed' if record['id']==1 else record['purpose']
        elapsed = max(epoch - state['started_epoch'],
                      record['reserved_monotonic'] - state['started_monotonic'])
        remaining = min(limit-elapsed, band['created_epoch']+hb.WINDOW_SPAN_S-epoch)
        margin = remaining - gpu.FINAL_SECONDS - (0 if purpose=='final' else gpu.VERIFY_SECONDS)
        rows.append(dict(slot=f'{task}/{name}', n=record['id'], purpose=purpose,
                         event=issue or 'clean_timing', slack_s=int(margin),
                         **({'missing_in_short_reply':True} if issue != compact else {}),
                         prior=prior_pressure(logs, band['gpu_index'], epoch, gpu.minimum_mib(task))))
    return rows


def replay(root):
    original = p44_audit.audit(root)
    require(original == read(p44_audit.TARGET), 'P4.4 result drift')
    paths = [root.parent/f'p44-{name}.csv' for name in ('devices', 'room')]
    logs = [[list(map(int, line.split(','))) for line in p.read_text().splitlines()] for p in paths]
    slots, startup = [], []
    for task, group in original['tasks'].items():
        for name, slot in group['slots'].items():
            pair = int(name[0])
            if task == 'attention':
                folder = root.parent/('p44-02' if pair <= 2 else 'p44-03')
            else:
                folder = root if pair == 1 else p44_rms.location(root, pair)
            rows = replay_run(folder/task/name/'run', task, name, logs)
            require(len(rows) == len(slot['rounds']), 'Missing model verification')
            slots.extend(rows)
    startup_dirs = [root, root.parent/'p44-03', *sorted(root.parent.glob('p44-startup-*'))]
    for i, (folder, loss) in enumerate(zip(startup_dirs, original['startup_losses']), 1):
        task, name = loss['task'], loss['name']
        run = folder/task/name/'run'
        require(sha(run/'verify-1/result.json') == loss['source_receipt'], 'Wrong startup slot')
        startup.extend(replay_run(run, task, f'{name}/startup-{i}', logs))
    require(len(startup) == len(startup_dirs) == len(original['startup_losses']), 'Startup drift')
    rows = slots + startup
    totals = {arm: dict(V=g['V'], E=g['E'], G=g['G'], calls=g['costs']['calls'],
                        tokens=g['costs']['totalTokens']) for arm, g in original['groups'].items()}
    return dict(schema='operator-search-p45-replay-v1', history=digest(original),
                logs={p.name:sha(p) for p in paths}, actual=totals,
                selection=placement(root, original),
                refusal_windows=sum(len(p['windows']) for p in original['preflight_delays']),
                sessions=dict(Counter(r['event'] for r in slots)),
                startup=dict(Counter(r['event'] for r in startup)),
                observations=dict(Counter(r['prior'] for r in rows)), reservations=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    data = replay(args.root.resolve())
    if args.write:
        p3.save(TARGET, data)
    require(data == read(TARGET), 'P4.5 replay drift')
    print(json.dumps({k:v for k,v in data.items() if k != 'reservations'}, indent=2))
