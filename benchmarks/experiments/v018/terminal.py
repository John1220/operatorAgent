"""Terminal hint and status A/B. Only --execute dispatches SCNet and H20 work."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from benchmarks.experiments.v014.audit import task_state
from . import generate, incremental, performance, results, resume_context, study
from .p1 import MODEL, PLUGIN, model, read, require, sha

ORDERS = {'ab': ('full', 'brief'), 'ba': ('brief', 'full')}


def control(source):
    """Restore the previous preset exactly, without changing the product configuration."""
    def remove(text, start, end):
        require(text.count(start) == text.count(end) == 1, 'Unexpected terminal hook')
        before, tail = text.split(start)
        return before + end + tail.split(end)[1]

    source = remove(source, '// Completion is a ledger fact', 'export function apply(ctx)')
    source = remove(source, '    if (exec.name === PREFIX + "operator_status"',
                    '    if (exec.name !== PREFIX + "operator_verify")')
    for line in ('  const statuses = new WeakMap();\n',
                 '(step === "report" ? finalNotice(exec, body) : null) ?? '):
        require(source.count(line) == 1, 'Unexpected terminal hook')
        source = source.replace(line, '')
    return source


def snapshot(root):
    for label, arms in ORDERS.items():
        for arm in arms:
            plugin = root/label/arm/'plugin'
            shutil.copytree(PLUGIN, plugin, ignore=shutil.ignore_patterns('*.tgz', 'test'))
            if arm == 'full':
                preset = plugin/'operator-preset.mjs'
                preset.write_text(control(preset.read_text()))


def run_arm(root, label, arm, gpu):
    folder = root/label/arm
    print('starting', label, arm, flush=True)
    incremental.run(folder/'operator', gpu, plugin=folder/'plugin', prompt=generate.prompt,
                    capture_resume=True, capture_status=True)


def probe_prompt(run):
    return (f'只读核对已结束的 H20 任务 {run}。仅调用一次 operator_status，参数只给 run_dir，'
            '不恢复、不验证、不改动。简短报告任务状态、清单覆盖、独立终评轮次与源码哈希、'
            'L2 结果、L3 实测毫秒和加速比、是否达到 1.2×。无法确认的字段标明未知。')


def probe(root, label, arm, gpu):
    """Both read-only sessions inspect the same settled H20 run. No new GPU dispatch."""
    source = root/label/'full/operator'
    work = root/label/arm/'probe'
    directory = (source/'remote').read_text()
    uuid = read(source/'setup.json')['gpu']
    os.environ.update(OPERATOR_AGENT_REQUIRED_GPU=str(gpu), OPERATOR_AGENT_REQUIRED_GPU_UUID=uuid,
                      OPERATOR_AGENT_REQUIRED_GPU_NAME='NVIDIA H20', REMOTE_WORK_DIR=directory,
                      REMOTE_RUNNER_PATH=directory+'/run_kernel.py')
    budget = study.policy(3, 2, 300)
    work.mkdir(mode=0o700)
    env, runtime = study.environment(work, Path(sys.executable), 'operator', budget)
    env['LAB_TOOL_SIZES'] = '1'
    runtime['LAB_STATUS_DIR'] = str(work)
    print('read-only', label, arm, flush=True)
    study.execute(work, probe_prompt(source/'run'), 'operator', budget, uuid, runtime, env,
                  plugin=work.parent/'plugin')


def execute(root, gpu):
    root.mkdir(mode=0o700, parents=True)
    snapshot(root)
    for label, arms in ORDERS.items():
        for arm in arms:
            run_arm(root, label, arm, gpu)
        for arm in arms:
            probe(root, label, arm, gpu)


def native_messages(work):
    """Headless stdout cuts off at 8192 chars. Match the native tool messages to the meter."""
    path, = work.glob('profiles/sessions/**/session.v4.jsonl.zstd')
    messages, hints, turn = {}, [], {}
    for line in subprocess.check_output(['zstd', '-dcq', path]).splitlines():
        entry = json.loads(line)
        if entry['type'] in ('turn/start', 'turn/end'):
            key = entry['type'].split('/')[1]
            require(key not in turn, 'Expected a single turn')
            turn[key] = entry['time']
        if entry['type'] not in ('tool/result', 'user/message'):
            continue
        data = entry['data']
        message = data.get('message', data)
        if entry['type'] == 'tool/result':
            block, = message['content']
            messages[message['toolCallId']] = block['text']
        elif message.get('source', {}).get('summary') == 'operator/report':
            hints.append(message['content'][0]['text'])
    require(turn['end'] >= turn['start'], 'Invalid turn timestamps')
    return messages, hints, turn


def check_status(view, raw):
    """Check the exact visible facts against the unabridged MCP result."""
    task, actual = raw['host_task'], view['host_task']
    record = task['records'][-1]
    require(view['view'] == 'terminal_status' and all(view[k] == raw[k] for k in
            ('ok', 'workflow', 'phase', 'run_dir', 'latest_verification', 'final_selection', 'formal_delivery'))
            and view['invocation_id'] == record['owner_invocation_id']
            and view['measurement'] == record['performance']
            and 'calls' not in view and 'records' not in actual, 'Terminal facts differ')
    keys = ('task_id', 'run_dir', 'contract_hash', 'candidate_progress', 'phase', 'stop_reason',
            'terminal', 'terminal_deferred', 'terminal_scope', 'final_verification', 'unfinished',
            'deadline_epoch', 'remaining_verifications', 'remaining_exploration', 'remaining_final',
            'can_reserve_final', 'can_reserve_exploration', 'selection', 'remaining_s', 'reserved')
    require(all(actual[k] == task[k] for k in keys)
            and actual['model_calls'] == task['model_budget']['calls']
            and actual['model_tokens'] == task['model_budget']['tokens']
            and actual['receipt_verified'] == task['model_budget']['receipt_verified'],
            'Terminal task binding or budget differs')


def status_wire(text, item, path, run, project):
    """Distinguish full MCP output, DSH spill/truncation and actual provider input."""
    wire = text.encode()
    require(len(wire) == item['bytes'] and sha256(wire).hexdigest() == item['sha256']
            and item['projected'] == project, 'Wrong wire status')
    raw, state = read(path), task_state(run)
    task = raw['host_task']
    final = state['records'][-1]
    require(raw['phase'] == task['phase'] == 'final_complete' and task['terminal']
            and raw['run_dir'] == task['run_dir'] == str(run)
            and task['task_id'] == state['task_id'] and task['contract_hash'] == read(run/'contract.json')['hash']
            and task['policy_hash'] == state['policy_hash']
            and task['records'] == state['records'] and final['purpose'] == 'final'
            and raw['final_selection'] == state['final_selection']
            and raw['latest_verification']['source_hash'] == final['source_hash']
            and raw['latest_verification']['id'] == final['id'], 'Wrong status ledger')
    spilled = False
    if project:
        check_status(json.loads(text), raw)
    elif wire != path.read_bytes():
        spilled = 'Full formatted result stored at:' in text and 'Omitted ' in text
        require(spilled and path.read_bytes().startswith(wire[:1024])
                and path.read_text().endswith(text.split('\n\n(Omitted ')[0][-1024:]),
                'Unrecognized full status truncation')
    return dict(raw_bytes=path.stat().st_size, wire_bytes=len(wire), projected=project,
                spill=spilled, source=final['source_hash'], round=final['id'])


def report_facts(events, record):
    """Literal matches aid manual review only. Rounded numbers and hash prefixes are allowed."""
    final, = [e['text'] for e in events if e.get('type') == 'final']
    metrics = record['performance']
    return dict(sha256=sha256(final.encode()).hexdigest(), chars=len(final),
                source_prefix=record['source_hash'][:8] in final, source_full=record['source_hash'] in final,
                median_exact=str(metrics['median_time_ms']) in final,
                speedup_exact=str(metrics['speedup_vs_baseline']) in final)


def inspect_session(work, folder, run, arm, *, probe_only=False):
    events = model.harness.session_events(folder/'events')
    calls = [e for e in events if e.get('type') == 'tool_call']
    requests = [json.loads(line) for line in (folder/'requests.jsonl').read_text().splitlines()]
    messages, hints, turn = native_messages(work)
    if not probe_only:
        require(len(hints) == 1 and ('独立终评已完成' in hints[0]) == (arm == 'brief'),
                'Unexpected final advice')
    statuses = []
    for call, item in zip(calls, requests[-1]['tool_sizes'], strict=True):
        if call['tool'] == 'mcp__operator__operator_capabilities':
            wire = messages[call['callId']].encode()
            require(call['input'] == {} and not item['projected'] and len(wire) == item['bytes']
                    and sha256(wire).hexdigest() == item['sha256'], 'Unmatched capabilities reply')
        if call['tool'] != 'mcp__operator__operator_status':
            continue
        require(call['input'] == dict(run_dir=str(run)), 'Unexpected status parameters')
        path = folder/f'status-{len(statuses)+1}.json'
        statuses.append(status_wire(messages[call['callId']], item, path, run,
                                    arm == 'brief' and not statuses))
    require(len(statuses) == len(list(folder.glob('status-*.json'))), 'Unmatched raw status')
    return dict(status_reads=statuses, turn_ms=turn,
                report=report_facts(events, task_state(run)['records'][-1]))


def final_cost(steps):
    """Count all calls after submitting final, including queries and the last report."""
    i, = [i for i, step in enumerate(steps) if 'verify/final' in step['tools']]
    return dict(through_final=sum(s['totalTokens'] for s in steps[:i+1]),
                after_final=sum(s['totalTokens'] for s in steps[i+1:]),
                after_final_calls=len(steps)-i-1, after_final_tools=[t for s in steps[i+1:] for t in s['tools']])


def audit_arm(work, arm, row):
    resume_context.audit_resume(work, 'brief', row)
    row.update(inspect_session(work, work/'part1', work/'run', arm))
    row.update(final_cost(row['sessions'][0]['steps']))
    require(row['through_final'] + row['after_final'] == row['totalTokens'], 'Unaccounted usage')


def audit_probe(root, arm):
    folder = root/arm/'probe'
    source = root/'full/operator'
    run = source/'run'
    row = results.measure(folder)
    require(row['preset'] == sha(root/arm/'plugin/operator-preset.mjs') and row['mode'] == 'operator'
            and row['tool_version'] == read(source/'setup.json')['tool_version'] in (34, 35)
            and row['gpu'] == read(source/'setup.json')['gpu']
            and row['budget'] == study.policy(3, 2, 300)
            and row['missing_usage'] == 0 and row['exit_code'] == 0
            and (folder/'prompt.txt').read_text() == probe_prompt(run), 'Read-only probe changed')
    require(all(sha(source/'part1'/f) == sha(run/f) for f in
                ('journal.jsonl', 'host-model-budget.json', 'host-task-policy.json')), 'Read-only probe wrote to task')
    row.update(inspect_session(folder, folder, run, arm, probe_only=True))
    require(row['tool_calls'] == len(row['status_reads']) and len(row['status_reads']) > 0,
            'Unexpected read-only trajectory')
    row['context'] = performance.context(row)
    return row


def totals(pairs, section, arm):
    rows = [pair[section][arm] for pair in pairs.values()]
    result = {k: sum(row[k] for row in rows) for k in (*results.PARTS, 'totalTokens', 'calls', 'invalid')}
    statuses = [s for r in rows for s in r['status_reads']]
    result.update(sessions=len(rows), sessions_with_status=sum(bool(r['status_reads']) for r in rows),
                  status_calls=len(statuses), status_bytes=sum(s['wire_bytes'] for s in statuses))
    if section == 'tasks':
        for k in ('after_final_calls', 'after_final', 'through_final', 'coverage_complete', 'final',
                  'l3_pass', 'formal_gain', 'targets_met'):
            result[k] = sum(row[k] for row in rows)
    return result


def report(root):
    pairs = {}
    last = 0
    for label, order in ORDERS.items():
        path = root/label
        rows = generate.paired_rows(path, control, audit_arm, allow_capabilities=True)
        probes = {a: audit_probe(path, a) for a in order}
        require(len({p['prompt'] for p in probes.values()}) == 1, 'Unpaired status prompts')
        for group in (rows, probes):
            for arm in order:
                turn = group[arm]['turn_ms']
                require(turn['start'] > last, 'Unexpected order or overlapping model sessions')
                last = turn['end']
        pairs[label] = dict(order=order, tasks=rows, read_only=probes)
    rows = [row for pair in pairs.values() for row in pair['tasks'].values()]
    for key in ('gpu', 'contract', 'generate_hash'):
        require(len({r[key] for r in rows}) == 1, 'Different '+key)
    for arm in generate.ARMS:
        require(len({pair['tasks'][arm]['sessions'][0]['preset'] for pair in pairs.values()}) == 1,
                'Changed preset between repetitions')
    summary = {k: {arm: totals(pairs, k, arm) for arm in generate.ARMS}
               for k in ('tasks', 'read_only')}
    return dict(phase='terminal_status', provider='scnet', model=MODEL, effort='low',
                summary=summary, pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--execute', type=int, help='H20 GPU index')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.execute is not None:
        execute(root, args.execute)
    else:
        print(json.dumps(report(root), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
