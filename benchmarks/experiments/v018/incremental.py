"""v0.18 fixed-plan comparison. Only --execute dispatches SCNet and H20 work."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

from benchmarks.experiments.v014.audit import task_state
from operator_agent.core.run_contract import code_hash
from operator_agent.execute.host_task_budget import _candidate_progress
from . import p4, performance, study, sweep
from .audit import PARTS, tokens
from .p1 import MODEL, PLUGIN, model, read, require, sha

ARMS = ('compact', 'operator')


def instruction(work, directory):
    return study.target(work, directory)+"""
请接续 FP16 4096³ MatMul 的固定清单实测。先 operator_resume 恢复原任务。起点已实测。
本次连续完成全部 10 个现成候选，按账本 candidate_progress.next_candidate.code_file 顺序，
逐个 operator_verify 同步实测到 L3，verification_purpose=explore。每份只测一次，不能提前结束。
这次只做固定文件对照，不改代码，不新增假设，不采集 profile。
清单完成后，按账本推荐源码独立终评一次到 L3，verification_purpose=final，可省略源码参数。
始终使用同一 SSH 主机和工作区。简要报告覆盖、推荐版、独立正确性及性能目标是否达成。"""


def run(work, index, *, plugin=PLUGIN, prompt=instruction, capture_resume=False, capture_status=False):
    mode = work.name
    budget = study.policy(48, 12, 5400)
    sources = [sweep.variant(*cfg) for cfg in sweep.CONFIGS]
    directory, gpu, env, runtime = p4.begin(work, 'matmul', mode, index, budget, candidate_sources=sources)
    folder = work/'part1'
    env['LAB_TOOL_SIZES'] = '1'
    if capture_resume:
        runtime['LAB_RESUME_RECEIPT'] = str(folder/'resume.json')
    if capture_status:
        runtime['LAB_STATUS_DIR'] = str(folder)
    study.execute(folder, prompt(work, directory), mode, budget, gpu, runtime, env, plugin=plugin)
    for name in ('journal.jsonl', 'host-model-budget.json', 'host-task-policy.json'):
        (folder/name).write_bytes((work/'run'/name).read_bytes())


def traffic(steps, requests):
    """Count bytes only from the wire. Verify exact replay, including order and multiplicity."""
    history, labels, groups = [], [], {}
    for i, (step, request) in enumerate(zip(steps, requests, strict=True)):
        sizes = request['tool_sizes']
        require(len(sizes) == len(labels) and sizes[:len(history)] == history,
                'Cannot attribute tool history after compaction or missing replies')
        for j, (name, item) in enumerate(zip(labels, sizes, strict=True)):
            stats = groups.setdefault(name, Counter(first_bytes=0, replay_bytes=0, replies=0, projected=0))
            if j < len(history):
                stats['replay_bytes'] += item['bytes']
            else:
                stats.update(first_bytes=item['bytes'], replies=1, projected=int(item['projected']))
        if i and len(steps[i-1]['tools']) == 1:
            # Includes reasoning history, notices and tool arguments. Not a tokenizer estimate.
            before = sum(steps[i-1][k] for k in PARTS[:-1])
            groups[labels[-1]]['net_input_growth'] += sum(step[k] for k in PARTS[:-1])-before
        history = sizes
        labels.extend(step['tools'])
    require(len(history) == len(labels), 'Missing model read after final tool')
    return {k: dict(v) for k, v in groups.items()}


def context_reads(run, rounds, contract):
    """Count rereads of the same verification separately from hypothesis registrations."""
    sources = {r['verification_round']: r['source'] for r in rounds if 'verification_round' in r}
    seen = set()
    stats = Counter(verified_reads=0, repeated_reads=0, hypothesis_writes=0)
    for path in run.glob('contexts/*.json'):
        data = read(path)
        phase = data['phase']
        if phase not in ('repair', 'optimize'):
            continue
        source = data['candidate']['source_hash']
        require(data['contract_hash'] == contract and data['feedback']['source_hash'] == source
                and data['authoritative']['execution_backend']['name'] == 'ssh', 'Context binding drift')
        experiment = (data.get('optimization') or {}).get('experiment') or {}
        if experiment.get('bottleneck_hypothesis'):
            stats['hypothesis_writes'] += 1
            continue
        # A fixed plan has distinct exploration hashes. A repair read has no experiment row.
        n = experiment.get('parent_verification_round')
        if n is None:
            matches = [r['verification_round'] for r in rounds if r['purpose']=='explore' and r['source']==source]
            require(len(matches)==1, 'Ambiguous context round')
            n = matches[0]
        require(sources.get(n) == source, 'Context round drift')
        key = (phase, n, source)
        stats['verified_reads'] += 1
        stats['repeated_reads'] += key in seen
        seen.add(key)
    return dict(stats)


def audit_receipts(run, records, events, requests, contract):
    """Match provider-visible outputs to raw receipts, progress and complete L2 evidence."""
    manifest = read(run/'host-task-policy.json')['candidate_plan']
    outputs = {e['callId']: e for e in events if e.get('type')=='tool_result'}
    calls = [e for e in events if e.get('type')=='tool_call']
    wire = requests[-1]['tool_sizes']
    verified = [(outputs[e['callId']], item) for e, item in zip(calls, wire, strict=True)
                if e['tool']=='mcp__operator__operator_verify' and outputs[e['callId']]['status']=='completed']
    progress, raw_bytes = [], 0
    for i, rec in enumerate(records):
        if rec['status'] != 'completed':
            continue
        result = read(run/'tool-calls'/rec['owner_invocation_id']/'result.json')
        raw = result['content'][0]['text']
        body = json.loads(raw)
        plan = body['host_task']['candidate_progress']
        require(body['source_hash']==rec['source_hash'] and body['contract_hash']==contract
                and plan==_candidate_progress(manifest, records[:i+1]), 'Wrong progress binding')
        progress.append(plan['completed'])
        if not i:  # The seed predates the model session.
            continue
        require(verified, 'Missing verify response')
        event, item = verified.pop(0)
        if rec['purpose']=='explore':
            raw_bytes += len(raw.encode())
        visible = raw
        if item['projected']:
            visible = event['result']
            require(not event.get('truncated') and rec['purpose']=='explore', 'Unexpected projection')
            check_view(json.loads(visible), body)
        require(item['sha256']==sha256(visible.encode()).hexdigest() and item['bytes']==len(visible.encode()),
                'Wire reply differs from the verified receipt')
    require(not verified, 'Unmatched verify response')
    return progress, raw_bytes


def check_view(view, body):
    metrics = {v['level']: v['metrics'] for v in body['verdicts']}
    keys = ('round', 'verification_purpose', 'source_hash', 'contract_hash', 'backend', 'evidence',
            'levels', 'passed', 'validity', 'eligibility', 'conflict', 'route')
    task_keys = ('task_id', 'candidate_progress', 'reserved', 'can_reserve_final', 'can_reserve_exploration')
    require(view['view']=='candidate_progress' and all(view[k]==body[k] for k in keys)
            and all(view['host_task'][k]==body['host_task'][k] for k in task_keys)
            and view['cases_passed']==metrics['L2']['correctness']['cases_total']
            and view['measurement']==metrics['L3'], 'Projected facts differ from the MCP receipt')


def audit_arm(work, *, prompt=instruction, allow_capabilities=False):
    folder, run = work/'part1', work/'run'
    row = performance.session_result(work, 5)
    session, = row['sessions']
    require(session['tool_version'] == read(work/'setup.json')['tool_version'] in (34, 35)
            and session['missing_usage']==0, 'Contract drift or unpriced dispatch')
    require((folder/'prompt.txt').read_text() == prompt(work, (work/'remote').read_text()),
            'Prompt differs from fixed-plan protocol')
    paths = [work/f'{i:02}.py' for i in range(1, len(sweep.CONFIGS)+1)]
    expected = [code_hash(sweep.variant(*cfg)) for cfg in sweep.CONFIGS]
    require([sha(path) for path in paths] == expected and read(run/'host-task-policy.json')['candidate_plan'] ==
            dict(level='L3', entries=[dict(code_file=str(p), source_hash=h)
                                      for p,h in zip(paths, expected, strict=True)]), 'Changed candidate plan')
    requests = [json.loads(line) for line in (folder/'requests.jsonl').read_text().splitlines()]
    steps = session['steps']
    first = steps[0]['tools']
    require((first == ['resume'] or (allow_capabilities and first == ['resume', 'capabilities']))
            and row['bound']==row['calls']-1, 'Unaccounted requests')
    for record, step in zip(read(run/'host-model-budget.json')['records'], steps[1:], strict=True):
        require(record['status']=='answered' and all(step[k]==v for k,v in tokens(record['usage']).items()),
                'Provider usage does not match bound request')
    row['traffic'] = traffic(steps, requests)
    row.update(context_reads(run, row['rounds'], row['contract']))
    events = model.harness.session_events(folder/'events')
    calls = [e['input'] for e in events if e.get('type')=='tool_call'
             and e['tool']=='mcp__operator__operator_verify']
    row['next_after_resume'] = bool(calls and calls[0].get('code_file') == str(paths[0]))
    row['final_attempts'] = sum(c.get('verification_purpose')=='final' for c in calls)
    row['sealed_final'] = row['final'] and row['selection']['reason']=='sealed_ledger_source'
    progress, row['raw_explore_bytes'] = audit_receipts(run, task_state(run)['records'], events,
                                                       requests, row['contract'])
    row['completed_by_receipt'] = progress
    row['coverage_complete'] = bool(row['fixed_order'] and progress[-1]==len(paths))
    row['finished'] = row['coverage_complete'] and row['final']
    row['targets_met'] = bool(row['finished'] and row['calls']<=15 and row['totalTokens']<800_000
                              and row['repeated_reads']==0)
    return row


def report(root):
    os.environ['OPERATOR_AGENT_INSTALLED_PY312'] = '1'
    rows = {arm: audit_arm(root/arm) for arm in ARMS}
    for key in ('gpu', 'contract'):
        require(len({r[key] for r in rows.values()}) == 1, 'Unpaired '+key)
    require(len({r['rounds'][0]['source'] for r in rows.values()}) == 1 and
            len({r['sessions'][0]['preset'] for r in rows.values()}) == 1, 'Seed or preset changed')
    return dict(phase='fixed_plan', provider='scnet', model=MODEL, effort='low', tasks=dict(matmul=rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--execute', type=int, help='H20 GPU index')
    args = p.parse_args()
    root = args.root.resolve()
    if args.execute is not None:
        for mode in ARMS:
            work = root/mode
            if (work/'part1/meta.json').is_file():
                require((work/'part1/requests.jsonl').exists(), 'Startup failed. Use a fresh root.')
            else:
                print('start', work, flush=True)
                run(work, args.execute)
    else:
        print(json.dumps(report(root), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
