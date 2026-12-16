"""Fixed-plan operator_resume A/B. Only --execute dispatches SCNet and H20 work."""
import argparse
from hashlib import sha256
from itertools import takewhile
import json
from pathlib import Path

from benchmarks.experiments.v014.audit import task_state
from operator_agent.execute.host_task_budget import _candidate_progress
from . import generate
from .p1 import MODEL, model, read, require, sha

HOOK = 'const view = planResume(exec, payload(result), resumed);'


def control(source):
    require(source.count(HOOK)==1, 'Unexpected resume hook')
    return source.replace(HOOK, 'const view = null;')


def check_view(view, raw):
    """Check the durable DSH binding and the facts needed for the next verification."""
    task, actual = raw['host_task'], view['host_task']
    keys = ('ok', 'workflow', 'resumed', 'run_dir', 'task_id', 'contract_hash', 'phase',
            'next_action', 'next_context', 'latest_completed_verification', 'selected_verification',
            'candidate', 'candidates_total', 'resume_scope', 'user_instruction_owner')
    binding = ('schema', 'task_id', 'contract_hash', 'run_dir', 'phase', 'policy_hash', 'terminal',
               'expired', 'deadline_epoch', 'remaining_s', 'limits', 'reserved', 'remaining_verifications',
               'remaining_exploration', 'remaining_final', 'can_reserve_exploration', 'can_reserve_final',
               'candidate_progress', 'selection', 'records_evidence')
    require(view.get('view')=='plan_resume'
            and all(view.get(k)==raw[k] for k in keys)
            and all(actual.get(k)==task[k] for k in binding)
            and actual['model_calls']==task['model_budget']['calls']
            and actual['model_tokens']==task['model_budget']['tokens'], 'Resume binding or budget drift')
    require(view['latest_candidate']==raw['candidates'][-1]
            and 'candidates' not in view and 'records' not in actual, 'Resume history drift')
    for candidate, reference in ((actual['best_candidate'], task['best_candidate']),
                                 (view['baseline'], task['baseline'])):
        require(candidate['source_hash']==reference['source_hash'] and candidate['round']==reference['round']
                and candidate['median_time_ms']==reference['performance']['median_time_ms'],
                'Resume selection drift')
    require(all(view['noise_band'][k]==task['noise_band'][k] for k in ('device', 'gpu_uuid', 'pct')),
            'Resume measurement window changed')


def audit_resume(work, arm, row):
    # Both arms keep the same generate and explore projections.
    generate.audit_generate(work, 'brief', row)
    folder, run = work/'part1', work/'run'
    path = folder/'resume.json'
    raw = read(path)
    task, state = raw['host_task'], task_state(run)
    policy = read(run/'host-task-policy.json')
    initial = state['records'][:1]
    progress = _candidate_progress(policy['candidate_plan'], initial)
    require(raw['resumed'] and raw['next_action']=='verify_candidate'
            and raw['run_dir']==task['run_dir']==str(run)
            and raw['task_id']==task['task_id']==state['task_id']
            and raw['contract_hash']==task['contract_hash']==row['contract']
            and task['policy_hash']==state['policy_hash'] and task['limits']==policy['limits']
            and task['reserved']==1 and task['remaining_exploration']==10 and task['remaining_final']==1
            and task['deadline_epoch']==state['started_epoch']+policy['limits']['wall_clock_s']
            and task['candidate_progress']==progress and task['noise_band']['gpu_uuid']==row['gpu']
            and raw['candidate']['source_hash']==row['rounds'][0]['source']
            and raw['next_context']==dict(backend='ssh', run_dir=str(run), verification_purpose='explore',
                    code_file=progress['next_candidate']['code_file'], stop_after='L3'),
            'Resume did not match the original task, start or next file')
    requests = [json.loads(line) for line in (folder/'requests.jsonl').read_text().splitlines()]
    # The terminal study also permits a batched capabilities call after resume.
    # audit_arm checks the allowed sequence and traffic accounts for both replies.
    item = requests[1]['tool_sizes'][0]
    require(item['projected']==(arm=='brief'), 'Unexpected resume exposure')
    if arm=='brief':
        events = model.harness.session_events(folder/'events')
        call = next(e for e in events if e.get('type')=='tool_call')
        result, = [e for e in events if e.get('type')=='tool_result' and e['callId']==call['callId']]
        wire = result['result'].encode()
        require(call['tool']=='mcp__operator__operator_resume' and result['status']=='completed'
                and not result.get('truncated') and sha256(wire).hexdigest()==item['sha256']
                and len(wire)==item['bytes'], 'Resume event and provider payload differ')
        check_view(json.loads(wire), raw)
    else:
        require(sha(path)==item['sha256'] and path.stat().st_size==item['bytes'], 'Full resume changed')
    row['raw_resume_bytes'] = path.stat().st_size
    row['resume_replays'] = len(requests)-2


def common_prefix(rows):
    """Expose costs up to the first different tool decision, without dropping later costs."""
    steps = [rows[arm]['sessions'][0]['steps'] for arm in generate.ARMS]
    matches = takewhile(lambda pair: pair[0]['tools']==pair[1]['tools'], zip(*steps))
    count = sum(1 for _ in matches)
    return dict(requests=count, last_tools=steps[0][count-1]['tools'] if count else [],
                tokens={arm: sum(x['totalTokens'] for x in trace[:count])
                        for arm, trace in zip(generate.ARMS, steps, strict=True)})


def report(root):
    rows = generate.paired_rows(root, control, audit_resume)
    return dict(phase='fixed_plan_resume', provider='scnet', model=MODEL, effort='low',
                common_tool_prefix=common_prefix(rows), tasks=dict(matmul=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--execute', type=int, help='H20 GPU index')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.execute is not None:
        generate.execute(root, args.execute, disable=control, capture_resume=True)
    else:
        print(json.dumps(report(root), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
