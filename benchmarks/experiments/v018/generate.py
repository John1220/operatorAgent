"""Isolate fixed-plan generate presentation. Only --execute dispatches SCNet and H20."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

from benchmarks.experiments.v014.audit import task_state
from operator_agent.core.run_contract import digest
from operator_agent.execute.host_task_budget import _candidate_progress
from . import incremental
from .p1 import MODEL, PLUGIN, model, read, require, sha

ARMS = ('full', 'brief')
HOOK = 'const view = planGenerate(exec, payload(result), shown);'


def prompt(work, directory):
    return incremental.instruction(work, directory) + (
        '\n两组统一操作。恢复后先用 operator_context(phase=generate, backend=ssh) 读取一次任务事实，再开始实测。')


def control(source):
    require(source.count(HOOK)==1, 'Unexpected generate hook')
    return source.replace(HOOK, 'const view = null;')


def execute(root, gpu, *, disable=control, capture_resume=False):
    # Snapshot both arms before the first launch. No feature switch in the shipped preset.
    root.mkdir(mode=0o700, parents=True)
    for arm in ARMS:
        plugin = root/arm/'plugin'
        shutil.copytree(PLUGIN, plugin, ignore=shutil.ignore_patterns('*.tgz', 'test'))
        if arm == 'full':
            preset = plugin/'operator-preset.mjs'
            preset.write_text(disable(preset.read_text()))
    for arm in ARMS:
        print('start', arm, flush=True)
        incremental.run(root/arm/'operator', gpu, plugin=root/arm/'plugin', prompt=prompt,
                        capture_resume=capture_resume)


def check_brief(view, material, evidence, run, ledger):
    """Compare the provider-bound summary to the full on-disk context and pre-sweep ledger."""
    policy = read(run/'host-task-policy.json')
    task = view['host_task']
    require(view['view']=='plan_generate' and view['full_context_hash']==material['hash']
            and view['evidence']==str(evidence) and view['run_dir']==task['run_dir']==str(run)
            and task['task_id']==ledger['task_id']
            and task['contract_hash']==view['contract_hash']==material['contract_hash']
            and task['candidate_progress']==_candidate_progress(policy['candidate_plan'], ledger['records'][:1]),
            'Generate view lost its task binding or next candidate')
    expected = dict(material['authoritative'])
    expected['correctness_suite'] = {k:v for k,v in expected['correctness_suite'].items() if k!='cases'}
    require(view['context']==dict(phase='generate', contract_hash=material['contract_hash'],
            authoritative=expected, verification_policy=material['verification_policy'],
            rules=dict(anti_cheat=material['rules']['anti_cheat'])), 'Generated task facts differ')


def generate_delivery(steps, requests, events):
    """Match the first actual material by call ID. Charge rejected calls separately."""
    results = {e['callId']: e for e in events if e.get('type')=='tool_result'}
    calls = [e for e in events if e.get('type')=='tool_call']
    wire = requests[-1]['tool_sizes']
    require(len(calls)==len(wire), 'Missing tool response')
    grouped, deliveries = [], []
    index = 0
    for i, step in enumerate(steps):
        labels = []
        for label in step['tools']:
            call, item = calls[index], wire[index]
            index += 1
            if label=='context/generate':
                result = results[call['callId']]
                require(call['tool']=='mcp__operator__operator_context' and call['input']['phase']=='generate'
                        and call['input']['backend']=='ssh', 'Unexpected context call')
                if result['status']=='completed':
                    deliveries.append((i+1, item, result))
                else:
                    require(not item.get('generate'), 'Rejected call exposed context')
                    label += '/rejected'
            labels.append(label)
        grouped.append(dict(step, tools=labels))
    require(len(deliveries)==1, 'Expected one successful generate delivery')
    return incremental.traffic(grouped, requests), deliveries[0]


def audit_generate(work, arm, row):
    folder, run = work/'part1', work/'run'
    session, = row['sessions']
    require(session['preset']==sha(work.parent/'plugin/operator-preset.mjs')
            and session['steps'][1]['tools']==['context/generate']
            and row['contexts'].get('generate')==1, 'Unexpected preset or generate call sequence')
    evidence, = [p for p in (run/'contexts').glob('*.json') if read(p)['phase']=='generate']
    data = read(evidence)
    require(data['hash']==digest({k:v for k,v in data.items() if k!='hash'})
            and data['contract_hash']==row['contract'] and data['material_integrity']['complete']
            and not data['material_integrity']['truncated']
            and data['authoritative']['correctness_suite']['cases_total']==row['suite_size']
            and data['authoritative']['execution_backend']['name']=='ssh',
            'Incomplete generate material or changed evidence')
    events = model.harness.session_events(folder/'events')
    requests = [json.loads(line) for line in (folder/'requests.jsonl').read_text().splitlines()]
    row['traffic'], (first, item, result) = generate_delivery(session['steps'], requests, events)
    require(item['generate']==dict(hash=data['hash'], full=arm=='full')
            and item['projected']==(arm=='brief'), 'Wrong generate exposure')
    if arm=='brief':
        raw = result['result'].encode()
        require(not result.get('truncated') and len(raw)==item['bytes']
                and sha256(raw).hexdigest()==item['sha256'], 'Unverified generate response')
        check_brief(json.loads(raw), data, evidence, run, task_state(run))
    row['generate_hash'] = data['hash']
    row['first_with_generate'] = first+1
    row['tokens_before_generate'] = sum(step['totalTokens'] for step in session['steps'][:first])
    row['tokens_from_generate'] = row['totalTokens']-row['tokens_before_generate']


def paired_rows(root, disable, audit, *, allow_capabilities=False):
    os.environ['OPERATOR_AGENT_INSTALLED_PY312'] = '1'
    full, brief = (root/arm/'plugin' for arm in ARMS)
    def files(path):
        return {p.relative_to(path): sha(p) for p in path.rglob('*')
                if p.is_file() and p.name!='operator-preset.mjs'}
    require(files(full)==files(brief) and (full/'operator-preset.mjs').read_text()==
            disable((brief/'operator-preset.mjs').read_text()), 'Uncontrolled plugin difference')
    rows = {}
    for arm in ARMS:
        work = root/arm/'operator'
        rows[arm] = incremental.audit_arm(work, prompt=prompt, allow_capabilities=allow_capabilities)
        audit(work, arm, rows[arm])
    for key in ('gpu', 'contract', 'generate_hash'):
        require(len({r[key] for r in rows.values()})==1, 'Unpaired '+key)
    require(len({r['rounds'][0]['source'] for r in rows.values()})==1, 'Seed changed')
    return rows


def report(root):
    rows = paired_rows(root, control, audit_generate)
    return dict(phase='fixed_plan_generate', provider='scnet', model=MODEL, effort='low',
                tasks=dict(matmul=rows))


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
