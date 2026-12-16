import json
import os
import subprocess

import pytest

from benchmarks.experiments.v018 import generate
from benchmarks.experiments.v018.p1 import HERE, LIMIT, MODEL, PLUGIN


def test_generate_ablation_only_disables_the_projection():
    source = (PLUGIN/'operator-preset.mjs').read_text()
    controlled = generate.control(source)
    assert controlled.replace('const view = null;', generate.HOOK)==source
    with pytest.raises(ValueError, match='hook'):
        generate.control(controlled)


def test_generate_meter_distinguishes_full_and_brief_without_recording_material(tmp_path):
    script = """
    globalThis.fetch = async () => {}
    require(process.argv[1])
    const body = {model: process.env.P1_MODEL, tools: [{name: 'mcp__operator__operator_verify'}],
        max_output_tokens: Number(process.env.P1_LIMIT), reasoning: {effort: 'low'}}
    const task = {ok:true, workflow:'host'}
    const context = {phase:'generate', authoritative:{correctness_suite:{cases_total:1}}}
    const output = [
      {...task,context:{...context,hash:'fullhash',materials:{},rules:{generation_spec:{}},
          authoritative:{correctness_suite:{cases:[{id:'hidden-detail'}],cases_total:1}}}},
      {...task,context,view:'plan_generate',full_context_hash:'fullhash'},
    ]
    body.input = output.map(v => ({type:'function_call_output',output:JSON.stringify(v)}))
    fetch('fake',{body:JSON.stringify(body)})
    """
    subprocess.run(['node', '-e', script, str(HERE/'meter.cjs')], check=True, cwd=tmp_path,
                   env=dict(PATH=os.environ['PATH'], P1_MODEL=MODEL, P1_LIMIT=str(LIMIT),
                            P1_CALLS='1', LAB_TOOL_SIZES='1'))
    data = (tmp_path/'requests.jsonl').read_text()
    assert 'hidden-detail' not in data
    full, brief = json.loads(data)['tool_sizes']
    assert full['generate']==dict(hash='fullhash', full=True) and not full['projected']
    assert brief['generate']==dict(hash='fullhash', full=False) and brief['projected']


def test_generate_checker_requires_exact_contract_backend_and_plan(tmp_path):
    entry = dict(code_file='/tmp/next.py', source_hash='hash')
    policy = dict(candidate_plan=dict(level='L3', entries=[entry]))
    (tmp_path/'host-task-policy.json').write_text(json.dumps(policy))
    evidence = tmp_path/'generate.json'
    ledger = dict(task_id='t', records=[])
    facts = dict(task=dict(kernel_type='matmul'), contract=dict(min_speedup=1.2),
                 execution_backend=dict(name='ssh'), correctness_suite=dict(cases_total=15))
    data = dict(hash='h', contract_hash='c', verification_policy='policy',
                authoritative=dict(facts, correctness_suite=dict(cases_total=15, cases=[{}]*15)),
                rules=dict(anti_cheat={'policy':'guard'}, generation_spec={'text':'private'}))
    plan = dict(level='L3', total=1, completed=0, last_completed=None, remaining=1, next_candidate=entry)
    task = dict(task_id='t', run_dir=str(tmp_path), contract_hash='c', candidate_progress=plan)
    view = dict(view='plan_generate', full_context_hash='h', evidence=str(evidence), host_task=task,
                run_dir=str(tmp_path), contract_hash='c',
                context=dict(phase='generate', contract_hash='c', authoritative=facts,
                             verification_policy='policy', rules=dict(anti_cheat={'policy':'guard'})))
    generate.check_brief(view, data, evidence, tmp_path, ledger)
    for changes in (dict(contract_hash='d'), dict(host_task=dict(task, candidate_progress={})),
                    dict(context=dict(view['context'], authoritative=dict(facts, execution_backend={}))),
                    dict(context=dict(view['context'], authoritative=dict(facts, contract={}))),
                    dict(context=dict(view['context'], rules={})), dict(full_context_hash='other')):
        with pytest.raises(ValueError, match='binding|facts'):
            generate.check_brief(dict(view, **changes), data, evidence, tmp_path, ledger)


def test_count_rejected_generate_in_traffic_without_treating_it_as_an_exposure():
    labels = ['resume', 'context/generate', 'context/generate', 'verify/explore']
    steps = [dict(tools=[label] if label else [], inputTokens=100+i*20, cacheReadTokens=0,
                  cacheWriteTokens=0) for i,label in enumerate(labels+[None])]
    events, requests, history = [], [], []
    for i, label in enumerate(labels):
        requests.append(dict(tool_sizes=history.copy()))
        events.extend([dict(type='tool_call', callId=i, tool='mcp__operator__operator_'+label.split('/')[0],
                            input=dict(phase='generate', backend='ssh')),
                       dict(type='tool_result', callId=i, status='error' if i==1 else 'completed')])
        history.append(dict(sha256=str(i), bytes=100+i, projected=i==2))
    requests.append(dict(tool_sizes=history))
    groups, (first, item, result) = generate.generate_delivery(steps, requests, events)
    assert first==3 and item['projected'] and result['callId']==2
    assert groups['context/generate']['first_bytes']==102
    assert groups['context/generate']['replay_bytes']==102
    assert groups['context/generate/rejected']['replay_bytes']==202
    assert steps[1]['tools']==['context/generate']
    history[1]['generate'] = dict(hash='wrong')
    with pytest.raises(ValueError, match='Rejected call'):
        generate.generate_delivery(steps, requests, events)
