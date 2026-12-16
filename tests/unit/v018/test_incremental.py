import json
import os
import subprocess

import pytest

from benchmarks.experiments.v018 import incremental
from benchmarks.experiments.v018.p1 import HERE, LIMIT, MODEL


def test_meter_counts_responses_and_chat_replies_without_recording_content(tmp_path):
    script = """
    globalThis.fetch = async () => {}
    require(process.argv[1])
    const body = {model: process.env.P1_MODEL, tools: [{name: 'mcp__operator__operator_verify'}],
        max_output_tokens: Number(process.env.P1_LIMIT), reasoning: {effort: 'low'}}
    const text = JSON.stringify({view:'candidate_progress', text:'内部材料'})
    for (const request of [
        {input:[{type:'function_call_output', output:text}]},
        {messages:[{role:'tool', content:text}]},
    ]) fetch('fake', {body:JSON.stringify({...body, ...request})})
    """
    subprocess.run(['node', '-e', script, str(HERE/'meter.cjs')], check=True, cwd=tmp_path,
                   env=dict(PATH=os.environ['PATH'], P1_MODEL=MODEL, P1_LIMIT=str(LIMIT),
                            P1_CALLS='2', LAB_TOOL_SIZES='1'))
    data = (tmp_path/'requests.jsonl').read_text()
    assert '内部材料' not in data
    a, b = map(json.loads, data.splitlines())
    assert a['tool_sizes'] == b['tool_sizes']
    item, = a['tool_sizes']
    assert item['projected'] and item['bytes'] == len('{"view":"candidate_progress","text":"内部材料"}'.encode())


def test_traffic_distinguishes_first_from_replay_even_with_identical_results():
    item = dict(bytes=51, projected=True, sha256='same')
    steps = [dict(tools=['verify/explore'] if n < 2 else [], inputTokens=100+n*20,
                  cacheReadTokens=5, cacheWriteTokens=0) for n in range(3)]
    requests = [dict(tool_sizes=[item]*n) for n in range(3)]
    assert incremental.traffic(steps, requests)['verify/explore'] == dict(
        first_bytes=102, replay_bytes=51, replies=2, projected=2, net_input_growth=40)
    requests[2]['tool_sizes'][0] = dict(item, sha256='replaced')
    with pytest.raises(ValueError, match='attribute'):
        incremental.traffic(steps, requests)


def test_evidence_rereads_exclude_generation_and_hypothesis_writes(tmp_path):
    context = dict(phase='optimize', candidate=dict(source_hash='s'), contract_hash='c',
                   feedback=dict(source_hash='s'), authoritative=dict(execution_backend=dict(name='ssh')))
    rounds = [dict(source='s', purpose='explore', verification_round=1)]
    path = tmp_path/'contexts'
    path.mkdir()
    for i, hypothesis in enumerate([None, 'larger tile', None]):
        experiment = dict(parent_verification_round=1, bottleneck_hypothesis=hypothesis)
        (path/f'{i}.json').write_text(json.dumps(dict(context, optimization=dict(experiment=experiment))))
    (path/'generate.json').write_text(json.dumps(dict(phase='generate')))
    (path/'repair.json').write_text(json.dumps(dict(context, phase='repair')))
    assert incremental.context_reads(tmp_path, rounds, 'c') == dict(
        verified_reads=3, repeated_reads=1, hypothesis_writes=1)
    with pytest.raises(ValueError, match='binding'):
        incremental.context_reads(tmp_path, rounds, 'wrong')


def test_projected_measurement_and_case_count_must_match():
    task = dict(task_id='t', candidate_progress={'completed': 2}, reserved=3,
                can_reserve_final=False, can_reserve_exploration=True)
    facts = dict(round=3, verification_purpose='explore', source_hash='s', contract_hash='c', backend='ssh',
                 evidence='result.json', levels={'L2': True, 'L3': False}, passed=False, validity='valid',
                 eligibility={'can_persist': True}, conflict={}, route={}, host_task=task)
    measurement = {'median_time_ms': 1.2}
    receipt = dict(facts, verdicts=[dict(level='L2', metrics=dict(correctness=dict(cases_total=15))),
                                  dict(level='L3', metrics=measurement)])
    view = dict(facts, view='candidate_progress', cases_passed=15, measurement=measurement)
    incremental.check_view(view, receipt)
    for bad in (dict(cases_passed=10), dict(measurement={'median_time_ms': 1.1}),
                dict(host_task=dict(task, can_reserve_final=True))):
        with pytest.raises(ValueError, match='Projected facts'):
            incremental.check_view(dict(view, **bad), receipt)
