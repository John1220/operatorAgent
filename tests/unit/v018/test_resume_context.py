import io
import json
import os
import subprocess
from copy import deepcopy
from hashlib import sha256

import pytest

from benchmarks.experiments.v018 import resume_context as experiment
from benchmarks.experiments.v018.p1 import HERE, LIMIT, MODEL, PLUGIN
from benchmarks.experiments.v018.transport import ResumeRecorder


def test_control_only_disables_resume():
    source = (PLUGIN/'operator-preset.mjs').read_text()
    control = experiment.control(source)
    assert control.replace('const view = null;', experiment.HOOK)==source
    assert 'const view = planGenerate(' in control and 'const receipt = planReceipt(' in control
    with pytest.raises(ValueError, match='hook'):
        experiment.control(control)


def test_prefix_stops_before_a_status_read_and_keeps_end_to_end_costs():
    def row(tools):
        steps = [dict(tools=actions, totalTokens=10) for actions in tools]
        return dict(totalTokens=len(steps)*10, sessions=[dict(steps=steps)])
    rows = dict(full=row([['resume'], ['verify/final'], []]),
                brief=row([['resume'], ['verify/final'], ['status'], []]))
    assert experiment.common_prefix(rows)==dict(requests=2, last_tools=['verify/final'],
                                                tokens=dict(full=20, brief=20))
    assert rows['brief']['totalTokens']==40


def test_recorder_keeps_first_success_and_does_not_change_transport(tmp_path):
    path = tmp_path/'raw.json'
    stream = io.StringIO()
    output = ResumeRecorder(stream, path)
    raw = json.dumps(dict(ok=True, workflow='host', resumed=True, task_id='one'))
    def reply(text):
        return dict(result=dict(content=[dict(type='text', text=text)]))
    rows = [reply('unrelated tool reply'), reply(json.dumps(dict(ok=False, resumed=True))),
            [reply(json.dumps(dict(ok=True, workflow='host'))), reply(raw)],
            reply(raw.replace('one', 'two'))]
    lines = [json.dumps(r)+'\n' for r in rows]
    for line in lines:
        output.write(line)
        output.flush()
    assert path.read_text()==raw
    assert stream.getvalue()==''.join(lines)


def test_projected_resume_uses_same_identity_and_deadline_for_durable_replay(tmp_path):
    entry = dict(source_hash='h', round=1, median_time_ms=1.2)
    full_entry = dict(source_hash='h', round=1, performance=dict(median_time_ms=1.2))
    task = dict(schema='host', task_id='id', run_dir=str(tmp_path), contract_hash='c', phase='awaiting_host',
                policy_hash='policy', terminal=False, expired=False, deadline_epoch=1000, remaining_s=500,
                limits=dict(max_verifications=12), reserved=1, remaining_verifications=11,
                remaining_exploration=10, remaining_final=1, can_reserve_exploration=True, can_reserve_final=False,
                candidate_progress=dict(remaining=10), selection=dict(best_round=1), records_evidence='journal')
    band = dict(device=dict(index=3), gpu_uuid='gpu', pct=0.1)
    raw = dict(ok=True, workflow='host', resumed=True, run_dir=str(tmp_path), task_id='id',
               contract_hash='c', phase='awaiting_host', next_action='verify_candidate',
               next_context=dict(code_file='01.py'), latest_completed_verification=1, selected_verification=1,
               candidate=dict(source_hash='h'), candidates_total=1, resume_scope='read', user_instruction_owner='host')
    view = dict(raw, view='plan_resume', latest_candidate=entry, baseline=entry, noise_band=band,
                host_task=dict(task, model_calls=None, model_tokens=None, best_candidate=entry))
    raw.update(candidates=[entry], host_task=dict(task, model_budget=dict(calls=None, tokens=None),
               best_candidate=full_entry, baseline=full_entry, noise_band=band))
    experiment.check_view(view, raw)
    for key in ('task_id', 'deadline_epoch', 'remaining_s', 'remaining_final', 'candidate_progress',
                'model_calls', 'policy_hash'):
        bad = deepcopy(view)
        bad['host_task'][key] = 'changed'
        with pytest.raises(ValueError, match='binding'):
            experiment.check_view(bad, raw)
    for bad in (dict(next_context={}), dict(latest_candidate={}), dict(baseline=dict(entry, round=2)),
                dict(noise_band=dict(band, gpu_uuid='different'))):
        with pytest.raises(ValueError):
            experiment.check_view(dict(view, **bad), raw)


def test_resume_meter_retains_only_hash_and_size(tmp_path):
    texts = ['{"resumed":true,"task_id":"private"}',
             '{"view":"plan_resume","resumed":true,"task_id":"private"}']
    script = """
    globalThis.fetch = async () => {}
    require(process.argv[1])
    const body = {model: process.env.P1_MODEL, tools: [{name: 'mcp__operator__operator_verify'}],
        max_output_tokens: Number(process.env.P1_LIMIT), reasoning: {effort: 'low'},
        input: process.argv.slice(2).map(output => ({type:'function_call_output',output}))}
    fetch('fake',{body:JSON.stringify(body)})
    """
    subprocess.run(['node', '-e', script, str(HERE/'meter.cjs'), *texts], check=True, cwd=tmp_path,
                   env=dict(PATH=os.environ['PATH'], P1_MODEL=MODEL, P1_LIMIT=str(LIMIT),
                            P1_CALLS='1', LAB_TOOL_SIZES='1'))
    output = (tmp_path/'requests.jsonl').read_text()
    assert 'private' not in output
    assert json.loads(output)['tool_sizes']==[
        dict(sha256=sha256(t.encode()).hexdigest(), bytes=len(t.encode()), projected=i==1)
        for i,t in enumerate(texts)]


def test_all_ten_resume_positions_bind_and_keep_the_same_next_file(tmp_path):
    """Use real Python MCP replies on fake L2, with a fresh agent at every boundary."""
    from .test_candidate_plan import CORRECT, DECL, call, plan

    run = tmp_path/'run'
    sweep = plan(tmp_path, tuple(CORRECT+f'# fixed {i}\n' for i in range(10)))
    call('prepare', run, **DECL, host_budget={'max_verifications': 11}, candidate_plan=sweep)
    replies = []
    for path in sweep['files']:
        replies.append(call('resume', run, backend='fake'))
        assert replies[-1]['next_context']['code_file']==path
        assert call('verify', run, code_file=path, backend='fake', stop_after='L2')['levels']['L2']
    replies.append(call('resume', run, backend='fake'))
    assert replies[-1]['next_action']=='final_verify'

    script = """
    import {readFileSync} from 'node:fs';
    import {apply} from './operator-preset.mjs';
    import {recoverHostSession} from './host-session-lifecycle.mjs';
    const rows = JSON.parse(readFileSync(0, 'utf8')), hooks = {}, views = [];
    apply({tools:{restrict:()=>()=>{}, presentAs:()=>{}, get:()=>true}, on:(name,fn)=>hooks[name]=fn});
    for (const body of rows) {
      const exec = {agent:{}, name:'mcp__operator__operator_resume', signal:new AbortController().signal,
        arguments:{backend:'fake', run_dir:body.run_dir}};
      const result = {value:{content:[{type:'text',text:JSON.stringify(body)}]}};
      const reply = await hooks['tools/post-execute'](exec, result, ()=>({kind:'accept'}));
      const replay = recoverHostSession([
        {type:'tool/call', data:{name:exec.name, arguments:exec.arguments, callId:'r'}},
        {type:'tool/result', data:{message:{toolCallId:'r', content:reply.content ?? result.value.content}}}]);
      views.push(replay.binding);
    }
    console.log(JSON.stringify(views));
    """
    result = subprocess.run(['node', '--input-type=module', '-e', script], cwd=PLUGIN, check=True,
                            text=True, input=json.dumps(replies), capture_output=True)
    views = json.loads(result.stdout)
    assert views[-1]==replies[-1]
    for i, (view, raw) in enumerate(zip(views[:-1], replies[:-1], strict=True)):
        task = view['host_task']
        assert view['view']=='plan_resume' and task['deadline_epoch']==replies[0]['host_task']['deadline_epoch']
        assert (task['reserved'], task['remaining_exploration'], task['remaining_final'])==(i, 10-i, 1)
        assert task['candidate_progress']==raw['host_task']['candidate_progress']
        assert view['next_context']==raw['next_context'] and view['candidate']==raw['candidate']
