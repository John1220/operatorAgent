import json
import subprocess

import pytest

from benchmarks.experiments.v018 import p3, performance, results, study, sweep, transport
from benchmarks.experiments.v018.p1 import HERE, LIMIT, MODEL, PLUGIN, read, sha


def test_balanced_crossover_and_tool_attribution():
    for suite in (study, p3):
        for task in study.TASKS:
            order = [arm for _, arm in suite.sequence(task)]
            assert len(order)==6 and len(set(order[:3]))==3 and order[:3]==order[:2:-1]
    assert 'step = 1' in p3.fixture('softmax')[1] and 'gain = X.stride(1)' in p3.fixture('softmax')[1]
    assert 'K // BK' in p3.fixture('matmul')[1]
    assert p3.fixture('attention')[0]['attention_tail']


def test_transport_preserves_model_choices():
    def call(tool, args):
        return transport.request(dict(method='tools/call', params=dict(name=tool, arguments=args)),
                                 study.policy())['params']['arguments']
    args = dict(code='kernel', backend='ssh', stop_after='L2', verify_purpose='bad')
    assert call('operator_verify', args.copy()) == dict(args, timeout=480, persistent=True)
    assert call('operator_verify', {'code':'x'})=={'code':'x'}
    assert call('operator_prepare', {'host_budget':{}})['host_budget']==study.policy()


def test_unknown_response_and_guard_are_not_zero_cost_success(tmp_path):
    tools = sorted('mcp__operator__'+t for t in read(PLUGIN/'manifest.json')['host_tools'])
    (tmp_path/'prompt.txt').write_text('prompt')
    (tmp_path/'meta.json').write_text(json.dumps(dict(mode='operator',budget=study.policy(),
                                            prompt=sha(tmp_path/'prompt.txt'))))
    request = dict(model=MODEL,effort='low',limit=LIMIT,dedicated=True,tools=tools)
    (tmp_path/'requests.jsonl').write_text((json.dumps(request)+'\n')*2)
    events = [dict(type='tool_call', tool=tools[0],input={},callId='a'),
              dict(type='tool_result',status='error',result='bad argument',callId='a'),
              dict(phase='step_end',usage=dict(inputTokens=10,outputTokens=2,cacheReadTokens=7,totalTokens=19)),
              dict(phase='step_end'),dict(phase='turn_end',reason={'kind':'error'})]
    (tmp_path/'events').write_text('\n'.join(map(json.dumps,events)))
    m = results.measure(tmp_path)
    assert (m['calls'],m['missing_usage'],m['invalid'],m['totalTokens'])==(2,1,1,19)
    assert m['steps'][-1]['totalTokens'] is None
    assert performance.context(m)==dict(first=17,peak=17,last=17)
    (tmp_path/'requests.jsonl').write_text(json.dumps(dict(request,effort='high')))
    with pytest.raises(ValueError, match='drift'):
        results.measure(tmp_path)


def test_per_success_includes_failed_trials():
    m = dict.fromkeys((*results.PARTS,'totalTokens','calls','tool_calls','invalid','first','repairs',
                       'missing_verify','missing_final','missed_eligible_final','final','infra','missing_usage'),0)
    assert results.aggregate([m])['per_success'] is None
    assert results.aggregate([dict(m,totalTokens=30),dict(m,final=True,totalTokens=20)])['per_success']==50


def test_retry_of_failed_dispatch_does_not_invalidate_measurement():
    rounds = [dict(n=i, status='failed' if i==2 else 'completed', passed=i!=2,
                   kind='tool_failure' if i==2 else 'performance', source=src,
                   purpose='final' if i==5 else 'explore') for i,src in enumerate('abbca',1)]
    snapshot = dict(noise_band=dict(pct=1.),candidates=[
        dict(id=i, eligible=True, source_hash='abc'[n], median_time_ms=ms, promoted=False, window_group=1)
        for n,(i,ms) in enumerate([(1,1.),(3,1.01-1e-8),(4,1.05)])])
    counts = performance.outcomes(dict(rounds=rounds,final=True),snapshot)
    assert counts['regressions']==counts['avoided']==1
    assert counts['invalid']==counts['duplicates']==1
    assert counts['eligible']==counts['distinct']==2


def test_fixed_candidates_are_distinct_and_correctly_tiled():
    sources = {sweep.variant(*cfg) for cfg in sweep.CONFIGS}
    assert len(sources)==10
    for cfg in sweep.CONFIGS:
        source = sweep.variant(*cfg)
        compile(source,'<candidate>','exec')
        assert f'M, {cfg[0]})' in source and f'N, {cfg[1]})' in source
        assert f'BLOCK_M={cfg[0]}, BLOCK_N={cfg[1]}, BLOCK_K={cfg[2]}' in source


def test_enhancement_requires_bound_sealed_evidence(tmp_path):
    folder = tmp_path/'verify-1'
    folder.mkdir()
    cases = [dict(case_id='bad',verdict='failed',metrics=dict(first_bad_index=7),layout='strided'),
             dict(case_id='good',verdict='passed',layout='contiguous')]
    body = dict(round=1,source_hash='s',contract_hash='c',host_task=dict(run_dir=str(tmp_path)))
    result = dict(body,backend='ssh',verdicts=[dict(level='L2',metrics=dict(correctness=dict(cases=cases)))])
    path = folder/'result.json'
    path.write_text(json.dumps(result))
    (folder/'complete.json').write_text(json.dumps(dict(evidence_complete=True,
              binding=dict(source_hash='s'),files_sha256={'result.json':sha(path)})))
    cmd = ['node','--input-type=module','-e',
           f"import {{details}} from '{(HERE/'evidence.mjs').as_uri()}'; console.log(details({json.dumps(body)}))"]
    out = json.loads(subprocess.check_output(cmd))
    assert out['failed'][0][:3]==['bad',None,7] and out['passed']==['good']
    path.write_text(json.dumps(result)+' ')
    assert subprocess.run(cmd,capture_output=True).returncode!=0


def test_coverage_gate_uses_content_not_round_number(tmp_path):
    from benchmarks.experiments.v018.coverage_gate import refusal
    (tmp_path/'run').mkdir()
    p = tmp_path/'01.py'
    p.write_text('a')
    (tmp_path/'manifest.json').write_text(json.dumps({p.name:sha(p)}))
    def journal(measured):
        rec = dict(id=7,status='completed',source_hash=sha(p),full_l2_passed=True,performance=measured)
        (tmp_path/'run/journal.jsonl').write_text(json.dumps(dict(budget={'host_task':{'records':[rec]}})))
    journal(None)
    args = dict(verification_purpose='final')
    msg = dict(method='tools/call',id=3,params=dict(name='operator_verify',arguments=args))
    assert refusal(tmp_path,msg)['result']['isError']
    args.update(verification_purpose='explore',code_file=str(p))
    assert refusal(tmp_path,msg) is None
    args.update(verification_purpose='final')
    journal({'median_time_ms':1})
    assert refusal(tmp_path,msg) is None
