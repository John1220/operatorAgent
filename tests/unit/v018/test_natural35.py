import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.experiments.v018 import natural35 as run, study


def test_plan_pins_wire_meter_and_keeps_the_same_budget():
    config = run.plan(dict(softmax=0, matmul=5, fused=2, attention=3))
    assert (config['tool_version'], config['provider'], config['model'], config['effort']) == (
        35, 'tokens-anywhere-deepseek', 'deepseek-flash', 'low')
    assert config['meter'] == run.METER
    assert config['budget'] == study.policy()


def test_dispatch_rejects_version_drift_before_creating_work(tmp_path, monkeypatch):
    monkeypatch.setattr(run, 'TOOL_VERSION', 34)
    with pytest.raises(ValueError, match='Contract 35'):
        run.execute(tmp_path/'new', dict(softmax=0, matmul=5, fused=2, attention=3))
    assert not (tmp_path/'new').exists()


def test_isolated_provider_configuration(monkeypatch):
    conf = dict(baseURL='https://tokens-anywhere.cn/v1', apiKeyEnv='EXAMPLE',
                models=[dict(id=run.MODEL, compat=dict(thinkingFormat='deepseek'))])
    monkeypatch.setattr(study.model, 'settings', lambda _: conf)

    def patch():
        return study.patch_for('compact', dict(PYTHONPATH='.'), run.PLUGIN, Path(sys.executable),
                               provider=run.PROVIDER, model_id=run.MODEL)

    rows = {r['id']: r.get('config') for r in patch() if 'id' in r}
    assert rows['agent-default-model'] == dict(provider=run.PROVIDER, model=run.MODEL, reasoningEffort='low')
    provider = rows['llm-pi-ai']['providers'][run.PROVIDER]
    assert provider['reasoning'] == 'low'
    assert provider['models'][0]['compat'] == dict(thinkingFormat='deepseek', supportsReasoningEffort=True)
    conf['baseURL'] = 'https://tokens-anywhere.cn.invalid/v1'
    with pytest.raises(ValueError, match='registered'):
        patch()


REQUEST = dict(provider=run.PROVIDER, origin='https://tokens-anywhere.cn', thinking='enabled',
               effort='low', model=run.MODEL)
RECEIPT = dict(call=1, status=200, model='same-version', total_tokens=30, prompt_tokens=25,
               completion_tokens=5, reasoning=3, cached=12)
STEP = dict(totalTokens=30, inputTokens=13, cacheReadTokens=12, cacheWriteTokens=0, outputTokens=5)


def test_meter_matches_by_request_ordinal_and_keeps_unpriced_failures_separate():
    receipts = [dict(RECEIPT, call=3, reasoning=0), dict(call=2, status=429), RECEIPT]
    steps = [STEP, dict(totalTokens=None), STEP]
    assert run.check_usage([REQUEST]*3, receipts, steps) == dict(
        returned_models={'same-version': 2}, reasoning_tokens=3, reasoning_receipts=2)
    with pytest.raises(ValueError, match='missing in DSH'):
        run.check_usage([REQUEST], [RECEIPT], [dict(totalTokens=None)])


@pytest.mark.parametrize('receipts', [
    [], [RECEIPT, RECEIPT], [dict(RECEIPT, call=2)], [dict(RECEIPT, cached=14)],
    [dict(RECEIPT, reasoning=6)], [dict(RECEIPT, status=429)], [dict(RECEIPT, interrupted=True)],
    [dict(RECEIPT, total_tokens=33)], [dict(RECEIPT, completion_tokens=8)],
])
def test_invalid_receipt_is_never_counted_as_a_valid_call(receipts):
    with pytest.raises(ValueError):
        run.check_usage([REQUEST], receipts, [STEP])


@pytest.mark.parametrize('changes', [dict(provider='other'), dict(model='other'), dict(thinking='disabled'),
                                     dict(effort='high'), dict(origin='https://example.org')])
def test_provider_and_thinking_are_checked_on_every_call(changes):
    with pytest.raises(ValueError, match='thinking drift'):
        run.check_usage([REQUEST, dict(REQUEST, **changes)], [RECEIPT, dict(RECEIPT, call=2)], [STEP]*2)


def test_prepare_first_attempt_retry_and_missing_result():
    def prepare(i, status):
        return [dict(type='tool_call', tool='mcp__operator__operator_prepare', input=dict(stop_after='L2'),
                     callId=i), dict(type='tool_result', callId=i, status=status,
                                     result='Error: '+json.dumps(dict(error='request_required')))]

    failed = prepare(1, 'error')
    accepted = prepare(2, 'completed')
    facts = run.prepare_facts(failed + accepted)
    assert facts == dict(prepare_attempts=2, prepare_retries=1, profile_refusals=0, seed_arguments=0,
                         prepare_reasons={'request_required': 1}, prepared=True,
                         first_prepare_ok=False, declared_stop='L2')
    assert run.prepare_facts(accepted + failed)['first_prepare_ok']
    assert run.prepare_facts(failed[:1])['prepare_reasons'] == {'host_or_transport': 1}
    assert not run.prepare_facts([])['first_prepare_ok']


def test_stream_meter_keeps_only_usage_and_does_not_consume_the_client_response(tmp_path):
    script = r"""
    const assert = require('node:assert/strict')
    const chunk = {model:'v1', choices:[{delta:{reasoning_content:'private'}}], usage:{
      prompt_tokens:25, completion_tokens:5, total_tokens:30,
      prompt_tokens_details:{cached_tokens:12}, completion_tokens_details:{reasoning_tokens:3},
      other:'private'}}
    const sse = 'data: ' + JSON.stringify(chunk) + '\r\n\r\ndata: [DONE]\r\n'
    globalThis.fetch = async () => new Response(sse)
    require(process.argv[1])
    const init = {body:JSON.stringify({
      model:process.env.P1_MODEL, reasoning_effort:'low', thinking:{type:'enabled'}, stream:true,
      max_tokens:10, messages:[{role:'user',content:'private'}],
      tools:[{function:{name:'mcp__operator__operator_verify'}}]})}
    ;(async () => {
      await assert.rejects(fetch('https://example.org', init), /origin/)
      const response = await fetch('https://tokens-anywhere.cn/v1/chat/completions', init)
      assert.equal(await response.text(), sse)
    })().catch(e => { console.error(e); process.exitCode = 1 })
    """
    env = dict(os.environ, P1_PROVIDER=run.PROVIDER, P1_MODEL=run.MODEL,
               P1_ARM='compact', P1_LIMIT='10', P1_CALLS='1')
    subprocess.run(['node', '-e', script, str(run.HERE/'meter.cjs')], check=True, cwd=tmp_path, env=env)
    assert json.loads((tmp_path/'usage.jsonl').read_text()) == dict(RECEIPT, model='v1')
    assert 'private' not in (tmp_path/'requests.jsonl').read_text()


@pytest.mark.parametrize('initial,attempts', [('no_device', 2), ('numeric', 1)])
def test_attention_recheck_only_retries_missing_device_evidence(tmp_path, monkeypatch, initial, attempts):
    from benchmarks.experiments.v018 import recheck

    (tmp_path/'p2/attention/2-compact').mkdir(parents=True)
    session = dict(suite_size=8, rounds=[dict(status='completed', source='fixed')])
    monkeypatch.setattr(recheck, 'score', lambda *args: session)
    calls = []

    def check(work, src, session, last, gpu):
        calls.append(work)
        kind = initial if len(calls) == 1 else 'silent'
        return dict(check=dict(kind=kind, device=kind != 'no_device', passed=kind == 'silent'),
                    contract='suite-of-nine')

    monkeypatch.setattr(recheck, 'check_candidate', check)
    data = recheck.recheck(tmp_path, None)['2-compact']
    assert len(calls) == attempts
    if attempts == 2:
        assert calls[1] == calls[0]/'retry'
        assert data['prior_no_device']['check']['kind'] == 'no_device'
        assert data['check']['passed']
    else:
        assert not data['check']['passed'] and 'prior_no_device' not in data


@pytest.mark.parametrize('version,kind,expected', [
    (35, 'no_device', False), (36, 'no_device', True), (36, 'numeric', False), (36, 'silent', False),
])
def test_full_attention_suite_is_only_rechecked_for_missing_device_in_contract_36(
        tmp_path, monkeypatch, version, kind, expected):
    from benchmarks.experiments.v018 import recheck

    (tmp_path/'p2/attention/2-compact').mkdir(parents=True)
    (tmp_path/'setup.json').write_text(json.dumps(dict(
        tool_version=version, provider=run.PROVIDER, model=run.MODEL, effort='low')))
    session = dict(suite_size=9, rounds=[dict(status='completed', kind=kind, source='same')])
    monkeypatch.setattr(recheck, 'score', lambda *a, **kw: session)
    monkeypatch.setattr(recheck, 'check_candidate', lambda *a: dict(
        check=dict(kind='silent', device=True, passed=True), delivered=False))
    data = recheck.recheck(tmp_path, None)
    assert bool(data) is expected
    if expected:
        assert data['2-compact']['delivered'] is False


def test_alternate_device_preserves_both_missing_device_records(tmp_path, monkeypatch):
    from benchmarks.experiments.v018 import recheck

    (tmp_path/'p2/attention/2-compact').mkdir(parents=True)
    (tmp_path/'setup.json').write_text(json.dumps(dict(
        tool_version=36, provider=run.PROVIDER, model=run.MODEL, effort='low')))
    session = dict(suite_size=8, rounds=[dict(status='completed', kind='no_device')])
    monkeypatch.setattr(recheck, 'score', lambda *a, **kw: session)

    def candidate(work, src, session, last, gpu):
        result = work.name == 'alternate'
        return dict(check=dict(kind='silent' if result else 'no_device', device=result, passed=result),
                    contract='complete', gpu=gpu, delivered=False)

    monkeypatch.setattr(recheck, 'check_candidate', candidate)
    with pytest.raises(ValueError, match='missing device'):
        recheck.recheck(tmp_path, 3)
    with pytest.raises(ValueError, match='change the card'):
        recheck.recheck(tmp_path, 3, alternate_gpu=3)
    result = recheck.recheck(tmp_path, 3, alternate_gpu=0)['2-compact']
    assert result['check']['device'] and not result['delivered']
    assert result['prior_no_device']['prior_no_device']['check']['kind'] == 'no_device'
