"""Offline checks for P7. No model requests, SSH or GPU required."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from benchmarks.experiments.v018 import natural35, p7, study
from operator_agent.app.hitl_tools import build_task
from operator_agent.core.contract import freeze_from_task
from tests.unit.v018.test_natural35 import REQUEST, RECEIPT, STEP


def test_six_counterbalanced_groups():
    config = p7.plan(dict(fused=4, attention=5))
    assert config['budget'] == study.policy()
    rows = [list(config['order'][t].values()) for t in p7.TASKS]
    for i in range(0, 12, 4):
        assert set(rows[0][i:i+4]) == set(p7.ARMS)
        assert rows[0][i:i+4] == rows[1][i:i+4][::-1]
    assert Counter(rows[0]+rows[1]) == {k: 6 for k in p7.ARMS}
    with pytest.raises(ValueError):
        p7.plan(dict(fused=4, attention=4))


@pytest.mark.parametrize('task,size', [('fused', 32), ('attention', 9)])
def test_fixed_failure_and_prompt(tmp_path, task, size):
    decl, seed = p7.fixture(task)
    compile(seed, 'seed.py', 'exec')
    suite = freeze_from_task(build_task(decl)).correctness_suite
    assert len(suite.cases) == size
    if task == 'attention':
        assert 's1537-nocausal' in {c.case_id for c in suite.cases}
        assert 'n_mask = (start_n + offs_n) < N' in seed
        assert 'tl.where(offs_n[None, :] < N' in seed
    (tmp_path/'remote').write_text('/tmp/example')
    (tmp_path/'seed.py').write_text(seed)
    prompt = p7.prompt(tmp_path, task)
    (tmp_path/'prompt.txt').write_text(prompt)
    p7.check_prompt(tmp_path, task)
    (tmp_path/'seed.py').write_text(seed+' ')
    with pytest.raises(ValueError, match='drift'):
        p7.check_prompt(tmp_path, task)


def test_high_request_must_match_assignment(monkeypatch):
    def settings(args):
        assert args.reasoning_effort == 'high'
        return dict(baseURL='https://tokens-anywhere.cn/v1', apiKeyEnv='EXAMPLE',
                    models=[dict(id=p7.MODEL, compat=dict(thinkingFormat='deepseek'))])
    monkeypatch.setattr(study.model, 'settings', settings)
    patch = study.patch_for('compact', dict(PYTHONPATH='.'), p7.PLUGIN, Path(sys.executable),
                            provider=p7.PROVIDER, model_id=p7.MODEL, effort='high')
    rows = {r['id']: r.get('config') for r in patch if 'id' in r}
    assert rows['agent-default-model']['reasoningEffort'] == 'high'
    assert rows['llm-pi-ai']['providers'][p7.PROVIDER]['reasoning'] == 'high'
    high = dict(REQUEST, effort='high')
    assert natural35.check_usage([high], [RECEIPT], [STEP], effort='high')['reasoning_tokens'] == 3
    with pytest.raises(ValueError, match='thinking drift'):
        natural35.check_usage([REQUEST], [RECEIPT], [STEP], effort='high')
    with pytest.raises(ValueError, match='thinking drift'):
        natural35.check_usage([high], [RECEIPT], [STEP])


@pytest.mark.parametrize('effort', ['low', 'high'])
def test_meter_rejects_swapped_effort_before_fetch(tmp_path, effort):
    script = r"""
    const assert = require('node:assert/strict')
    let calls = 0
    globalThis.fetch = async () => {
      calls++
      return new Response('data: {"choices":[{"finish_reason":"length"}]}\n\ndata: [DONE]\n')
    }
    require(process.argv[1])
    const send = e => fetch('https://tokens-anywhere.cn/v1/chat/completions', {body:JSON.stringify({
      model: process.env.P1_MODEL, reasoning_effort:e, thinking:{type:'enabled'}, stream:true,
      max_tokens:10, tools:[{function:{name:'mcp__operator__operator_verify'}}]})})
    ;(async () => {
      const e = process.env.P7_EFFORT
      await assert.rejects(send(e==='high'?'low':'high'))
      await send(e)
      assert.equal(calls,1)
    })().catch(e => { console.error(e); process.exitCode = 1 })
    """
    env = dict(os.environ, P1_PROVIDER=p7.PROVIDER, P1_MODEL=p7.MODEL, P7_EFFORT=effort,
               P1_ARM='compact', P1_LIMIT='10', P1_CALLS='1')
    subprocess.run(['node', '-e', script, str(natural35.HERE/'meter.cjs')], check=True, cwd=tmp_path, env=env)
    assert json.loads((tmp_path/'requests.jsonl').read_text())['effort'] == effort
    assert json.loads((tmp_path/'usage.jsonl').read_text())['truncated']


def test_paired_analysis_keeps_failed_costs_and_zero_delivery(monkeypatch):
    from benchmarks.experiments.v018 import p7_analysis as analysis

    def sample(cost, ok):
        return dict(totalTokens=cost, first=ok, final=ok, calls=1, elapsed_s=10)

    def aggregate(rows):
        return {k: sum(row[k] for row in rows) for k in rows[0]}

    monkeypatch.setattr(analysis, 'group', aggregate)
    blocks = [
        dict(zip(p7.ARMS, (sample(100, True), sample(70, True), sample(80, True), sample(40, False)))),
        dict(zip(p7.ARMS, (sample(100, False), sample(90, True), sample(80, True), sample(50, False)))),
    ]
    result = analysis.comparisons(blocks)
    low = result['operator_at_low']
    assert low['paired_successes'] == low['cheaper_when_both_pass'] == 1
    assert low['first_gained'] == 1 and low['first_lost'] == 0
    assert low['tokens_saved_pct'] == 60
    assert result['operator_at_high']['tokens_saved_pct'] is None
    assert result['interaction_high_minus_low']['tokens_saved_pct'] is None
    assert result['interaction_high_minus_low']['first_pp'] == -150


def test_missing_receipt_excludes_full_block_only_in_sensitivity(tmp_path):
    from benchmarks.experiments.v018 import p7_analysis, p7_recheck
    block = {arm: dict(rounds=[dict(kind='numeric')]) for arm in p7.ARMS}
    assert not p7_analysis.no_device(block)
    block['low-operator']['rounds'].append(dict(kind='no_device'))
    assert p7_analysis.no_device(block)
    with pytest.raises(ValueError, match='Only check'):
        p7_recheck.eligible(tmp_path/'candidate.py', dict(status='completed', kind='numeric'))


def test_published_p7_report_rebuilds_without_private_runs():
    from benchmarks.experiments.v018 import p7_analysis
    docs = p7.ROOT/'docs/v018'
    data = p7.read(docs/'p7.json')
    analysis = p7_analysis.analyze(data)
    assert analysis == p7.read(docs/'p7-analysis.json')
    groups = list(data['totals'].values())
    assert sum(r['calls'] for r in groups) == sum(r['reasoning_receipts'] for r in groups) == 155
    assert sum(r['totalTokens'] for r in groups) == 5_218_232
    assert all(r['seed_reproduced'] == r['n'] == 6 for r in groups)
    assert analysis['sensitivity']['excluded'] == ['fused/1']
    assert all(r['final'] == r['n'] == 5 for r in analysis['sensitivity']['totals'].values())
    original = data['tasks']['fused']['1-3']
    recheck = p7.read(docs/'p7-recheck.json')['fused/1-3/3']
    assert not original['final'] and original['rounds'][-1]['kind'] == 'no_device'
    assert recheck['check']['source'] == original['rounds'][-1]['source']
    assert recheck['check']['passed'] and not recheck['check']['cache']
