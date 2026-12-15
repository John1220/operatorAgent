"""Public quality commands select pure planning, readiness, or explicit replay.

2026-12-08：旧内层循环退役 ⇒ paired 那一族命令（`--paired` / `--initial-source` /
`--strategy`）连同它们的旗标一起退役。这里保留的是**没有内层修复臂**的那条路：
生成一次、判一次。配对模式的退役守卫在
`tests/unit/quality/test_portfolio_quality_cli.py`。
"""
import json

import pytest

from benchmarks.experiments.misc import operator_quality as cli
from operator_agent.decide.quality_evaluation import make_plan

CASE = 'layernorm-tail'
SCHEMA = 'operator-quality-plan-v1'


def test_plan_only_is_pure_and_published_exclusively(tmp_path, capsys, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('planning must not run a model or a device')
    monkeypatch.setattr(cli, 'run_plan', forbidden)
    monkeypatch.setattr(cli, 'run_preflight', forbidden)
    plan = tmp_path / 'plan.json'
    assert cli.main(['--case', CASE, '--output', str(plan)]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(plan.read_text())
    assert json.loads(plan.read_text())['schema'] == SCHEMA
    with pytest.raises(FileExistsError):
        cli.main(['--case', CASE, '--output', str(plan)])


def test_execute_dispatches_from_frozen_schema(tmp_path, capsys, monkeypatch):
    plan = make_plan(case_ids=[CASE])
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    seen = []
    def run(declaration, output, **kwargs):
        seen.append(declaration)
        return {'executed': True}
    monkeypatch.setattr(cli, 'run_plan', run)
    assert cli.main(['--execute', str(path), '--output', str(tmp_path / 'run')]) == 0
    assert seen == [plan]
    assert json.loads(capsys.readouterr().out) == {'executed': True}


def test_preflight_dispatches_the_frozen_plan_without_execution(tmp_path, capsys, monkeypatch):
    plan = make_plan(backend='ssh', host='synthetic-host', case_ids=[CASE])
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    seen = []
    def preflight(declaration, output, **kwargs):
        seen.append((declaration, kwargs))
        return {'model_calls': 0}
    monkeypatch.setattr(cli, 'run_preflight', preflight)
    assert cli.main(['--preflight', str(path), '--host', 'synthetic-host',
                     '--output', str(tmp_path / 'preflight')]) == 0
    assert seen == [(plan, {'host': 'synthetic-host'})]
    assert json.loads(capsys.readouterr().out)['model_calls'] == 0


def test_replay_uses_supplied_responses_and_cpu_full_suite(tmp_path, capsys):
    """普通臂：生成一次、判一次。**没有修复**，所以模型调用数就是 1。"""
    source = ('import numpy as np\ndef kernel(X):\n'
              '    z=X-X.mean(axis=-1,keepdims=True)\n'
              '    return z/np.sqrt((z*z).mean(axis=-1,keepdims=True)+1e-5)\n')
    replies = tmp_path / 'replies.json'
    replies.write_text(json.dumps({CASE: [
        json.dumps(dict(code=source, rationale='Authored CPU control.'))]}))
    assert cli.main(['--replay', str(replies), '--case', CASE,
                     '--output', str(tmp_path / 'run')]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['costs']['model_calls']['known_total'] == 1
    assert report['metrics']['first_full_l2']['count'] == 1
    assert report['tasks'][0]['case_id'] == CASE
