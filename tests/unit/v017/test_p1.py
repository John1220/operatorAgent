import json

import pytest

from benchmarks.experiments.v017 import p1, traces
from benchmarks.experiments.v017.policy import BASE, revision_prompt
from benchmarks.experiments.v017.replay import DEV, HOLDOUT, Fixture
from operator_agent.core.run_contract import digest


def test_transitions_are_joined_by_id_and_do_not_invent_regressions():
    suite = Fixture.load(DEV[0]).contract.correctness_suite
    keys = [case.case_id for case in suite.cases]

    def rows(*values):
        return [dict(case_id=k, verdict=v) for k, v in zip(keys, values)]

    before = rows('failed', 'failed', 'not_run', 'passed', 'passed', 'failed')
    after = rows('passed', 'failed', 'failed', 'failed', 'passed', 'not_run', 'failed')
    data = traces.transitions(suite, before, after[::-1])
    assert [data['cases'][k]['change'] for k in keys[:7]] == [
        'fixed', 'persistent', 'previously_unrun', 'regression', 'stable', 'unknown', 'unknown']
    assert sum(group['count'] for group in data['groups']) == 32
    for extra in [before[:1], [dict(case_id='unknown', verdict='failed')]]:
        with pytest.raises(ValueError, match='identity'):
            traces.transitions(suite, before + extra, after)


def test_snapshot_checks_actual_source(tmp_path, monkeypatch):
    path = tmp_path/'run/verify-1/candidate.py'
    path.parent.mkdir(parents=True)
    path.write_text('changed')
    monkeypatch.setattr(traces, 'verified_candidate', lambda _: dict(source_hash='pinned'))
    with pytest.raises(ValueError, match='drift'):
        traces.snapshot(tmp_path, 'pinned')


def inputs():
    history = [dict(policy=BASE, decision=digest(BASE), results={
        n: dict(status='failed', tokens=20, evidence={}) for n in DEV})]
    return dict(history=history, observations={n: {} for n in DEV},
                traces=[dict(trial=0, task=n, diff='PATCH', groups=['GROUP'], cases='PRIVATE') for n in DEV])


def test_review_changes_only_by_appending_visible_development_evidence():
    data = inputs()
    a, b, c = traces.prompts(data).values()
    assert a == revision_prompt(digest(BASE), data['history'], data['observations'])
    assert b.startswith(a) and c.startswith(b)
    assert 'PATCH' not in a and 'PATCH' in b and 'GROUP' not in b and 'GROUP' in c
    assert all(x not in c for x in (*HOLDOUT, 'softmax_p1', 'PRIVATE'))
    data['traces'][1]['task'] = 'softmax_p1'
    with pytest.raises(ValueError, match='traces'):
        traces.prompts(data)


def test_screen_only_reuses_sealed_failures(monkeypatch, tmp_path):
    exp = p1.Comparison(tmp_path)
    f = Fixture.load(DEV[0])
    calls = []
    def check(self, key, fixture, source, seed):
        calls.append(key)
        return dict(status='failed' if source == 's' else 'passed')
    monkeypatch.setattr(p1.Campaign, 'check', check)
    monkeypatch.setattr(p1, 'task_state', lambda _: dict(records=[]))
    monkeypatch.setattr(p1, 'inspect_run', lambda *args: dict(status='failed'))
    exp.check('dev/screen/A', f, 's')
    assert exp.check('dev/screen/B', f, 's')['reused'] == 'dev/screen/A'
    exp.check('dev/confirm/B', f, 's')
    exp.check('dev/screen/C', f, 'solved')
    exp.check('dev/screen/D', f, 'solved')
    assert calls == ['dev/screen/A', 'dev/confirm/B', 'dev/screen/C', 'dev/screen/D']
    monkeypatch.setattr(p1, 'inspect_run', lambda *args: dict(status='passed'))
    with pytest.raises(ValueError, match='reuse'):
        exp.check('dev/screen/E', f, 's')


@pytest.mark.parametrize('winner,confirmed', [(None, False), ('B', True), ('C', False)])
def test_lock_confirmation_order_and_shadow(tmp_path, monkeypatch, winner, confirmed):
    exp = p1.Comparison(tmp_path)
    order = []
    def ask(key, prompt):
        return json.dumps(dict(BASE, repair=key[-1])), 10

    def repair(key, policy, name, observation):
        stage, arm = key.split('/')[1:3]
        order.append((stage, arm, name))
        assert not (tmp_path/'selection.json').exists()
        ok = arm == winner and (stage == 'screen' or confirmed)
        return dict(status='passed' if ok else 'failed', tokens=50)

    def check(key, fixture, source, seed):
        assert fixture.name == 'softmax_p1' and seed
        assert (tmp_path/'selection.json').is_file()
        assert exp.read_only('dev/confirm/B/model')
        return {}

    monkeypatch.setattr(exp, 'observe', lambda name: {})
    monkeypatch.setattr(exp, 'ask', ask)
    monkeypatch.setattr(exp, 'repair', repair)
    monkeypatch.setattr(exp, 'check', check)
    monkeypatch.setattr(exp, 'repair_fixture', lambda *args: dict(status='passed', tokens=20))
    result = exp.run_comparison(inputs())
    assert [arm for _, arm, _ in order[:6]] == list('ABCCBA')
    assert [arm for _, arm, _ in order[6:]] == ([winner, 'A', 'base', 'base', 'A', winner] if winner else [])
    assert result['selection']['selected'] == (winner if confirmed else 'base')
    assert result['selection']['shadow'] is not confirmed
    assert list(result['holdout']) == ['A', winner or 'C']


def test_fetch_interrupted_run_only_retrieves_original_archive(tmp_path, monkeypatch):
    import io
    import tarfile
    from benchmarks.experiments.v017 import replay

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        tar.addfile(tarfile.TarInfo('run/verify-1/complete.json'))
    calls = []

    def ssh(cmd, timeout):
        calls.append(cmd)
        return buf.getvalue()

    monkeypatch.setattr(replay.subprocess, 'check_output', ssh)
    remote = tmp_path/'remote'
    remote.write_text('some/path')
    with pytest.raises(ValueError, match='Invalid'):
        replay.fetch_run(tmp_path)
    remote.write_text('/data3/operator-work/kb-' + 'a'*32)
    replay.fetch_run(tmp_path)
    assert (tmp_path/'run/verify-1/complete.json').exists()
    with pytest.raises(ValueError, match='already fetched'):
        replay.fetch_run(tmp_path)
    assert len(calls) == 1 and 'tar czf' in calls[0][-1] and 'h20_worker' not in calls[0][-1]


def test_public_p1_evidence_reproduces_prompts_and_patches():
    """No debug directory, network access or execution of model-written code."""
    from benchmarks.experiments.v016.ablation import apply_edits
    from benchmarks.experiments.v017.campaign import read
    from benchmarks.experiments.v017.policy import repair_prompt
    from benchmarks.kernelbench.run import ROOT
    from operator_agent.core.run_contract import code_hash

    docs = ROOT/'docs/v017'
    archive = read(docs/'p1-inputs.json')
    report = read(docs/'p1.json')
    observations = read(docs/'p0-inputs.json')['observations']
    data = dict(history=read(docs/'p0.json')['history'], traces=archive['traces'],
                observations={n: observations[n] for n in DEV})
    reviews = traces.prompts(data)
    policies = report['selection']['policies']
    assert archive['answers'].keys() == report['calls'].keys()
    assert sum(call['tokens'] for call in report['calls'].values()) == report['charged']
    for key, call in report['calls'].items():
        reply = archive['answers'][key]
        assert code_hash(reply) == call['answer_hash']
        if key.startswith('dev/review/'):
            arm = key.split('/')[-1]
            assert code_hash(reviews[arm]) == call['prompt_hash']
            assert p1.parse_policy(reply) == policies[arm]
            continue
        if key.startswith('holdout/'):
            _, arm, _ = key.split('/')
            fixture = p1.holdout()
            observation = report['holdout_observation']
            result = report['holdout'][arm]
        else:
            _, stage, arm, task, _ = key.split('/')
            fixture = Fixture.load(task)
            observation = observations[task]
            result = report[stage][arm][task]
        prompt = repair_prompt(policies[arm], fixture, observation)
        assert code_hash(prompt) == call['prompt_hash']
        if 'source' in result:
            assert code_hash(apply_edits(fixture.source, reply)) == result['source']


def test_holdout_wrapper_accepts_frozen_keyword_inputs():
    import ast

    fixture = p1.holdout()
    wrapper, = [fn for fn in ast.parse(fixture.source).body
                if isinstance(fn, ast.FunctionDef) and fn.name == 'kernel']
    for case in fixture.contract.correctness_suite.cases:
        assert [arg.arg for arg in wrapper.args.args] == [t.name for t in case.inputs.tensors]
