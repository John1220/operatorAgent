import json

import pytest

from benchmarks.experiments.v017 import p3, p4
from benchmarks.kernelbench.run import ROOT
from operator_agent.core.run_contract import code_hash, digest


def panel(tokens=100, solved=p4.DEV):
    return {k: dict(status='passed' if k in solved else 'failed', tokens=tokens, reason='mock')
            for k in p4.DEV}


def transfer_calls():
    return {f'test/{arm}/0/{i}/{task}/model': dict(tokens=100, prompt_hash=code_hash(arm))
            for arm in p4.ARMS for task in p4.TEST for i in range(2)}


def test_sealed_generation_and_test_seeds_stay_read_only_on_resume(tmp_path, monkeypatch):
    run = p4.Transfer(tmp_path)
    for group in ('dev/inherited/1', 'test/seeds'):
        run.bind(group+'/trial.json', {})
    monkeypatch.setattr(p4.model, 'settings', lambda *args: pytest.fail('Unexpected paid request'))
    monkeypatch.setattr(p4.model, 'generate', lambda *args: pytest.fail('Unexpected paid request'))
    monkeypatch.setattr('benchmarks.experiments.v017.p31.idle_h20',
                        lambda **kwargs: pytest.fail('Unexpected GPU lookup'))
    with pytest.raises(FileNotFoundError):
        run.ask('dev/inherited/1/review', 'missing')
    for key in ('dev/inherited/1/0/address/gpu', 'test/seeds/scale'):
        with pytest.raises(FileNotFoundError):
            run.check(key, run.tasks['address'], 'missing')
    assert not run.read_only('dev/inherited/2/review')
    assert not run.read_only('test/fixed/0/0/scale/model')
    run.bind('inputs.json', {})
    assert run.read_only('test/fixed/0/0/scale/model')


def test_frozen_split_and_development_only_context():
    spec = p4.plan()
    assert set(p4.DEV).isdisjoint(p4.TEST)
    assert spec['tasks']['cross']['contract'] not in [spec['tasks'][k]['contract'] for k in p4.DEV]
    parent = dict(policy=p4.BASE, panels=[panel(), panel()])
    data = dict.fromkeys(p4.DEV, {})
    with pytest.raises(ValueError):
        p4.proposal(parent, dict(data, cross={}))
    parent['panels'][1]['cross'] = {}
    with pytest.raises(ValueError):
        p4.proposal(parent, data)


def test_each_repeat_vetoes_regressions_and_insufficient_savings():
    base = dict(panels=[panel(), panel()])
    assert p4.decision(base, dict(panels=[panel(90), panel(90)]))['accepted']
    for second in (panel(91), panel(5, solved=['padding'])):
        assert not p4.decision(base, dict(panels=[panel(85), second]))['accepted']


@pytest.mark.parametrize('first_ok', [True, False])
def test_independent_restarts_and_inherited_only_uses_accepted_parent(tmp_path, monkeypatch, first_ok):
    run = p4.Transfer(tmp_path)
    run.observations = dict.fromkeys(p4.DEV, {})
    prompts = {}

    def ask(key, message):
        prompts[key] = message
        return json.dumps(dict(p4.BASE, repair=key)), 50

    def simulate(stage, arms, names, generation):
        cost = (100, 80 if first_ok else 110, 70)[generation]
        return {arm: [panel(cost), panel(cost)] for arm in arms}

    monkeypatch.setattr(run, 'ask', ask)
    monkeypatch.setattr(run, 'panel', simulate)
    history = run.search()
    assert prompts['dev/independent/1/review'] == prompts['dev/independent/2/review']
    assert ('dev/inherited/1/review' in prompts['dev/inherited/2/review']) is first_ok
    assert p4.choose(history)['independent']['generation'] == 2
    line = history['inherited']
    assert line[1]['parent'] == (line[0]['hash'] if first_ok else digest(p4.BASE))
    trials = {a: [dict.fromkeys(p4.TEST, dict(tokens=100, status='passed'))]*2 for a in p4.ARMS}
    assert p4.evaluate(history, trials, transfer_calls())['consecutive'] is first_ok


@pytest.mark.parametrize('answer', ['bad', json.dumps(dict(p4.BASE, examples=8, review='new'))])
def test_no_false_transfer_gain_from_identical_policies(tmp_path, monkeypatch, answer):
    run = p4.Transfer(tmp_path)
    run.observations = dict.fromkeys(p4.DEV, {})
    monkeypatch.setattr(run, 'ask', lambda *a: (answer, 99))
    monkeypatch.setattr(run, 'panel', lambda *a: {'fixed': [panel(), panel()]})
    history = run.search()
    assert all(x['cumulative'] == 198 for x in (history[a][-1] for a in p4.ARMS[1:]))
    trials = {a: [dict.fromkeys(p4.TEST, dict(tokens=5 if a == 'inherited' else 100,
                                             status='passed'))]*2 for a in p4.ARMS}
    evidence = p4.evaluate(history, trials, transfer_calls())
    assert not evidence['cross_gain'] and not evidence['consecutive']


def test_transfer_requires_different_effective_prompts_on_both_repeats():
    base = dict(hash='base')
    history = dict(fixed=[base], independent=[], inherited=[dict(hash='child', accepted=True)])
    trials = {a: [dict.fromkeys(p4.TEST, dict(tokens=50 if a == 'inherited' else 100,
                                             status='passed'))]*2 for a in p4.ARMS}
    calls = transfer_calls()
    assert p4.evaluate(history, trials, calls)['cross_gain']
    calls['test/inherited/0/1/cross/model']['prompt_hash'] = code_hash('independent')
    assert not p4.evaluate(history, trials, calls)['cross_gain']


def test_p4_public_replay(tmp_path, monkeypatch):
    docs = ROOT/'docs/v017'
    report = p4.read(docs/'p4.json')
    data = p4.read(docs/'p4-inputs.json')
    assert data['answers'].keys() == report['calls'].keys()
    run = p4.Transfer(tmp_path)
    lengths = {}

    def ask(key, prompt):
        meta = report['calls'][key]
        assert key not in run.calls and code_hash(prompt) == meta['prompt_hash']
        if key.startswith('test/'):
            assert p4.read(tmp_path/'selection.json') == report['frozen']
        answer = data['answers'][key]
        if answer is None:
            assert meta['finish'] == 'max-tokens'
        else:
            assert meta['finish'] == 'completed' and code_hash(answer) == meta['answer_hash']
        run.calls[key] = meta
        return answer, meta['tokens']

    def check(key, f, source, seed=False):
        if seed:
            assert (tmp_path/'selection.json').exists() == (f.name in p4.TEST)
            assert code_hash(source) == report['plan']['tasks'][f.name]['source']
            lengths[key] = 1
            return data['observations'][f.name]
        stage, arm, gen, repeat, name, _ = key.split('/')
        panels = (report['history'][arm][max(0, int(gen)-1)]['panels'] if stage == 'dev'
                  else report['evaluation'][arm])
        row = panels[int(repeat)][name]
        assert name == f.name and code_hash(source) == row['source']
        lengths[key] = len(row['rounds'])
        if row['status'] == 'passed':
            assert row['rounds'] == [dict(purpose=p, passed=True, cases_passed=12)
                                     for p in ('explore', 'final')]
        return {k: row[k] for k in ('source', 'rounds', 'status', 'evidence')}

    def ledger(path):
        key = str(path.parent.relative_to(tmp_path))
        n = lengths[key]
        return dict(records=[dict(reserved_epoch=0, finished_epoch=report['verification_seconds'][key]/n)]*n)

    monkeypatch.setattr(run, 'ask', ask)
    monkeypatch.setattr(run, 'check', check)
    monkeypatch.setattr(p4, 'task_state', ledger)
    monkeypatch.setattr(p3, 'task_state', ledger)
    reconstructed = run.run()
    reconstructed.pop('elapsed_seconds')
    report.pop('elapsed_seconds')
    assert digest(reconstructed) == digest(report)
